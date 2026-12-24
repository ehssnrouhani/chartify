"""سرور گفتارنویس هوشمند مستر پلنر (Starlette + ffmpeg).
اجرا:  uvicorn app:app --host 0.0.0.0 --port 8000
کلیدهای API فقط از متغیرهای محیطی سرور خوانده می‌شوند و هرگز به مرورگر نمی‌روند."""
import hmac, json, os, shutil, threading, time, uuid, tempfile, traceback, collections
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse
from starlette.routing import Route
import pipeline as P
import engines as E
import diar as D

VERSION = "2.0"
MAX_UPLOAD = int(float(os.environ.get("MAX_UPLOAD_MB", "300")) * 1024 * 1024)
MAX_DURATION = float(os.environ.get("MAX_DURATION_MIN", "240")) * 60
RATE_PER_HOUR = int(os.environ.get("RATE_JOBS_PER_HOUR", "10"))
JOB_TTL = float(os.environ.get("JOB_TTL_MIN", "60")) * 60            # ماندگاری نتیجهٔ متنی روی سرور
AUDIO_TTL = float(os.environ.get("AUDIO_TTL_MIN", "30")) * 60        # ماندگاری صوتِ قطعه‌های ناموفق برای تلاش مجدد
TOKEN = os.environ.get("API_TOKEN", "")
WORK = os.environ.get("WORK_DIR") or tempfile.mkdtemp(prefix="speechjobs_")
os.makedirs(WORK, exist_ok=True)
SEM = threading.Semaphore(int(os.environ.get("MAX_CONCURRENT_JOBS", "2")))
JOBS, LOCK = {}, threading.RLock()
HITS = collections.defaultdict(list)

ASR = E.make_asr()
EDITOR = E.make_editor()

def now(): return time.time()

class Job:
    def __init__(self, opts, ip):
        self.id = uuid.uuid4().hex[:16]
        self.created = now(); self.finished = None
        self.status = "queued"; self.stage = "در صف"; self.opts = opts; self.ip = ip
        self.dir = os.path.join(WORK, self.id); os.makedirs(self.dir)
        self.src = os.path.join(self.dir, "upload"); self.flac = os.path.join(self.dir, "all.flac")
        self.duration = 0.0; self.chunks = []; self.error = None; self.result = None
        self.edit_cache = {}; self.edit_done = 0; self.edit_total = 0; self.deleted = False
        self.audio_gone = False

    def wipe_audio(self):
        for f in os.listdir(self.dir):
            if f.endswith((".flac", "upload")) or f == "upload":
                try: os.remove(os.path.join(self.dir, f))
                except OSError: pass
        self.audio_gone = True

    def wipe_all(self):
        self.deleted = True
        shutil.rmtree(self.dir, ignore_errors=True)

    def progress(self):
        if self.status == "done": return 100
        n = max(1, len(self.chunks))
        if self.status in ("queued", "preparing"): return 3
        done = sum(1 for c in self.chunks if c["status"] in ("done", "failed"))
        p = 5 + 65 * done / n
        if self.status == "editing" and self.edit_total:
            p = 70 + 28 * self.edit_done / self.edit_total
        return int(min(99, p))

    def public(self):
        return {"job_id": self.id, "status": self.status, "stage": self.stage, "progress": self.progress(),
                "duration": round(self.duration, 1), "title": self.opts.get("title", ""), "error": self.error,
                "partial": any(c["status"] == "failed" for c in self.chunks),
                "chunks": [{k: c.get(k) for k in ("i", "start", "end", "status", "attempts", "error", "words")} for c in self.chunks],
                "created": self.created, "expires_at": (self.finished + JOB_TTL) if self.finished else None,
                "audio_deleted": self.audio_gone}

def clean_opts(o):
    o = o if isinstance(o, dict) else {}
    return {"language": (o.get("language") or "fa")[:5],
            "glossary": str(o.get("glossary") or "")[:2000],
            "chunk_len": max(60.0, min(float(o.get("chunk_len") or 600), 600.0)),
            "overlap": max(0.0, min(float(o.get("overlap") if o.get("overlap") is not None else 8), 10.0)),
            "edit": o.get("edit", "server") in ("server", True, "true"),
            "title": str(o.get("title") or "")[:120],
            "diarize": o.get("diarize", False) in (True, "true", 1, "1"),
            "speakers": max(0, min(int(o.get("speakers") or 0), 6))}

# ------------------------------------------------------------- پردازش
def transcribe_chunk(job, c, prev_tail):
    path = os.path.join(job.dir, f"chunk{c['i']}.flac")
    if not os.path.exists(path):
        P.cut_chunk(job.flac, c["start"], c["end"], path)
    prompt = ((job.opts["glossary"] + ". ") if job.opts["glossary"] else "") + (prev_tail or "")
    c["status"] = "processing"; c["attempts"] = c.get("attempts", 0)
    last = None
    for attempt in range(3):
        c["attempts"] += 1
        try:
            r = ASR.transcribe(path, c["start"], c["end"], job.opts["language"], prompt, {"i": c["i"]})
            txt = r["text"].strip()
            if P.has_repetition(txt):
                txt = P.MARK_L + txt + P.MARK_R
                r["uncertain"].append({"text": txt[:60] + "…", "reason": "احتمال تکرار ناخواستهٔ مدل"})
            segs = r.get("segments")
            approx = not segs
            if approx: segs = P.approx_segments(txt, 0.0, c["end"] - c["start"])
            segs = [dict(s, start=round(s["start"] + c["start"], 2), end=round(s["end"] + c["start"], 2)) for s in segs]
            c.update(status="done", text=txt, uncertain=r.get("uncertain", []), error=None, words=len(txt.split()), segs=segs, approx=approx)
            return True
        except Exception as e:                     # خطا در یک قطعه، کل کار را متوقف نمی‌کند
            last = str(e)[:300]
            time.sleep(min(2 ** attempt, 8) * float(os.environ.get("RETRY_DELAY", "1")))
    c.update(status="failed", error=last, text="")
    return False

def build_raw(job):
    acc, removed = "", 0
    for c in job.chunks:
        if c["status"] == "done":
            if acc and not acc.endswith("]" + P.MARK_R):
                acc, rm = P.merge_texts(acc, c["text"])
            else:
                acc, rm = (acc + " " + c["text"]).strip(), 0
            removed += rm
        else:
            acc = (acc + f" ⟦[قطعهٔ {c['i'] + 1} ({int(c['start'] // 60)}:{int(c['start'] % 60):02d} تا {int(c['end'] // 60)}:{int(c['end'] % 60):02d}) ناموفق بود]⟧ ").strip()
    return P.fix_marks(acc), removed

def edit_blocks(job, raw):
    blocks = P.split_blocks(raw)
    job.edit_total, job.edit_done = len(blocks), 0
    out, ctx = [], ""
    for i, b in enumerate(blocks):
        key = P.sha(b)
        if key in job.edit_cache:
            res = job.edit_cache[key]
        else:
            res = {"i": i, "raw": b, "edited": b, "status": "skipped", "issues": []}
            if EDITOR and job.opts["edit"] and "ناموفق بود]" not in b:
                issues = []
                for attempt in range(2):
                    try:
                        text = EDITOR.edit(b, ctx[-500:], job.opts["glossary"] + ("" if attempt == 0 else " | STRICT: previous attempt violated: " + "؛".join(issues)))
                    except Exception as e:
                        res.update(status="error", issues=[str(e)[:200]]); break
                    g = P.guard_edit(b, text)
                    if g["ok"]:
                        res.update(edited=text, status="ok", issues=[]); break
                    issues = g["issues"]
                else:
                    res.update(status="rejected", issues=issues)        # متن خام حفظ می‌شود
            job.edit_cache[key] = res
        res = dict(res); res["i"] = i
        out.append(res); ctx = res["edited"]; job.edit_done = i + 1
    return out

def finalize(job):
    raw, removed = build_raw(job)
    job.stage = "ویرایش نگارشی"; job.status = "editing"
    blocks = edit_blocks(job, raw)
    edited = "\n\n".join(b["edited"] for b in blocks)
    unc = sum(len(c.get("uncertain", [])) for c in job.chunks)
    segments = P.owned_segments(job.chunks)
    dinfo = getattr(job, "diar_info", None)
    if job.opts.get("diarize") and getattr(job, "turns", None) is None and os.path.exists(job.flac):
        job.stage = "جداسازی گوینده"
        try:
            job.turns, dinfo = D.diarize(job.flac, job.opts.get("speakers", 0))
            job.diar_info = dinfo
        except Exception as e:
            traceback.print_exc(); job.turns = []; dinfo = {"error": "جداسازی گوینده ناموفق بود: " + str(e)[:150]}; job.diar_info = dinfo
    if job.opts.get("diarize") and getattr(job, "turns", None):
        D.assign(segments, job.turns)
    job.result = {"segments": segments, "diarization": dinfo, "job_id": job.id, "partial": any(c["status"] == "failed" for c in job.chunks), "raw_text": raw, "edited_text": edited,
        "blocks": blocks, "chunks": [{"i": c["i"], "start": c["start"], "end": c["end"], "status": c["status"], "error": c.get("error"),
                                      "attempts": c.get("attempts", 0), "uncertain": c.get("uncertain", [])} for c in job.chunks],
        "stats": {"duration": round(job.duration, 1), "chunks": len(job.chunks), "failed": sum(c["status"] == "failed" for c in job.chunks),
                  "uncertain": unc, "overlap_words_removed": removed, "edit_rejected": sum(b["status"] == "rejected" for b in blocks),
                  "edit_errors": sum(b["status"] == "error" for b in blocks), "approx_timing": any(c.get("approx") for c in job.chunks if c["status"] == "done")},
        "engines": {"asr": getattr(ASR, "name", None), "edit": getattr(EDITOR, "name", None) if job.opts["edit"] else None}}
    if not job.result["partial"]:
        job.wipe_audio()                           # حذف صوت پس از پایان کار (پیش از اعلام پایان)
    job.status, job.stage, job.finished = "done", "پایان", now()

def run_job(job):
    with SEM:
        if job.deleted: return
        try:
            job.status, job.stage = "preparing", "آماده‌سازی صدا"
            dur = P.probe_duration(job.src)
            if dur > MAX_DURATION: raise ValueError(f"فایل بیش از {int(MAX_DURATION // 60)} دقیقه است.")
            job.duration = dur
            P.to_flac(job.src, job.flac)
            os.remove(job.src)
            sil = P.detect_silences(job.flac)
            job.chunks = [dict(c, status="queued", attempts=0) for c in P.plan_chunks(dur, sil, job.opts["chunk_len"], job.opts["overlap"])]
            job.status, job.stage = "transcribing", "تشخیص گفتار"
            tail = ""
            for c in job.chunks:
                if job.deleted: return
                if transcribe_chunk(job, c, tail):
                    tail = c["text"].replace(P.MARK_L, "").replace(P.MARK_R, "")[-300:]
                if job.deleted: return
            finalize(job)
        except Exception as e:
            traceback.print_exc()
            job.status, job.error, job.stage, job.finished = "failed", str(e)[:300], "ناموفق", now()
            job.wipe_audio()

def retry_chunk(job, i):
    with SEM:
        try:
            c = job.chunks[i]; prev = job.chunks[i - 1].get("text", "") if i else ""
            job.status, job.stage = "transcribing", f"تلاش مجدد قطعهٔ {i + 1}"; job.result = None
            transcribe_chunk(job, c, prev[-300:])
            finalize(job)
        except Exception as e:
            job.status, job.error, job.finished = "failed", str(e)[:300], now()

# ---------------------------------------------------------------- HTTP
def auth(request):
    if not TOKEN: return None
    if hmac.compare_digest(request.headers.get("x-api-token", ""), TOKEN): return None
    return JSONResponse({"error": "توکن دسترسی نامعتبر است."}, 401)

def ip_of(request):
    return (request.headers.get("x-forwarded-for", "").split(",")[0].strip() or (request.client.host if request.client else "?"))

def get_job(request):
    j = JOBS.get(request.path_params["id"])
    return j if j and not j.deleted else None

async def health(request):
    return JSONResponse({"ok": True, "version": VERSION, "asr": getattr(ASR, "name", None), "edit": getattr(EDITOR, "name", None),
        "diarization": os.environ.get("DIAR_BACKEND", "simple"), "max_upload_mb": MAX_UPLOAD // (1024 * 1024), "max_duration_min": int(MAX_DURATION // 60), "token_required": bool(TOKEN),
        "result_ttl_min": int(JOB_TTL // 60)})

async def create(request):
    e = auth(request)
    if e: return e
    if not ASR: return JSONResponse({"error": "موتور تشخیص گفتار روی سرور تنظیم نشده است (ASR_BACKEND)."}, 503)
    ip = ip_of(request); t = now()
    HITS[ip] = [x for x in HITS[ip] if t - x < 3600]
    if len(HITS[ip]) >= RATE_PER_HOUR:
        return JSONResponse({"error": "سقف تعداد درخواست در ساعت پر شده است."}, 429)
    cl = int(request.headers.get("content-length") or 0)
    if cl > MAX_UPLOAD + 1_000_000:
        return JSONResponse({"error": f"حجم فایل بیش از {MAX_UPLOAD // (1024 * 1024)} مگابایت است."}, 413)
    form = await request.form()
    up = form.get("file")
    if up is None or not hasattr(up, "file"):
        return JSONResponse({"error": "فایل صوتی ارسال نشده است."}, 400)
    try: opts = clean_opts(json.loads(form.get("options") or "{}"))
    except Exception: return JSONResponse({"error": "گزینه‌ها نامعتبرند."}, 400)
    job = Job(opts, ip)
    size = 0
    with open(job.src, "wb") as out:
        while True:
            buf = up.file.read(1024 * 1024)
            if not buf: break
            size += len(buf)
            if size > MAX_UPLOAD:
                job.wipe_all(); return JSONResponse({"error": "حجم فایل بیش از حد مجاز است."}, 413)
            out.write(buf)
    if size == 0:
        job.wipe_all(); return JSONResponse({"error": "فایل خالی است."}, 400)
    HITS[ip].append(t)
    with LOCK: JOBS[job.id] = job
    threading.Thread(target=run_job, args=(job,), daemon=True).start()
    return JSONResponse({"job_id": job.id}, 202)

async def status(request):
    e = auth(request)
    if e: return e
    j = get_job(request)
    return JSONResponse(j.public()) if j else JSONResponse({"error": "کار پیدا نشد یا حذف شده است."}, 404)

async def result(request):
    e = auth(request)
    if e: return e
    j = get_job(request)
    if not j: return JSONResponse({"error": "کار پیدا نشد یا حذف شده است."}, 404)
    if j.status != "done" or not j.result: return JSONResponse({"error": "نتیجه هنوز آماده نیست.", "status": j.status}, 409)
    return JSONResponse(j.result)

async def retry(request):
    e = auth(request)
    if e: return e
    j = get_job(request)
    if not j: return JSONResponse({"error": "کار پیدا نشد."}, 404)
    try: i = int(request.path_params["i"]); c = j.chunks[i]
    except Exception: return JSONResponse({"error": "قطعه نامعتبر است."}, 400)
    if c["status"] != "failed" or j.audio_gone or j.status not in ("done",):
        return JSONResponse({"error": "این قطعه قابل تلاش مجدد نیست."}, 409)
    threading.Thread(target=retry_chunk, args=(j, i), daemon=True).start()
    return JSONResponse({"ok": True}, 202)

async def delete(request):
    e = auth(request)
    if e: return e
    j = JOBS.get(request.path_params["id"])
    if not j: return JSONResponse({"ok": True})     # قبلاً حذف شده
    j.wipe_all()
    with LOCK: JOBS.pop(j.id, None)
    return JSONResponse({"ok": True, "deleted": True})

def janitor():
    while True:
        time.sleep(float(os.environ.get("JANITOR_SEC", "60")))
        t = now()
        for j in list(JOBS.values()):
            try:
                if j.finished and not j.audio_gone and t - j.finished > AUDIO_TTL: j.wipe_audio()
                if (j.finished and t - j.finished > JOB_TTL) or (not j.finished and t - j.created > 6 * 3600):
                    j.wipe_all()
                    with LOCK: JOBS.pop(j.id, None)
            except Exception: pass

threading.Thread(target=janitor, daemon=True).start()

origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "https://ehssnrouhani.github.io,http://localhost:8000,http://127.0.0.1:8000").split(",") if o.strip()]
if os.environ.get("DEV") == "1": origins.append("null")
app = Starlette(routes=[
    Route("/api/health", health), Route("/api/jobs", create, methods=["POST"]),
    Route("/api/jobs/{id}", status, methods=["GET"]), Route("/api/jobs/{id}", delete, methods=["DELETE"]),
    Route("/api/jobs/{id}/result", result, methods=["GET"]), Route("/api/jobs/{id}/chunks/{i}/retry", retry, methods=["POST"]),
], middleware=[Middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST", "DELETE", "OPTIONS"], allow_headers=["x-api-token", "content-type"])])