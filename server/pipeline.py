"""گفتارنویس هوشمند مستر پلنر؛ هستهٔ پردازش (قطعه‌بندی، ادغام، حفاظ‌ها)."""
import difflib, json, math, os, re, subprocess, hashlib

MAX_CHUNK = 600.0   # حداکثر طول هر قطعه (ثانیه) = ۱۰ دقیقه
MARK_L, MARK_R = "⟦", "⟧"

# ---------------------------------------------------------------- ffmpeg
def run(cmd, timeout=3600):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)

def probe_duration(path):
    r = run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", path], 120)
    if r.returncode != 0:
        raise ValueError("فایل صوتی خوانده نشد یا فرمت آن پشتیبانی نمی‌شود.")
    try:
        d = float(json.loads(r.stdout).get("format", {}).get("duration"))
    except (TypeError, ValueError):
        d = float("nan")
    if not math.isfinite(d) or d <= 0:
        # ضبط‌های مرورگر (MediaRecorder / WebM) سرایند طول ندارند: صدا را یک بار می‌خوانیم و زمان پایانی را برمی‌داریم
        r2 = run(["ffmpeg", "-v", "error", "-nostats", "-progress", "pipe:1", "-i", path, "-vn", "-f", "null", "-"], 3600)
        ms = [int(x) for x in re.findall(r"out_time_us=(\d+)", r2.stdout)]
        d = (max(ms) / 1e6) if ms else float("nan")
    if not math.isfinite(d) or d <= 0:
        raise ValueError("طول فایل صوتی نامعتبر است.")
    return d

def to_flac(src, dst):
    """تک‌کاناله، ۱۶ کیلوهرتز، بدون افت کیفیت (FLAC) برای تشخیص گفتار."""
    r = run(["ffmpeg", "-y", "-v", "error", "-i", src, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "flac", dst])
    if r.returncode != 0 or not os.path.exists(dst):
        raise ValueError("تبدیل فایل صوتی ناموفق بود: " + r.stderr[-200:])

def detect_silences(path, noise_db=-35, min_d=0.4):
    r = run(["ffmpeg", "-v", "info", "-i", path, "-af", f"silencedetect=noise={noise_db}dB:d={min_d}", "-f", "null", "-"])
    out, cur = [], None
    for line in r.stderr.splitlines():
        m = re.search(r"silence_start:\s*(-?[\d.]+)", line)
        if m:
            cur = max(0.0, float(m.group(1)))
        m = re.search(r"silence_end:\s*([\d.]+)\s*\|\s*silence_duration:\s*([\d.]+)", line)
        if m and cur is not None:
            out.append((cur, float(m.group(1)))); cur = None
    return out

def cut_chunk(src, start, end, dst):
    r = run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", src, "-c:a", "flac", dst])
    if r.returncode != 0 or not os.path.exists(dst):
        raise ValueError("برش قطعه ناموفق بود.")

# ------------------------------------------------------------ قطعه‌بندی
def plan_chunks(duration, silences, max_len=MAX_CHUNK, overlap=8.0):
    """مرز قطعه‌ها را روی سکوت‌ها می‌گذارد؛ هر قطعه حداکثر max_len ثانیه (با هم‌پوشانی)."""
    max_len = min(float(max_len), MAX_CHUNK)
    overlap = max(0.0, min(float(overlap), 10.0))
    nominal = max(30.0, max_len - overlap)          # طول اسمی بدون هم‌پوشانی
    mids = [(a + b) / 2 for a, b in silences]
    widths = {(a + b) / 2: (b - a) for a, b in silences}
    cuts, t0 = [], 0.0
    while duration - t0 + (overlap / 2 if cuts else 0.0) > max_len:
        hi = t0 + nominal
        cand = [m for m in mids if t0 + 0.75 * nominal <= m <= hi]
        if not cand:
            cand = [m for m in mids if t0 + 0.4 * nominal <= m <= hi]
        cut = max(cand, key=lambda m: widths[m]) if cand else hi   # بلندترین سکوت؛ وگرنه برش اجباری
        cuts.append(cut); t0 = cut
    bounds = [0.0] + cuts + [duration]
    chunks, half = [], overlap / 2
    for i in range(len(bounds) - 1):
        a, b = bounds[i], bounds[i + 1]
        s = max(0.0, a - half) if i > 0 else 0.0
        e = min(duration, b + half) if i < len(bounds) - 2 else duration
        chunks.append({"i": i, "start": round(s, 3), "end": round(e, 3), "nom_start": round(a, 3), "nom_end": round(b, 3)})
    return chunks

# --------------------------------------------------------------- متن
_AR = str.maketrans({"ك": "ک", "ي": "ی", "ۀ": "ه", "ة": "ه", "أ": "ا", "إ": "ا", "ٱ": "ا",
                     "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4", "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
                     "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4", "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9"})
_DIAC = re.compile("[\u064B-\u065F\u0670\u200c\u200d\u200e\u200f]")
_PUNCT = re.compile(r"[^\w\s]", re.U)

def norm_word(w):
    w = w.replace(MARK_L, "").replace(MARK_R, "").translate(_AR)
    w = _DIAC.sub("", w)
    return _PUNCT.sub("", w).lower()

def merge_texts(acc, nxt, max_words=80):
    """ادغام دو قطعهٔ پشت‌سرهم و حذف متن تکراریِ ناحیهٔ هم‌پوشانی. خروجی: (متن، تعداد واژهٔ حذف‌شده)."""
    A, B = acc.split(), nxt.split()
    if not A:
        return nxt.strip(), 0
    if not B:
        return acc.strip(), 0
    tail, head = A[-max_words:], B[:max_words]
    na, nb = [norm_word(w) for w in tail], [norm_word(w) for w in head]
    sm = difflib.SequenceMatcher(None, na, nb, autojunk=False)
    best = None
    for a, b, size in sm.get_matching_blocks():
        if size < 3:
            continue
        if a + size >= len(na) - 14 and b <= 24:        # بلوک باید به انتهای قبلی و ابتدای بعدی نزدیک باشد
            if best is None or a + size > best[0] + best[2]:
                best = (a, b, size)
    if not best:
        return fix_marks(" ".join(A) + " " + " ".join(B)), 0
    a, b, size = best
    keep_tail = len(A) - (len(tail) - (a + size))        # بخش اضافهٔ انتهای قبلی حذف می‌شود
    removed = (len(tail) - (a + size)) + (b + size)
    merged = A[:keep_tail] + B[b + size:]
    return fix_marks(" ".join(merged)), removed

def fix_marks(t):
    """علامت‌های ⟦ ⟧ ناجور (در اثر برش) را متوازن می‌کند."""
    out, depth = [], 0
    for ch in t:
        if ch == MARK_L:
            if depth:
                continue
            depth = 1
        elif ch == MARK_R:
            if not depth:
                continue
            depth = 0
        out.append(ch)
    if depth:
        out.append(MARK_R)
    return re.sub(r"⟦\s*⟧", "", "".join(out))

_DIG = re.compile(r"\d+(?:[.,٫]\d+)?")
_LAT = re.compile(r"[A-Za-z][A-Za-z0-9_\-]*")

def protected_tokens(t):
    t = t.translate(_AR).replace(MARK_L, "").replace(MARK_R, "")
    return sorted(_DIG.findall(t)), sorted(x.lower() for x in _LAT.findall(t))

def guard_edit(raw, edited):
    """ویرایش فقط نگارشی است: عدد/واژهٔ لاتین نباید کم یا زیاد شود؛ نسبت طول معقول بماند."""
    issues = []
    rd, rl = protected_tokens(raw)
    ed, el = protected_tokens(edited)
    if rd != ed:
        issues.append("تغییر در اعداد")
    if rl != el:
        issues.append("تغییر در واژه‌های لاتین")
    lr, le = len(raw.replace(" ", "")), len(edited.replace(" ", ""))
    if lr > 40 and not (0.7 <= le / max(1, lr) <= 1.4):
        issues.append("تغییر زیاد طول متن")
    if raw.count(MARK_L) != edited.count(MARK_L):
        issues.append("حذف یا افزودن علامت نامطمئن")
    return {"ok": not issues, "issues": issues}

def split_blocks(text, target_words=220):
    """متن را به بلوک‌های حدوداً target_words کلمه‌ای در مرز جمله می‌شکند."""
    words, blocks, cur = text.split(), [], []
    for w in words:
        cur.append(w)
        if len(cur) >= target_words and re.search(r"[.!؟?؛]$", w):
            blocks.append(" ".join(cur)); cur = []
        elif len(cur) >= target_words * 1.6:
            blocks.append(" ".join(cur)); cur = []
    if cur:
        blocks.append(" ".join(cur))
    return blocks

def has_repetition(t, n=4, limit=5):
    w = [norm_word(x) for x in t.split()]
    if len(w) < n * limit:
        return False
    seen = {}
    for i in range(len(w) - n):
        k = tuple(w[i:i + n]); seen[k] = seen.get(k, 0) + 1
        if seen[k] >= limit:
            return True
    return False

# --------------------------------------------------- نشانهٔ بخش‌های نامطمئن
def mark_from_logprobs(text, tokens, threshold=-1.2):
    """tokens: [{'token','logprob'}]؛ واژه‌هایی که کم‌اطمینان‌اند داخل ⟦ ⟧ می‌روند."""
    s = "".join(t.get("token", "") for t in tokens)
    if s.strip() != text.strip() or not tokens:
        return text, []
    flags, pos = [False] * len(s), 0
    for t in tokens:
        tk = t.get("token", "")
        if t.get("logprob", 0) < threshold:
            for k in range(pos, pos + len(tk)):
                flags[k] = True
        pos += len(tk)
    out, i, unc = [], 0, []
    for m in re.finditer(r"\S+|\s+", s):
        seg = m.group(0)
        if seg.isspace():
            out.append(("sp", seg)); continue
        bad = any(flags[m.start():m.end()]) and len(norm_word(seg)) > 1
        out.append(("bad" if bad else "ok", seg))
    res, open_ = [], False
    for kind, seg in out:
        if kind == "bad" and not open_:
            res.append(MARK_L); open_ = True
        if kind == "ok" and open_:
            while res and res[-1].isspace():
                res.pop()
            res.append(MARK_R + " "); open_ = False
        res.append(seg)
    if open_:
        res.append(MARK_R)
    text2 = "".join(res)
    unc = re.findall(r"⟦(.*?)⟧", text2, re.S)
    return text2, [{"text": u.strip(), "reason": "اطمینان کم مدل"} for u in unc]

def mark_from_segments(segments):
    parts, unc = [], []
    for sg in segments:
        t = (sg.get("text") or "").strip()
        if not t:
            continue
        reason = None
        if sg.get("avg_logprob", 0) < -1.0:
            reason = "اطمینان کم"
        elif sg.get("no_speech_prob", 0) > 0.6:
            reason = "احتمال نبود گفتار"
        elif sg.get("compression_ratio", 0) > 2.4:
            reason = "احتمال تکرار ناخواسته"
        if reason:
            parts.append(MARK_L + t + MARK_R); unc.append({"text": t, "reason": reason})
        else:
            parts.append(t)
    return " ".join(parts), unc

def sha(t):
    return hashlib.sha1(t.encode("utf-8")).hexdigest()[:16]

# ----------------------------------------------------------- زمان‌بندی قطعه‌های متن
def approx_segments(text, start, end, max_words=14):
    """وقتی موتور زمان‌بندی نمی‌دهد: جمله‌ها را به نسبت تعداد نویسه روی بازهٔ قطعه پخش می‌کند (تقریبی)."""
    t = text.replace(MARK_L, "").replace(MARK_R, "")
    parts = []
    for sent in re.split(r"(?<=[.؟!?؛\n])\s+", t):
        w = sent.split()
        for i in range(0, len(w), max_words):
            parts.append(" ".join(w[i:i + max_words]))
    parts = [p for p in parts if p.strip()]
    tot = sum(len(p) for p in parts) or 1
    out, cur = [], start
    for p in parts:
        d = (end - start) * len(p) / tot
        out.append({"start": round(cur, 2), "end": round(cur + d, 2), "text": p}); cur += d
    return out

def owned_segments(chunks):
    """قطعه‌های هر بخش را فقط در سهمِ خودش نگه می‌دارد تا بخش هم‌پوشان تکرار نشود. زمان‌ها مطلق‌اند."""
    done = [c for c in chunks if c["status"] == "done"]
    out = []
    for n, c in enumerate(chunks):
        if c["status"] != "done": continue
        lo = (chunks[n - 1]["end"] + c["start"]) / 2 if n and chunks[n - 1]["end"] > c["start"] else c["start"]
        hi = (c["end"] + chunks[n + 1]["start"]) / 2 if n + 1 < len(chunks) and c["end"] > chunks[n + 1]["start"] else c["end"]
        for s in c.get("segs", []):
            mid = (s["start"] + s["end"]) / 2
            if lo <= mid < hi or (n == 0 and mid < lo) or (n == len(chunks) - 1 and mid >= hi):
                out.append(dict(s, approx=c.get("approx", False)))
    return out