"""جداسازی گوینده.
- backend «simple» (پیش‌فرض): خوشه‌بندی ویژگی‌های طیفی و زیر-و-بمی صدا با numpy. آزمایشی است؛
  برای گوینده‌های با صدای کاملاً متفاوت (مثلاً زن/مرد) و صدای تمیز مناسب‌تر است، نه برای صدای نویزی یا همجنس‌های هم‌صدا.
- backend «pyannote» (اختیاری): نیازمند pip install pyannote.audio ، توکن HF_TOKEN و پذیرش شرایط مدل. روی این سرور آزمایش نشده است.
خروجی هر دو: فهرست نوبت‌ها [{start,end,speaker}] با شمارهٔ گوینده از ۰."""
import os, subprocess
import numpy as np

SR = 16000
FRAME, HOP = 400, 160          # ۲۵ و ۱۰ میلی‌ثانیه
NFFT = 512

def _mel_fb(n_mels=26):
    def hz2mel(h): return 2595 * np.log10(1 + h / 700)
    def mel2hz(m): return 700 * (10 ** (m / 2595) - 1)
    pts = mel2hz(np.linspace(hz2mel(80), hz2mel(7600), n_mels + 2))
    bins = np.floor((NFFT + 1) * pts / SR).astype(int)
    fb = np.zeros((n_mels, NFFT // 2 + 1))
    for i in range(n_mels):
        a, b, c = bins[i], bins[i + 1], bins[i + 2]
        if b > a: fb[i, a:b] = (np.arange(a, b) - a) / (b - a)
        if c > b: fb[i, b:c] = (c - np.arange(b, c)) / (c - b)
    return fb

def _dct(n_in=26, n_out=13):
    k = np.arange(n_out)[:, None]; n = np.arange(n_in)[None, :]
    return np.cos(np.pi * k * (2 * n + 1) / (2 * n_in)) * np.sqrt(2.0 / n_in)

FB, DCT = _mel_fb(), _dct()
WIN = np.hanning(FRAME)

def frame_features(x):
    """x: float32 [-1,1] -> (rms_db[n], mfcc[n,12], f0[n] (nan اگر بی‌واک))"""
    n = 1 + (len(x) - FRAME) // HOP
    if n <= 0: return np.zeros(0), np.zeros((0, 12)), np.zeros(0)
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    fr = x[idx]
    rms = np.sqrt((fr ** 2).mean(1) + 1e-12); db = 20 * np.log10(rms + 1e-9)
    fw = fr * WIN
    spec = np.abs(np.fft.rfft(fw, NFFT, axis=1)) ** 2
    mel = np.log(spec @ FB.T + 1e-10)
    mf = (mel @ DCT.T)[:, 1:13]
    ac = np.fft.irfft(np.abs(np.fft.rfft(fw, 2 * NFFT, axis=1)) ** 2, 2 * NFFT, axis=1)[:, :260]
    lo, hi = SR // 400, SR // 70
    seg = ac[:, lo:hi]; k = seg.argmax(1); pk = seg[np.arange(n), k] / (ac[:, 0] + 1e-9)
    f0 = np.where(pk > 0.35, SR / (k + lo), np.nan)
    return db, mf, f0

def read_features(path, win_s=1.0, hop_s=0.5):
    """ویژگی پنجره‌ای را جریانی (بدون بارگذاری کل فایل) می‌خواند."""
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"], stdout=subprocess.PIPE)
    dbs, mfs, f0s = [], [], []
    carry = np.zeros(0, np.float32); BLOCK = SR * 30 * 2
    while True:
        buf = p.stdout.read(BLOCK)
        if not buf: break
        x = np.concatenate([carry, np.frombuffer(buf[:len(buf) // 2 * 2], np.int16).astype(np.float32) / 32768])
        n = 1 + (len(x) - FRAME) // HOP
        if n <= 0: carry = x; continue
        used = FRAME + HOP * (n - 1)
        db, mf, f0 = frame_features(x[:used])
        dbs.append(db); mfs.append(mf); f0s.append(f0)
        carry = x[HOP * n:]
    p.stdout.close(); p.wait()
    if not dbs: return None
    db, mf, f0 = np.concatenate(dbs), np.concatenate(mfs), np.concatenate(f0s)
    fps = SR / HOP; W, H = int(win_s * fps), int(hop_s * fps)
    thr = np.percentile(db, 10) + 0.35 * (np.percentile(db, 95) - np.percentile(db, 10))
    voiced = db > thr
    rows = []
    for s in range(0, max(1, len(db) - W + 1), H):
        v = voiced[s:s + W]
        if v.sum() < 0.5 * W: continue
        m = mf[s:s + W][v].mean(0); f = f0[s:s + W][v]; f = f[~np.isnan(f)]
        rows.append((s / fps, (s + W) / fps, m, float(np.median(np.log(f))) if len(f) >= 5 else np.nan))
    return rows

def _kmeans(X, k, seed=0, iters=40):
    rng = np.random.default_rng(seed)
    c = X[[rng.integers(len(X))]]
    for _ in range(1, k):
        d = ((X[:, None, :] - c[None]) ** 2).sum(2).min(1)
        c = np.vstack([c, X[rng.choice(len(X), p=d / d.sum() if d.sum() > 0 else None)]])
    for _ in range(iters):
        lab = ((X[:, None, :] - c[None]) ** 2).sum(2).argmin(1)
        nc = np.vstack([X[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
        if np.allclose(nc, c): break
        c = nc
    lab = ((X[:, None, :] - c[None]) ** 2).sum(2).argmin(1)
    return lab, c

def _silhouette(X, lab):
    if len(set(lab)) < 2: return -1.0
    idx = np.random.default_rng(1).choice(len(X), min(len(X), 600), replace=False)
    Xs, ls = X[idx], lab[idx]
    D = np.sqrt(((Xs[:, None, :] - Xs[None]) ** 2).sum(2)); s = []
    for i in range(len(Xs)):
        same = (ls == ls[i]); same[i] = False
        if not same.any(): continue
        a = D[i][same].mean(); b = min(D[i][ls == o].mean() for o in set(ls) if o != ls[i])
        s.append((b - a) / max(a, b))
    return float(np.mean(s)) if s else -1.0

def diarize_simple(path, num_speakers=0, max_speakers=4):
    rows = read_features(path)
    if not rows or len(rows) < 6: return [], {"speakers": 1, "note": "گفتار کافی برای جداسازی نبود"}
    M = np.array([r[2] for r in rows]); f = np.array([r[3] for r in rows])
    f[np.isnan(f)] = np.nanmedian(f) if (~np.isnan(f)).any() else 0.0
    Z = lambda a: (a - a.mean(0)) / (a.std(0) + 1e-6)
    X = np.hstack([Z(M), 3.0 * Z(f[:, None])])
    best = None
    ks = [num_speakers] if num_speakers >= 2 else range(2, max_speakers + 1)
    for k in ks:
        lab = min((_kmeans(X, k, seed=s)[0] for s in range(4)), key=lambda l: sum(((X[l == j] - X[l == j].mean(0)) ** 2).sum() for j in set(l)))
        sc = _silhouette(X, lab)
        if best is None or sc > best[0] + 0.02: best = (sc, k, lab)
    sc, k, lab = best
    if num_speakers < 2 and sc < 0.22:
        lab = np.zeros(len(rows), int); k = 1
    # هموارسازی ساده (میانهٔ ۵تایی)
    sm = lab.copy()
    for i in range(len(lab)):
        w = lab[max(0, i - 2):i + 3]; sm[i] = np.bincount(w).argmax()
    # شماره‌گذاری به ترتیب اولین ظهور
    order = {}; 
    for l in sm:
        if l not in order: order[l] = len(order)
    sm = np.array([order[l] for l in sm])
    turns = []
    for (a, b, _, _), l in zip(rows, sm):
        mid_a = a + 0.25; mid_b = b - 0.25          # هر پنجره فقط سهم مرکزی خود را مالک است
        if turns and turns[-1]["speaker"] == int(l) and mid_a - turns[-1]["end"] < 1.2:
            turns[-1]["end"] = mid_b
        else:
            turns.append({"start": round(mid_a, 2), "end": round(mid_b, 2), "speaker": int(l)})
    return turns, {"speakers": int(len(set(sm.tolist()))), "silhouette": round(sc, 3)}

def diarize_pyannote(path, num_speakers=0):
    from pyannote.audio import Pipeline            # آزمایش‌نشده روی این سرور
    pipe = Pipeline.from_pretrained(os.environ.get("PYANNOTE_MODEL", "pyannote/speaker-diarization-3.1"), use_auth_token=os.environ["HF_TOKEN"])
    d = pipe(path, num_speakers=num_speakers or None)
    order, turns = {}, []
    for t, _, s in d.itertracks(yield_label=True):
        order.setdefault(s, len(order)); turns.append({"start": round(t.start, 2), "end": round(t.end, 2), "speaker": order[s]})
    return turns, {"speakers": len(order)}

def diarize(path, num_speakers=0):
    b = os.environ.get("DIAR_BACKEND", "simple").lower()
    if b == "off": return None, None
    if b == "pyannote":
        t, i = diarize_pyannote(path, num_speakers); i["backend"] = "pyannote"; return t, i
    t, i = diarize_simple(path, num_speakers); i["backend"] = "simple"; i["experimental"] = True; return t, i

def assign(segments, turns):
    """به هر قطعهٔ متن، گوینده‌ای را می‌دهد که بیشترین هم‌پوشانی زمانی را دارد."""
    for s in segments:
        ov = {}
        for t in turns:
            o = min(s["end"], t["end"]) - max(s["start"], t["start"])
            if o > 0: ov[t["speaker"]] = ov.get(t["speaker"], 0) + o
        s["speaker"] = max(ov, key=ov.get) if ov else None
    prev = None
    for s in segments:                              # قطعه‌های بی‌هم‌پوشانی: همان گوینده قبلی
        if s["speaker"] is None: s["speaker"] = prev
        prev = s["speaker"]
    return segments