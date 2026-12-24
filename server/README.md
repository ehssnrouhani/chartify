# سرور گفتارنویس هوشمند مستر پلنر

صدای فارسی ← متن خام (مرحلهٔ ۱، بدون بازنویسی) ← متن نگارشی (مرحلهٔ ۲، فقط املا و نشانه‌گذاری).

## نیازمندی‌ها
- Python 3.10+
- `ffmpeg` و `ffprobe` روی سیستم (مثلاً `apt install ffmpeg`)
- `pip install -r requirements.txt`

## اجرا
```bash
export ASR_BACKEND=openai          # openai | mock
export EDIT_BACKEND=openai         # openai | anthropic | mock
export OPENAI_API_KEY=sk-...       # فقط روی سرور
# export ANTHROPIC_API_KEY=...     # اگر EDIT_BACKEND=anthropic
export API_TOKEN=یک-رمز-طولانی     # بسیار توصیه می‌شود
export ALLOWED_ORIGINS=https://ehssnrouhani.github.io
uvicorn app:app --host 127.0.0.1 --port 8000
```
سرور را پشت HTTPS (Caddy/Nginx) بگذارید و همان آدرس را در صفحهٔ «تنظیمات و راه‌اندازی» وارد کنید.

## متغیرهای محیطی
| نام | پیش‌فرض | توضیح |
|---|---|---|
| ASR_MODEL | gpt-4o-transcribe | مدل تبدیل گفتار (whisper-1 هم پشتیبانی می‌شود) |
| EDIT_MODEL | — | مدل ویرایش نگارشی |
| MAX_UPLOAD_MB | 300 | سقف حجم |
| MAX_DURATION_MIN | 240 | سقف مدت |
| RATE_JOBS_PER_HOUR | 10 | سقف درخواست هر IP |
| MAX_CONCURRENT_JOBS | 2 | کارهای هم‌زمان |
| JOB_TTL_MIN | 60 | نگه‌داری نتیجه |
| WORK_DIR | — | پوشهٔ موقت |
| UNCERTAIN_LOGPROB | -1.2 | آستانهٔ علامت‌گذاری بخش نامطمئن |
| DIAR_BACKEND | simple | `simple` (داخلی، آزمایشی)، `pyannote` (اختیاری، آزمایش‌نشده) یا `off` |
| HF_TOKEN | — | فقط برای pyannote |
| DEV | 0 | ۱ = پذیرش Origin از file:// (فقط توسعه) |

## API
`GET /api/health` · `POST /api/jobs` (فیلدهای `file` و `options`) · `GET /api/jobs/{id}` · `GET /api/jobs/{id}/result` · `POST /api/jobs/{id}/chunks/{i}/retry` · `DELETE /api/jobs/{id}`. در صورت تنظیم `API_TOKEN`، سرایند `X-API-Token` لازم است.

## حریم خصوصی
- صدا به سرویس بیرونی انتخاب‌شده ارسال می‌شود؛ این را به کاربر اعلام کنید.
- صدا بعد از پایان کار (در حالت ناقص: بعد از پایان تلاش‌های مجدد یا انقضا) و نتیجه پس از `JOB_TTL_MIN` پاک می‌شود.
- پوشهٔ کار را از وب عمومی در دسترس نگذارید.

## آزمون
`MOCK` بدون اینترنت: `python3 -m pytest -q tests` (نیازمند ffmpeg و numpy). آزمون‌ها با موتور ساختگی‌اند؛ دقت واقعی فارسی را با نمونه‌های خودتان در تب «ارزیابی دقت» بسنجید.

## نسخهٔ ۲ سرور
- **ورودی ویدیو و ضبط مرورگر:** MP4/MKV/MOV/WEBM هم پذیرفته می‌شود (فقط صدا استفاده می‌شود). ضبط‌های مرورگر (WebM بدون سرایند طول) هم خوانده می‌شوند.
- **زمان‌بندی:** هر نتیجه `segments` دارد (`start`, `end`, `text`, `speaker`). با `ASR_MODEL=whisper-1` زمان‌ها از خود موتور می‌آید؛ با `gpt-4o-transcribe` زمان‌بندی ندارد و زمان‌ها به نسبت طول جمله‌ها تقریب زده می‌شود (`stats.approx_timing`).
- **جداسازی گوینده:** گزینهٔ `diarize` و `speakers` (۰ = خودکار تا ۶) در `options`. روش داخلی با ویژگی‌های طیفی و زیر-و-بمی صدا و numpy کار می‌کند؛ فقط روی صدای ساختگی سنجیده شده و روی گفتار واقعی باید خودتان آزمایش کنید. برای کیفیت بهتر `DIAR_BACKEND=pyannote` را (با `pip install pyannote.audio` و `HF_TOKEN`) امتحان کنید.