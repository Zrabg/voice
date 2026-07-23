"""
config.py
---------
تمام پارامترهای قابل تنظیم پروژه اینجا جمع شده تا هر جای دیگه کد نیاز به تغییر نداشته باشه.
"""

import os

# ---------- مسیرها ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")      # پوشه‌ی دیتاست خام (وویس‌ها)
MODEL_DIR = os.path.join(BASE_DIR, "models")          # مدل و scaler آموزش‌دیده اینجا ذخیره میشه
FEATURES_CACHE = os.path.join(BASE_DIR, "features_cache.npz")  # کش فیچرهای استخراج‌شده

os.makedirs(MODEL_DIR, exist_ok=True)

# ---------- پارامترهای صوتی ----------
SAMPLE_RATE = 8000        # نرخ نمونه‌برداری هدف (هرتز). چون داده‌ی گفتار کوتاهه، 8kHz برای اعداد کافیه
MAX_DURATION = 1.0        # حداکثر طول هر وویس بعد از trim/pad (ثانیه)
                           # اگه وویس‌های شما طولانی‌تر از این هستن (مثلاً ۱.۵ ثانیه) این عدد رو بزرگ‌تر کن

# ---------- پارامترهای MFCC ----------
N_MFCC = 13                # تعداد ضرایب MFCC (استاندارد رایج)
N_FFT = 512                 # پنجره‌ی FFT (برای sr=8000 مقدار کوچیک‌تر از پیش‌فرض librosa مناسب‌تره)
HOP_LENGTH = 160             # فاصله‌ی بین فریم‌ها (نمونه) → با sr=8000 یعنی هر 20ms یک فریم

# ---------- کلاس‌ها ----------
LABELS = [str(i) for i in range(10)]   # "0" تا "9"

# ---------- تقسیم داده ----------
TEST_SIZE = 0.2
RANDOM_STATE = 42
