"""
feature_extraction.py
----------------------
شامل دو بخش:
  1) preprocess_audio  -> خواندن فایل خام و یکسان‌سازی (resample, normalize, trim/pad)
  2) extract_features  -> گرفتن MFCC از سیگنال پیش‌پردازش‌شده و تبدیل به یک بردار با طول ثابت
"""

import numpy as np
import librosa
from config import SAMPLE_RATE, MAX_DURATION, N_MFCC, N_FFT, HOP_LENGTH


def preprocess_audio(filepath, sr=SAMPLE_RATE, max_duration=MAX_DURATION):
    """
    خواندن فایل صوتی و اعمال پیش‌پردازش‌های استاندارد:
      - mono کردن (اگه stereo باشه)
      - resample به sr هدف
      - حذف سکوت ابتدا و انتهای صدا (trim)
      - normalize کردن دامنه به بازه‌ی [-1, 1]
      - یکسان‌سازی طول (pad یا cut) تا max_duration

    خروجی: آرایه‌ی numpy با طول ثابت = sr * max_duration
    """
    # خواندن فایل با mono=True و resample همزمان به sr هدف
    y, _ = librosa.load(filepath, sr=sr, mono=True)

    # حذف سکوت ابتدا/انتهای وویس (کیفیت فیچرها رو بالا می‌بره چون نویز اضافه حذف میشه)
    y, _ = librosa.effects.trim(y, top_db=25)

    # نرمال‌سازی دامنه به بازه‌ی [-1, 1]
    max_val = np.max(np.abs(y))
    if max_val > 0:
        y = y / max_val

    # یکسان‌سازی طول سیگنال (trim/pad)
    target_length = int(sr * max_duration)
    if len(y) > target_length:
        y = y[:target_length]
    else:
        pad_width = target_length - len(y)
        y = np.pad(y, (0, pad_width), mode="constant")

    return y


def extract_features(filepath, sr=SAMPLE_RATE):
    """
    از یک فایل صوتی، بردار ویژگی نهایی رو استخراج می‌کنه.

    روش: MFCC رو به همراه دلتا (مشتق اول - تغییرات زمانی) حساب می‌کنیم،
    بعد روی محور زمان mean و std می‌گیریم تا طول فیچر همیشه ثابت بمونه
    (فارغ از اینکه طول صدا چقدر بوده).

    خروجی: یک بردار numpy با طول ثابت (برای n_mfcc=13 برابر با 52 خواهد بود)
    """
    y = preprocess_audio(filepath, sr=sr)

    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    delta_mfcc = librosa.feature.delta(mfcc)  # نرخ تغییرات MFCC در طول زمان

    # pooling: میانگین و انحراف‌معیار روی محور زمان (axis=1)
    feature_vector = np.concatenate([
        mfcc.mean(axis=1),
        mfcc.std(axis=1),
        delta_mfcc.mean(axis=1),
        delta_mfcc.std(axis=1),
    ])

    return feature_vector


if __name__ == "__main__":
    # تست سریع روی یک فایل نمونه (اگه در دیتاست موجود باشه)
    from data_loader import load_file_label_pairs

    pairs = load_file_label_pairs()
    if pairs:
        sample_path, sample_label = pairs[0]
        vec = extract_features(sample_path)
        print(f"فایل نمونه: {sample_path}")
        print(f"لیبل: {sample_label}")
        print(f"طول بردار ویژگی: {vec.shape}")
    else:
        print("فایلی برای تست پیدا نشد. اول dataset رو پر کن.")
