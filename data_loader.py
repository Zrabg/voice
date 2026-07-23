"""
data_loader.py
---------------
ساختار دیتاست مورد انتظار:

    dataset/
    ├── <speaker_name_1>/
    │   ├── 0_<speaker_name_1>_0.wav
    │   ├── 0_<speaker_name_1>_1.wav
    │   ├── ...
    │   ├── 1_<speaker_name_1>_0.wav
    │   └── ...
    ├── <speaker_name_2>/
    │   └── ...
    └── ...

یعنی هر پوشه = یک گوینده، و نام فایل = "<digit>_<speaker>_<index>.ext"

این ماژول برای هر فایل سه چیز رو برمی‌گردونه: (مسیر فایل, لیبل عدد, نام گوینده)
نام گوینده رو مستقیماً از اسم پوشه می‌گیریم (مطمئن‌تر از parse کردن اسم فایل است،
چون اسم شخص ممکنه خودش underscore داشته باشه).
"""

import os
import re
from config import DATASET_DIR, LABELS

AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".m4a")


def _label_from_filename(filename):
    """
    عدد ابتدای نام فایل رو به‌عنوان لیبل استخراج می‌کنه.
    مثال: "0_ali_3.wav" -> "0"
    """
    match = re.match(r"^(\d)", filename)
    if match and match.group(1) in LABELS:
        return match.group(1)
    return None


def load_file_label_pairs(dataset_dir=DATASET_DIR):
    """
    پوشه‌ی دیتاست رو می‌گرده و برای هر فایل صوتی معتبر یک تاپل برمی‌گردونه:
        (مسیر_فایل, لیبل_عدد, نام_گوینده)

    ساختار مورد انتظار: dataset/<speaker>/<digit>_<speaker>_<index>.ext
    """
    triples = []

    entries = sorted(os.listdir(dataset_dir))
    speaker_dirs = [e for e in entries if os.path.isdir(os.path.join(dataset_dir, e))]

    if not speaker_dirs:
        print("⚠️  هیچ پوشه‌ی گوینده‌ای پیدا نشد. مطمئن شو dataset/ شامل زیرپوشه برای هر شخصه.")
        return triples

    for speaker in speaker_dirs:
        speaker_dir = os.path.join(dataset_dir, speaker)
        for fname in sorted(os.listdir(speaker_dir)):
            full_path = os.path.join(speaker_dir, fname)
            if not os.path.isfile(full_path) or not fname.lower().endswith(AUDIO_EXTENSIONS):
                continue

            label = _label_from_filename(fname)
            if label is None:
                print(f"  ✗ لیبل از نام فایل قابل تشخیص نبود، رد شد: {full_path}")
                continue

            triples.append((full_path, label, speaker))

    return triples


if __name__ == "__main__":
    triples = load_file_label_pairs()
    print(f"تعداد کل فایل‌های پیدا‌شده: {len(triples)}")

    if len(triples) == 0:
        print("\n⚠️  هیچ فایلی پیدا نشد!")
        print(f"مطمئن شو ساختار پوشه‌ها طبق راهنمای بالای فایل داخل این مسیره: {DATASET_DIR}")
    else:
        from collections import Counter

        speakers = sorted(set(t[2] for t in triples))
        print(f"\nتعداد گویندگان: {len(speakers)} -> {speakers}")

        print("\nتوزیع نمونه‌ها به تفکیک گوینده و عدد:")
        counts = Counter((label, speaker) for _, label, speaker in triples)
        for speaker in speakers:
            row = [counts.get((label, speaker), 0) for label in LABELS]
            total = sum(row)
            print(f"  {speaker:15s} | " + " ".join(f"{c:2d}" for c in row) + f"  (مجموع: {total})")

        print("\nتوزیع کل نمونه‌ها بر اساس عدد:")
        digit_counts = Counter(label for _, label, _ in triples)
        for label in LABELS:
            print(f"  عدد {label}: {digit_counts.get(label, 0)} نمونه")
