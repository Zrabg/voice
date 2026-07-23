"""
train.py
--------
مراحل:
  1) خوندن مسیر همه‌ی فایل‌ها + لیبل + نام گوینده‌ی هرکدوم
  2) استخراج فیچر MFCC از هرکدوم (با کش کردن نتیجه)
  3) ارزیابی واقعی با Leave-One-Speaker-Out:
     یعنی به نوبت صدای یک نفر رو کامل کنار می‌ذاریم، روی بقیه train می‌کنیم،
     و می‌بینیم مدل روی صدای «شخصی که اصلاً ندیده» چقدر خوب عمل می‌کنه.
     این تنها روش درست ارزیابیه وقتی گوینده‌های محدود داری، چون یک split رندوم
     ممکنه صدای یک نفر رو هم در train و هم در test بذاره و دقت رو کاذب بالا نشون بده.
  4) در پایان، مدل نهایی رو روی کل داده (همه‌ی گوینده‌ها) train می‌کنیم تا برای
     استفاده‌ی واقعی (predict.py) ذخیره بشه.

اجرا:
    python train.py
"""

import os
import sys
import numpy as np
from sklearn.model_selection import LeaveOneGroupOut, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

from config import MODEL_DIR, FEATURES_CACHE, RANDOM_STATE
from data_loader import load_file_label_pairs
from feature_extraction import extract_features


def build_dataset(use_cache=True):
    """
    فیچرها رو برای همه‌ی فایل‌ها می‌سازه.
    خروجی: X (فیچرها), y (لیبل عدد), groups (نام گوینده‌ی هر نمونه)
    """
    if use_cache and os.path.exists(FEATURES_CACHE):
        print(f"در حال بارگذاری فیچرهای کش‌شده از {FEATURES_CACHE} ...")
        data = np.load(FEATURES_CACHE, allow_pickle=True)
        return data["X"], data["y"], data["groups"]

    triples = load_file_label_pairs()
    if len(triples) == 0:
        print("⚠️  هیچ فایل صوتی‌ای پیدا نشد. اول دیتاست رو داخل پوشه‌ی dataset/ قرار بده.")
        sys.exit(1)

    print(f"تعداد فایل‌های پیدا‌شده: {len(triples)}")
    print("در حال استخراج فیچر MFCC از هر فایل ...")

    X, y, groups = [], [], []
    for i, (filepath, label, speaker) in enumerate(triples, start=1):
        try:
            features = extract_features(filepath)
            X.append(features)
            y.append(label)
            groups.append(speaker)
        except Exception as e:
            print(f"  ✗ خطا در فایل {filepath}: {e}")

        if i % 10 == 0 or i == len(triples):
            print(f"  پردازش شد: {i}/{len(triples)}")

    X = np.array(X)
    y = np.array(y)
    groups = np.array(groups)

    np.savez(FEATURES_CACHE, X=X, y=y, groups=groups)
    print(f"فیچرها ذخیره شدن در {FEATURES_CACHE} (برای اجراهای بعدی سریع‌تر میشه)")

    return X, y, groups


def build_candidates():
    return {
        "SVM (RBF kernel)": SVC(kernel="rbf", C=10, gamma="scale"),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    }


def leave_one_speaker_out_eval(X, y, groups):
    """
    برای هر گوینده به نوبت: صداش رو کنار می‌ذاریم، روی بقیه train می‌کنیم،
    و دقت مدل رو روی همون گوینده‌ی کنارگذاشته‌شده می‌سنجیم.
    این بهترین تخمین از عملکرد واقعی مدل روی «صدای شخص جدید» است.
    """
    logo = LeaveOneGroupOut()
    speakers = sorted(set(groups))

    print(f"\n{'='*60}")
    print(f"ارزیابی Leave-One-Speaker-Out  (تعداد گویندگان: {len(speakers)})")
    print(f"{'='*60}")

    results = {name: [] for name in build_candidates()}

    for train_idx, test_idx in logo.split(X, y, groups):
        held_out_speaker = groups[test_idx][0]
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        print(f"\n--- کنار گذاشتن گوینده: {held_out_speaker} "
              f"(train: {len(train_idx)} نمونه, test: {len(test_idx)} نمونه) ---")

        for name, model in build_candidates().items():
            model.fit(X_train_scaled, y_train)
            preds = model.predict(X_test_scaled)
            acc = accuracy_score(y_test, preds)
            results[name].append(acc)
            print(f"  {name:20s} -> دقت: {acc:.3f}")

    print(f"\n{'='*60}")
    print("میانگین دقت روی گوینده‌های ندیده (مهم‌ترین معیار):")
    print(f"{'='*60}")
    avg_results = {}
    for name, accs in results.items():
        avg = np.mean(accs)
        std = np.std(accs)
        avg_results[name] = avg
        print(f"  {name:20s} -> میانگین: {avg:.3f}  (± {std:.3f})")

    best_name = max(avg_results, key=avg_results.get)
    print(f"\n🏆 بهترین مدل بر اساس ارزیابی speaker-independent: {best_name}")
    return best_name


def train_final_model(X, y, best_model_name):
    """
    مدل نهایی رو روی کل داده (همه‌ی گوینده‌ها) آموزش می‌ده تا برای استفاده‌ی
    واقعی (predict.py روی صداهای جدید) ذخیره بشه.
    """
    print(f"\nآموزش مدل نهایی ({best_model_name}) روی کل داده ...")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = build_candidates()[best_model_name]
    model.fit(X_scaled, y)

    # گزارش روی خود train (فقط برای اطمینان از سالم بودن fit، نه معیار ارزیابی واقعی)
    preds = model.predict(X_scaled)
    print("\nگزارش روی داده‌ی train (صرفاً sanity check - معیار اصلی، نتایج LOSO بالاست):")
    print(classification_report(y, preds, zero_division=0))

    return model, scaler


def main():
    print("گام ۱: ساخت دیتاست فیچرها")
    X, y, groups = build_dataset()
    print(f"شکل کل داده: X={X.shape}, y={y.shape}")
    print(f"گویندگان: {sorted(set(groups))}")

    print("\nگام ۲: ارزیابی speaker-independent (Leave-One-Speaker-Out)")
    best_model_name = leave_one_speaker_out_eval(X, y, groups)

    print("\nگام ۳: آموزش مدل نهایی روی کل داده")
    final_model, scaler = train_final_model(X, y, best_model_name)

    print("\nگام ۴: ذخیره‌ی مدل نهایی")
    model_path = os.path.join(MODEL_DIR, "digit_classifier.joblib")
    scaler_path = os.path.join(MODEL_DIR, "scaler.joblib")
    joblib.dump(final_model, model_path)
    joblib.dump(scaler, scaler_path)
    print(f"مدل ذخیره شد در: {model_path}")
    print(f"scaler ذخیره شد در: {scaler_path}")

    print("\n✅ تمام شد. برای تخمین دقت واقعی مدل روی صدای یک شخص جدید،")
    print("   به میانگین دقت‌های LOSO در گام ۲ نگاه کن (نه گزارش train در گام ۳).")


if __name__ == "__main__":
    main()
