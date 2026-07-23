"""
predict.py
----------
برای تست مدل آموزش‌دیده روی یک فایل صوتی جدید (که مدل قبلاً ندیده).

اجرا:
    python predict.py path/to/audio.wav
"""

import sys
import os
import joblib
import numpy as np

from config import MODEL_DIR
from feature_extraction import extract_features


def load_model():
    model_path = os.path.join(MODEL_DIR, "digit_classifier.joblib")
    scaler_path = os.path.join(MODEL_DIR, "scaler.joblib")

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        print("⚠️  مدل آموزش‌دیده پیدا نشد. اول train.py رو اجرا کن.")
        sys.exit(1)

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler


def predict_digit(filepath, model=None, scaler=None):
    if model is None or scaler is None:
        model, scaler = load_model()

    features = extract_features(filepath).reshape(1, -1)
    features_scaled = scaler.transform(features)

    prediction = model.predict(features_scaled)[0]

    # اگه مدل احتمال هم بده (SVM با probability=True یا RandomForest)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features_scaled)[0]
        confidence = max(probs)
        return prediction, confidence

    return prediction, None


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("استفاده: python predict.py path/to/audio.wav")
        sys.exit(1)

    audio_path = sys.argv[1]
    if not os.path.exists(audio_path):
        print(f"فایل پیدا نشد: {audio_path}")
        sys.exit(1)

    digit, confidence = predict_digit(audio_path)

    print(f"فایل: {audio_path}")
    print(f"عدد پیش‌بینی‌شده: {digit}")
    if confidence is not None:
        print(f"میزان اطمینان: {confidence:.2%}")
