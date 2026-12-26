"""Train and evaluate an improved spam classifier.

Default data: UCI SMS Spam Collection (useful for a demo, but not email-specific).
For real email detection, place a labeled CSV at data/emails.csv with a
'label' column (spam/ham or 1/0) and either 'text' or 'subject'/'body' columns.
"""
from pathlib import Path
from urllib.request import urlretrieve
import zipfile
import warnings

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_score, recall_score, f1_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion

DATA_DIR = Path("data")
MODEL_DIR = Path("models")
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

CUSTOM_DATA = DATA_DIR / "emails.csv"
UCI_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
ZIP_PATH = DATA_DIR / "sms_spam_collection.zip"
UCI_PATH = DATA_DIR / "SMSSpamCollection"


def load_dataset():
    """Load a custom email CSV when present; otherwise download UCI SMS data."""
    if CUSTOM_DATA.exists():
        print(f"Loading custom dataset: {CUSTOM_DATA}")
        frame = pd.read_csv(CUSTOM_DATA)
        if "label" not in frame.columns:
            raise ValueError("emails.csv must contain a 'label' column.")
        if "text" in frame.columns:
            frame["message"] = frame["text"].fillna("").astype(str)
        elif "subject" in frame.columns or "body" in frame.columns:
            subject = frame.get("subject", pd.Series("", index=frame.index)).fillna("").astype(str)
            body = frame.get("body", pd.Series("", index=frame.index)).fillna("").astype(str)
            frame["message"] = ("Subject: " + subject + "\n" + body).str.strip()
        else:
            raise ValueError("emails.csv needs 'text' or 'subject'/'body' columns.")
        labels = frame["label"].astype(str).str.strip().str.lower()
        mapping = {"ham": 0, "not spam": 0, "not_spam": 0, "0": 0,
                   "spam": 1, "1": 1}
        frame["target"] = labels.map(mapping)
        frame = frame.dropna(subset=["target"])
        return frame[["message", "target"]]

    if not UCI_PATH.exists():
        print("Downloading UCI SMS Spam Collection...")
        urlretrieve(UCI_URL, ZIP_PATH)
        with zipfile.ZipFile(ZIP_PATH, "r") as archive:
            archive.extract("SMSSpamCollection", DATA_DIR)

    frame = pd.read_csv(
        UCI_PATH, sep="\t", header=None, names=["label", "message"], encoding="utf-8"
    )
    frame["target"] = frame["label"].map({"ham": 0, "spam": 1})
    return frame[["message", "target"]]


def build_model():
    # Word features capture meaningful terms and phrases; character features
    # help with misspellings, obfuscation and unusual spam formatting.
    features = FeatureUnion([
        ("word_tfidf", TfidfVectorizer(
            lowercase=True, strip_accents="unicode",
            ngram_range=(1, 2), min_df=2, max_df=0.98,
            sublinear_tf=True, max_features=120000
        )),
        ("char_tfidf", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5),
            min_df=2, sublinear_tf=True, max_features=80000
        )),
    ])
    return Pipeline([
        ("features", features),
        ("classifier", LogisticRegression(
            max_iter=2000, class_weight="balanced",
            solver="liblinear", random_state=42
        )),
    ])


def choose_threshold(y_true, probabilities):
    """Choose the validation threshold with the best F1 score."""
    best_threshold, best_f1 = 0.50, -1.0
    for threshold in [i / 100 for i in range(20, 81, 2)]:
        predicted = (probabilities >= threshold).astype(int)
        score = f1_score(y_true, predicted, zero_division=0)
        if score > best_f1:
            best_threshold, best_f1 = threshold, score
    return best_threshold


def main():
    df = load_dataset().dropna()
    df["message"] = df["message"].astype(str).str.strip()
    df = df[df["message"] != ""].drop_duplicates(subset=["message"])
    df["target"] = df["target"].astype(int)

    if df["target"].nunique() != 2:
        raise ValueError("Dataset must contain both spam and non-spam examples.")

    # Separate test data first. Threshold selection uses validation data only.
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        df["message"], df["target"], test_size=0.20,
        random_state=42, stratify=df["target"]
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.20,
        random_state=42, stratify=y_train_val
    )

    model = build_model()
    print("Training model...")
    model.fit(X_train, y_train)

    val_prob = model.predict_proba(X_val)[:, 1]
    threshold = choose_threshold(y_val, val_prob)
    print(f"Selected spam threshold from validation data: {threshold:.2f}")

    # Final independent test evaluation.
    test_prob = model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= threshold).astype(int)

    print(f"\nTest accuracy: {accuracy_score(y_test, test_pred) * 100:.2f}%")
    print(f"Spam precision: {precision_score(y_test, test_pred, zero_division=0):.3f}")
    print(f"Spam recall:    {recall_score(y_test, test_pred, zero_division=0):.3f}")
    print(f"Spam F1-score:  {f1_score(y_test, test_pred, zero_division=0):.3f}")
    print("\nClassification report:")
    print(classification_report(
        y_test, test_pred, labels=[0, 1],
        target_names=["Not Spam", "Spam"], zero_division=0
    ))
    print("Confusion matrix (rows=actual, columns=predicted):")
    print(confusion_matrix(y_test, test_pred, labels=[0, 1]))

    # Refit on all available data after evaluation; keep the validation-derived
    # threshold as the operating point for the saved model.
    final_model = build_model()
    final_model.fit(df["message"], df["target"])
    artifact = {
        "model": final_model,
        "threshold": float(threshold),
        "classes": {"not_spam": 0, "spam": 1},
        "training_data": "custom email CSV" if CUSTOM_DATA.exists() else "UCI SMS Spam Collection",
        "warning": "SMS-trained models may not generalize reliably to real emails."
    }
    output_path = MODEL_DIR / "spam_classifier.joblib"
    joblib.dump(artifact, output_path)
    print(f"\nSaved model to {output_path}")


if __name__ == "__main__":
    main()
