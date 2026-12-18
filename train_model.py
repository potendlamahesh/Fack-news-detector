"""Train a fake news classifier (TF-IDF + Logistic Regression).

Usage:
    python train_model.py                       # demo data (data/sample_news.csv)
    python train_model.py --real True.csv --fake Fake.csv   # Kaggle "Fake and Real News" dataset

The Kaggle files need a `text` column (and optionally `title`). Output:
    model.joblib   trained pipeline
    metrics.json   accuracy / precision / recall / F1 on a held-out test split
"""
import argparse
import json

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def load_data(real_path, fake_path, demo_path):
    if real_path and fake_path:
        real = pd.read_csv(real_path)
        fake = pd.read_csv(fake_path)
        for df, label in ((real, "REAL"), (fake, "FAKE")):
            title = df["title"].fillna("") if "title" in df else ""
            df["text"] = (title + " " + df["text"].fillna("")).str.strip()
            df["label"] = label
        data = pd.concat([real[["text", "label"]], fake[["text", "label"]]])
        source = "kaggle"
    else:
        data = pd.read_csv(demo_path)
        source = "demo"
    return data.dropna().drop_duplicates(subset="text").sample(frac=1, random_state=42), source


def build_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_df=0.9, min_df=1, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real")
    ap.add_argument("--fake")
    ap.add_argument("--demo", default="data/sample_news.csv")
    ap.add_argument("--out", default="model.joblib")
    args = ap.parse_args()

    data, source = load_data(args.real, args.fake, args.demo)
    X_train, X_test, y_train, y_test = train_test_split(
        data["text"], data["label"], test_size=0.2, random_state=42, stratify=data["label"])

    model = build_pipeline().fit(X_train, y_train)
    pred = model.predict(X_test)
    p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average="macro", zero_division=0)
    metrics = {"dataset": source, "train_size": len(X_train), "test_size": len(X_test),
               "accuracy": round(accuracy_score(y_test, pred), 4),
               "precision_macro": round(p, 4), "recall_macro": round(r, 4), "f1_macro": round(f1, 4)}
    print(classification_report(y_test, pred, zero_division=0))
    print(json.dumps(metrics, indent=2))
    joblib.dump(model, args.out)
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
