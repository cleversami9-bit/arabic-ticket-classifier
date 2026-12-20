"""Train and evaluate a small Arabic support-ticket classifier.

The point of this project is the evaluation, not the model: a plain
TF-IDF + linear model, measured on a held-out split, with the confusion
matrix printed so the failure modes are visible.
"""
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from textnorm import normalize

DATA = Path(__file__).parent / "data" / "tickets.csv"


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=normalize, analyzer="word",
                                  ngram_range=(1, 2), min_df=1)),
        ("clf", LogisticRegression(max_iter=1000, C=4.0)),
    ])


def main() -> None:
    df = pd.read_csv(DATA)
    df["text"] = df["text"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.3, random_state=42, stratify=df["label"]
    )
    model = build_pipeline().fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"hold-out accuracy: {(pred == y_test).mean():.0%}  (n_test={len(y_test)})\n")
    print(classification_report(y_test, pred, zero_division=0))

    labels = sorted(df["label"].unique())
    cm = confusion_matrix(y_test, pred, labels=labels)
    print("confusion matrix (rows = true, columns = predicted)")
    print("            " + "".join(f"{l:>10}" for l in labels))
    for label, row in zip(labels, cm):
        print(f"{label:>10}  " + "".join(f"{v:>8}" for v in row))

    cv_pred = cross_val_predict(build_pipeline(), df["text"], df["label"], cv=5)
    print(f"\n5-fold cross-validated accuracy: {(cv_pred == df['label'].values).mean():.0%}")


if __name__ == "__main__":
    main()
