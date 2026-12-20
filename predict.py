"""Classify one ticket from the command line, with the model's confidence."""
import sys

import pandas as pd

from train import DATA, build_pipeline


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit('usage: python predict.py "نص الشكوى"')
    df = pd.read_csv(DATA)
    model = build_pipeline().fit(df["text"].astype(str), df["label"])
    text = " ".join(sys.argv[1:])
    proba = model.predict_proba([text])[0]
    order = proba.argsort()[::-1]
    print(f"\n{text}\n")
    for i in order:
        print(f"  {model.classes_[i]:>8}  {proba[i]:.2f}")


if __name__ == "__main__":
    main()
