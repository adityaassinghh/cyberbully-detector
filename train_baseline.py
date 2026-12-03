"""Baseline: TF-IDF (character + word n-grams) + Logistic Regression.

Character n-grams survive spelling variation and Hinglish transliteration, so this is a
surprisingly strong baseline. Always report it next to the transformer.

Run:  python -m src.train_baseline
      python -m src.train_baseline --data data/my_dataset.csv --extra data/feedback.csv
"""
from __future__ import annotations

import argparse

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from .config import BASELINE_PATH, REPORTS_DIR, SAMPLE_DATA, force_utf8_stdout
from .data import add_extra, load_labeled_csv, train_val_test_split
from .labels import LABELS
from .metrics import summarize
from .preprocess import normalize


def build_pipeline() -> Pipeline:
    features = FeatureUnion(
        [
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), token_pattern=r"[^\s]+", sublinear_tf=True)),
        ]
    )
    clf = LogisticRegression(C=5.0, max_iter=3000, class_weight="balanced")
    return Pipeline([("features", features), ("clf", clf)])


def main() -> None:
    force_utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(SAMPLE_DATA))
    parser.add_argument("--extra", default=None, help="moderator feedback CSV (text,label) added to training only")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fit-all", action="store_true", help="after evaluating, re-fit the saved model on ALL data")
    args = parser.parse_args()

    df = load_labeled_csv(args.data)
    train, _val, test = train_val_test_split(df, seed=args.seed)  # same split as the transformer
    if args.extra:
        train = add_extra(train, args.extra)
    print(f"train={len(train)}  test={len(test)}  (split by template group: {'group' in df.columns})")

    pipe = build_pipeline()
    pipe.fit([normalize(t) for t in train["text"]], train["label"])

    classes = list(pipe.named_steps["clf"].classes_)
    raw = pipe.predict_proba([normalize(t) for t in test["text"]])
    probs = [[raw[i][classes.index(l)] if l in classes else 0.0 for l in LABELS] for i in range(len(raw))]
    import numpy as np

    summarize("baseline", test, np.array(probs), REPORTS_DIR)

    if args.fit_all:
        # Metrics above stay honest (held-out). The model you SHIP learns from every row.
        everything = df if not args.extra else add_extra(df, args.extra)
        pipe = build_pipeline()
        pipe.fit([normalize(t) for t in everything["text"]], everything["label"])
        print(f"\n--fit-all: final model re-fitted on all {len(everything)} rows (metrics above are from the held-out run).")

    BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe, "labels": LABELS}, BASELINE_PATH)
    print(f"Model saved to {BASELINE_PATH}")
    if str(args.data) == str(SAMPLE_DATA):
        print(
            "\nNOTE: these scores are on SYNTHETIC template data and are optimistic. "
            "Train on real labelled data before quoting any number."
        )


if __name__ == "__main__":
    main()
