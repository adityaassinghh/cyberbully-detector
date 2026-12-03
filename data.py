"""Dataset loading and leakage-aware splitting (shared by both trainers)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from .labels import LABELS


def load_labeled_csv(path: str | Path) -> pd.DataFrame:
    """CSV needs columns: text, label. Optional: lang (en/hinglish), group."""
    df = pd.read_csv(path, encoding="utf-8")
    missing = {"text", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing column(s): {sorted(missing)}")
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    bad = sorted(set(df["label"]) - set(LABELS))
    if bad:
        raise ValueError(f"Unknown label(s) {bad}. Expected only: {LABELS}")
    if "lang" not in df.columns:
        df["lang"] = "unknown"
    return df.reset_index(drop=True)


def _split(df: pd.DataFrame, test_size: float, seed: int):
    # If a `group` column exists (e.g. template id) keep each group on ONE side,
    # otherwise near-duplicate messages leak from train into test.
    if "group" in df.columns and df["group"].notna().all():
        # Class-balanced AND group-disjoint: one fold of a stratified group k-fold.
        splitter = StratifiedGroupKFold(n_splits=max(2, round(1 / test_size)), shuffle=True, random_state=seed)
        a, b = next(splitter.split(df, df["label"], groups=df["group"]))
    else:
        a, b = train_test_split(
            np.arange(len(df)), test_size=test_size, stratify=df["label"], random_state=seed
        )
    return df.iloc[a].reset_index(drop=True), df.iloc[b].reset_index(drop=True)


def train_val_test_split(df: pd.DataFrame, seed: int = 42, test_size: float = 0.2, val_size: float = 0.1):
    trainval, test = _split(df, test_size, seed)
    train, val = _split(trainval, val_size / (1 - test_size), seed)
    return train, val, test


def add_extra(train: pd.DataFrame, extra_path: str | Path) -> pd.DataFrame:
    """Append moderator feedback (text,label) to the TRAIN split only."""
    extra = load_labeled_csv(extra_path)
    extra["lang"] = "feedback"
    print(f"+ {len(extra)} moderator-reviewed rows added to training from {extra_path}")
    return pd.concat([train, extra[["text", "label", "lang"]]], ignore_index=True)
