"""Evaluation that reflects how the model is actually used (threshold rule, not argmax)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from .labels import LABELS, decide


def summarize(name: str, test_df: pd.DataFrame, probs: np.ndarray, out_dir: Path, thresholds=None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    y_true = test_df["label"].tolist()
    y_argmax = [LABELS[i] for i in probs.argmax(axis=1)]
    decisions = [decide(p, thresholds) for p in probs]
    y_pred = [d[0] for d in decisions]

    report = classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    macro_f1_argmax = f1_score(y_true, y_argmax, labels=LABELS, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)

    y_true_arr, y_pred_arr = np.array(y_true), np.array(y_pred)
    safe_mask = y_true_arr == "safe"
    false_alarm_rate = float((y_pred_arr[safe_mask] != "safe").mean()) if safe_mask.any() else None
    harmful_mask = ~safe_mask
    missed_harmful_rate = float((y_pred_arr[harmful_mask] == "safe").mean()) if harmful_mask.any() else None

    per_lang = {}
    for lang, grp in test_df.groupby("lang"):
        if len(grp) < 10:
            continue
        idx = grp.index.to_numpy()
        present = sorted(set(y_true_arr[idx]))
        per_lang[str(lang)] = {
            "n": int(len(grp)),
            "macro_f1": float(f1_score(y_true_arr[idx], y_pred_arr[idx], labels=present, average="macro", zero_division=0)),
        }

    print(f"\n===== {name}: test results ({len(test_df)} messages) =====")
    print(f"Macro F1 (deployed threshold rule): {macro_f1:.3f}   |   plain argmax: {macro_f1_argmax:.3f}")
    print(f"Safe messages wrongly flagged (false-alarm rate): {false_alarm_rate:.1%}" if false_alarm_rate is not None else "")
    print(f"Harmful messages missed (called safe):            {missed_harmful_rate:.1%}" if missed_harmful_rate is not None else "")
    rows = {l: report[l] for l in LABELS}
    print("\nPer-class:")
    print(pd.DataFrame(rows).T[["precision", "recall", "f1-score", "support"]].round(3).to_string())
    print("\nConfusion matrix (rows = true, cols = predicted):")
    print(pd.DataFrame(cm, index=LABELS, columns=LABELS).to_string())
    if per_lang:
        print("\nBy language:")
        for lang, v in per_lang.items():
            print(f"  {lang:<10} n={v['n']:<5} macro F1 = {v['macro_f1']:.3f}")

    errors = test_df.assign(
        predicted=y_pred, confidence=[round(d[1], 3) for d in decisions]
    ).loc[lambda d: d["label"] != d["predicted"], ["text", "label", "predicted", "confidence", "lang"]]
    errors.to_csv(out_dir / f"{name}_errors.csv", index=False, encoding="utf-8")

    metrics = {
        "model": name,
        "n_test": int(len(test_df)),
        "macro_f1": float(macro_f1),
        "macro_f1_argmax": float(macro_f1_argmax),
        "false_alarm_rate": false_alarm_rate,
        "missed_harmful_rate": missed_harmful_rate,
        "per_class": {l: {k: float(v) for k, v in report[l].items()} for l in LABELS},
        "per_language": per_lang,
        "confusion_matrix": {"labels": LABELS, "matrix": cm.tolist()},
    }
    (out_dir / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_dir / (name + '_metrics.json')}  and  {out_dir / (name + '_errors.csv')}")
    return metrics
