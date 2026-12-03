"""Label set and the decision rule that turns probabilities into a moderation flag."""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

LABELS = ["safe", "offensive", "bullying", "threat"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}

# Checked from most to least severe. The first class whose probability clears its
# threshold wins, even if "safe" has the highest probability. Missing a real threat
# is worse than reviewing a false alarm, so the threat threshold is the lowest.
SEVERITY_DESC = ["threat", "bullying", "offensive"]
DEFAULT_THRESHOLDS = {"threat": 0.35, "bullying": 0.45, "offensive": 0.50}


def decide(
    probs: Sequence[float], thresholds: Optional[Mapping[str, float]] = None
) -> tuple[str, float]:
    """probs must be in LABELS order. Returns (label, probability of that label)."""
    limits = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    for label in SEVERITY_DESC:
        p = float(probs[LABEL2ID[label]])
        if p >= limits[label]:
            return label, p
    return "safe", float(probs[LABEL2ID["safe"]])
