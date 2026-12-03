"""The one place where a chat message becomes a stored, scored record."""
from __future__ import annotations

from typing import Mapping, Optional

from . import db
from .preprocess import mask_pii


def ingest(
    detector,
    channel: str,
    author: str,
    text: str,
    thresholds: Optional[Mapping[str, float]] = None,
) -> dict:
    """Mask PII -> score -> store. The raw, unmasked text is never written to disk."""
    masked = mask_pii(text)
    result = detector.predict(masked, thresholds=thresholds)
    message_id = db.add_message(channel, author, masked, result)
    return {"id": message_id, **result}
