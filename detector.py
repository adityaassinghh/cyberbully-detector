"""Inference wrapper used by the API, the dashboard and the tests.

    from src.detector import Detector
    det = Detector()                       # transformer if trained, otherwise baseline
    det.predict("tu bilkul bewakoof hai")  # -> dict with label, confidence, flagged, top_words ...

Env vars: CB_BACKEND = auto | baseline | transformer     CB_MODEL_PATH = custom model location
"""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Mapping, Optional

import numpy as np

from .config import BASELINE_PATH, TRANSFORMER_DIR
from .labels import LABELS, decide
from .preprocess import normalize


class _BaselineBackend:
    name = "baseline"

    def __init__(self, path: Path):
        import joblib

        if not Path(path).exists():
            raise FileNotFoundError(
                f"No baseline model at {path}. Run:  python -m src.make_sample_data  then  python -m src.train_baseline"
            )
        bundle = joblib.load(path)
        self.pipeline = bundle["pipeline"]
        self.classes = list(self.pipeline.named_steps["clf"].classes_)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        raw = self.pipeline.predict_proba(texts)
        out = np.zeros((len(texts), len(LABELS)))
        for j, label in enumerate(LABELS):
            if label in self.classes:
                out[:, j] = raw[:, self.classes.index(label)]
        return out


class _TransformerBackend:
    name = "transformer"

    def __init__(self, path: Path):
        import torch  # lazy: the baseline works without torch installed
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        labels = json.loads((Path(path) / "labels.json").read_text(encoding="utf-8"))
        if labels != LABELS:
            raise ValueError(f"Model labels {labels} do not match {LABELS}")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).to(self.device).eval()

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        chunks = []
        for i in range(0, len(texts), 32):
            enc = self.tokenizer(
                texts[i : i + 32], truncation=True, max_length=128, padding=True, return_tensors="pt"
            ).to(self.device)
            with self._torch.no_grad():
                logits = self.model(**enc).logits
            chunks.append(self._torch.softmax(logits, dim=-1).cpu().numpy())
        return np.concatenate(chunks)


class Detector:
    def __init__(self, backend: Optional[str] = None, model_path: Optional[str] = None):
        backend = (backend or os.getenv("CB_BACKEND", "auto")).lower()
        model_path = model_path or os.getenv("CB_MODEL_PATH")
        has_transformer = (TRANSFORMER_DIR / "config.json").exists()

        if backend == "auto":
            if has_transformer:
                try:
                    self._backend = _TransformerBackend(Path(model_path or TRANSFORMER_DIR))
                except ImportError:
                    warnings.warn("torch/transformers not installed - falling back to the baseline model.")
                    self._backend = _BaselineBackend(BASELINE_PATH)
            else:
                self._backend = _BaselineBackend(Path(model_path or BASELINE_PATH))
        elif backend == "transformer":
            self._backend = _TransformerBackend(Path(model_path or TRANSFORMER_DIR))
        elif backend == "baseline":
            self._backend = _BaselineBackend(Path(model_path or BASELINE_PATH))
        else:
            raise ValueError("backend must be auto, baseline or transformer")
        self.backend_name = self._backend.name

    # ------------------------------------------------------------------ core
    def _proba(self, texts: list[str]) -> np.ndarray:
        return self._backend.predict_proba([normalize(t) for t in texts])

    def predict(
        self,
        text: str,
        explain: bool = True,
        thresholds: Optional[Mapping[str, float]] = None,
    ) -> dict:
        probs = self._proba([text])[0]
        label, confidence = decide(probs, thresholds)
        top_words = self._explain(text, label) if (explain and label != "safe") else []
        return {
            "text": text,
            "label": label,
            "confidence": round(confidence, 4),
            "flagged": label != "safe",
            "probs": {l: round(float(p), 4) for l, p in zip(LABELS, probs)},
            "top_words": top_words,
            "backend": self.backend_name,
        }

    def predict_batch(self, texts: list[str], thresholds: Optional[Mapping[str, float]] = None) -> list[dict]:
        probs = self._proba(texts)
        results = []
        for text, p in zip(texts, probs):
            label, confidence = decide(p, thresholds)
            results.append(
                {
                    "text": text,
                    "label": label,
                    "confidence": round(confidence, 4),
                    "flagged": label != "safe",
                    "probs": {l: round(float(v), 4) for l, v in zip(LABELS, p)},
                    "top_words": [],
                    "backend": self.backend_name,
                }
            )
        return results

    # ------------------------------------------------------------- explanation
    def _explain(self, text: str, label: str, max_words: int = 40, top_k: int = 3) -> list[dict]:
        """Occlusion: drop one word at a time and see how much the flagged class loses.

        Model-agnostic (works for baseline and transformer) and needs no extra libraries.
        """
        words = text.split()[:max_words]
        if len(words) < 2:
            return []
        variants = [" ".join(words[:i] + words[i + 1 :]) for i in range(len(words))]
        variants.append(" ".join(words))  # reference: same truncation as the variants
        probs = self._proba(variants)
        col = LABELS.index(label)
        drops = probs[-1, col] - probs[:-1, col]
        order = np.argsort(-drops)[:top_k]
        return [{"word": words[i], "impact": round(float(drops[i]), 3)} for i in order if drops[i] > 0.02]
