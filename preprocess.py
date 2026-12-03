"""Text normalisation for English + Roman-script Hindi (Hinglish) chat messages.

Handles the usual evasion tricks: ELONGATION (stuuupid), leetspeak (l0ser),
zero-width characters, fancy unicode letters, spelling variants (paagal / pagal),
and masks links, emails, phone numbers and @mentions.

Known limits: spaced-out letters ("s t u p i d") and heavy code-mixing in
Devanagari are not normalised; the transformer model copes better with those.
"""
from __future__ import annotations

import re
import unicodedata

_EMOJI = "\U0001F300-\U0001FAFF☀-➿"

_ZERO_WIDTH_RE = re.compile("[​-‍﻿]")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.I)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_PHONE_RE = re.compile(r"(?<!\w)\+?\d[\d\s\-]{8,}\d(?!\w)")
_MENTION_RE = re.compile(r"@\w+")
_EMOJI_RE = re.compile(f"[{_EMOJI}]")
_ELONGATION_RE = re.compile(r"([^\W\d_])\1{2,}")  # letters only, so 1000 stays 1000
_PUNCT_REPEAT_RE = re.compile(r"([!?])\1+")
_PUNCT_SPLIT_RE = re.compile(r"([!?]+)")
_LEET_RE = re.compile(r"(?<=[a-z])[01345@$]+(?=[a-z])")  # only inside a word
_JUNK_RE = re.compile(f"[^\\w\\s<>!?{_EMOJI}]")

_LEET_MAP = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "@": "a", "$": "s"}

# Spelling variants of common Roman-script Hindi words -> one canonical form.
# Extend freely; the character n-grams / transformer cover the rest.
HINGLISH_CANON = {
    "paagal": "pagal", "pagaal": "pagal", "pagl": "pagal", "pagall": "pagal",
    "bevakoof": "bewakoof", "bewkoof": "bewakoof", "bewakuf": "bewakoof",
    "bevkoof": "bewakoof", "bevakuf": "bewakoof",
    "gadhaa": "gadha", "gadhe": "gadha",
    "nalayk": "nalayak", "nalaayak": "nalayak",
    "ulloo": "ullu", "ulu": "ullu",
    "nikama": "nikamma", "nikammaa": "nikamma",
    "bekaar": "bekar",
    "phaltu": "faltu", "falthu": "faltu",
    "tuu": "tu", "tujhko": "tujhe", "mujko": "mujhe",
    "maarunga": "marunga", "maarenge": "marenge",
}


def normalize(text: object) -> str:
    """Lower-case, de-obfuscate and tidy a chat message for the models."""
    if text is None:
        return ""
    t = unicodedata.normalize("NFKC", str(text)).lower()
    t = _ZERO_WIDTH_RE.sub("", t)
    t = _URL_RE.sub(" <url> ", t)
    t = _EMAIL_RE.sub(" <email> ", t)
    t = _PHONE_RE.sub(" <phone> ", t)
    t = _MENTION_RE.sub(" <user> ", t)
    t = _LEET_RE.sub(lambda m: "".join(_LEET_MAP[c] for c in m.group(0)), t)
    t = _ELONGATION_RE.sub(r"\1\1", t)
    t = _PUNCT_REPEAT_RE.sub(r"\1\1", t)
    t = _PUNCT_SPLIT_RE.sub(r" \1 ", t)
    t = _EMOJI_RE.sub(lambda m: f" {m.group(0)} ", t)
    t = _JUNK_RE.sub(" ", t)
    return " ".join(HINGLISH_CANON.get(w, w) for w in t.split())


def mask_pii(text: object) -> str:
    """Mask links, emails, phone numbers and @mentions BEFORE anything is stored."""
    t = "" if text is None else str(text)
    t = _URL_RE.sub("<url>", t)
    t = _EMAIL_RE.sub("<email>", t)
    t = _PHONE_RE.sub("<phone>", t)
    t = _MENTION_RE.sub("@user", t)
    return t.strip()
