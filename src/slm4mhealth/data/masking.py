"""Deterministic sentence/line-level target-language masking for MIMIC-IV notes."""

from __future__ import annotations

import re

import pandas as pd

NOTE_MASK_POLICY_VERSION = "sentence-target-v1"
MASK_TOKEN = "[TARGET_INFORMATION_REMOVED]"

_TARGET_LANGUAGE_RE = re.compile(
    r"(?:"
    r"\b(?:expired|deceased|died|dies|death|dead|mortality|survived|survival)\b|"
    r"\b(?:readmission|readmitted|readmit|re-admission|re-admitted)\b|"
    r"\b(?:length\s+of\s+stay|los)\b|"
    r"\bdischarge\s+disposition\b|"
    r"\bdisposition\s*:\s*"
    r")",
    flags=re.IGNORECASE,
)


def mask_note_target_language(text: object) -> str:
    """Replace any sentence or line containing explicit outcome language.

    Matches the ``sentence-target-v1`` policy described in Section II and the
    Appendix: explicit statements of mortality, readmission, length of stay, or
    discharge disposition are replaced with ``[TARGET_INFORMATION_REMOVED]``.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    value = str(text)
    segments = re.split(r"(?<=[.!?])\s+|\n+", value)
    cleaned = [
        MASK_TOKEN if _TARGET_LANGUAGE_RE.search(segment) else segment
        for segment in segments
    ]
    return " ".join(segment.strip() for segment in cleaned if segment.strip())
