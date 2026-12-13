"""Turn the raw per-repetition model score into the grade the score window shows.

Raw Pairwise Head scores are not comparable across exercises: the proxy label gives
some exercises systematically lower scores, and within one exercise the spread is
only a few points. To keep every exercise fair, each coach template has its own
reference (``score_reference.json``, built by ``evaluation/build_score_reference.py``):
the raw scores of the other Fit3D subjects' repetitions against *that* template, scored
exactly like the runtime. A repetition's relative score is its percentile in that
reference; the grade uses fixed percentile cut-offs (Good >= 50, Fair >= 15, otherwise
Needs work; the UI shows the Chinese labels in ``GRADES``), so on Fit3D people every
exercise yields the same share of grades (50/35/15%). Unknown templates fall back to the
pooled reference of all templates.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

REFERENCE_PATH = Path(__file__).with_name("score_reference.json")
# Fit3D reference people mostly perform correctly, so only the bottom 15% of their
# repetitions count as "Needs work" and the top half as "Good" (2026-12-10;
# thirds made a third of correct repetitions "Needs work").
GOOD_FROM = 50.0
FAIR_FROM = 15.0
GRADES = ("需加強", "普通", "好")


@lru_cache(maxsize=1)
def _reference() -> dict:
    return json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))


def _table(template_name: Optional[str]) -> tuple[list[float], list[float]]:
    ref = _reference()
    entry = ref["templates"].get(str(template_name)) if template_name else None
    percentiles = (entry or ref["pooled"])["percentiles"]
    return list(percentiles), list(ref["percentile_steps"])


def display_score(raw_score: float, template_name: Optional[str] = None) -> float:
    """Relative score 0-100: share of the template's reference repetitions scoring lower."""

    raw, steps = _table(template_name)
    return float(np.interp(float(raw_score), raw, steps))


def grade(display: float) -> str:
    if display >= GOOD_FROM:
        return GRADES[2]
    if display >= FAIR_FROM:
        return GRADES[1]
    return GRADES[0]


def has_reference(template_name: Optional[str]) -> bool:
    return bool(template_name) and str(template_name) in _reference()["templates"]


__all__ = ["GRADES", "REFERENCE_PATH", "display_score", "grade", "has_reference"]
