"""LiveCodeBench problems excluded before sampling because static exact-output grading cannot score them fairly.

Each entry maps a LiveCodeBench `question_id` (as string) to a one-line reason.
Only add problems whose failure is a dataset/grading defect (interactive I/O flattened to static stdin, or
special-judge problems with multiple valid outputs), never problems that are simply hard.
"""
from __future__ import annotations

import json

LCB_EXCLUDE: dict[str, str] = {
    "abc337_e": "interactive AtCoder problem flattened to static stdin ('3 1' on one line); breaks standard line-by-line parsing",
    "abc311_c": "AtCoder problem accepts any valid directed cycle (multiple valid outputs); exact-output comparison rejects valid cycles",
}


def lcb_exclude_reason(qid, meta=None):
    """Return the exclusion reason for a LiveCodeBench problem, or None if it should be kept."""
    reason = LCB_EXCLUDE.get(str(qid))
    if reason:
        return reason
    if isinstance(meta, str) and meta.strip():
        try:
            meta = json.loads(meta)
        except ValueError:
            meta = None
    if isinstance(meta, dict):
        if meta.get("interactive"):
            return "interactive problem (dataset metadata)"
        if meta.get("special_judge"):
            return "special-judge problem with multiple valid outputs (dataset metadata)"
    return None
