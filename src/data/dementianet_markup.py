"""Translate DementiaNet's transcript markup into the project's own form.

The two corpora mark the same things differently:

    DementiaNet        PROCESS-2            what it is
    [PAUSE 1.2s]       (1.2 seconds)        a silence, with its length
    [LAUGHTER]         (laughs)             a vocalisation by the speaker
    [COUGH]            (coughs)
    [SIGH]             (sighs)
    [UNINTELLIGIBLE]   (unintelligible)     speech nobody could make out

Translating here, instead of teaching the feature extractor a second set of
patterns, keeps one definition of what a pause is. `transcript_features` then
counts both corpora with the same code, which is the only way their numbers
can be put in the same table.

What is deliberately NOT translated: anything not in the map. It is left
alone, surfaces as `unknown` in the annotation inventory, and gets counted
there rather than silently dropped.
"""
from __future__ import annotations

import re

#: DementiaNet tag -> the inner text PROCESS-2 would have written.
EVENTS = {
    "laughter": "laughs",
    "giggling": "laughs",
    "cough": "coughs",
    "sigh": "sighs",
    "groan / vocalization": "groans",
    "grunt": "grunts",
    "hoarse voice": "hoarse voice",
    "sniff": "sniffs",
    "unintelligible": "unintelligible",
}

_PAUSE = re.compile(r"\[\s*PAUSE\s+(\d+(?:\.\d+)?)\s*s(?:ec(?:onds?)?)?\s*\]",
                    re.I)
_TAG = re.compile(r"\[([^\]]*)\]")


def translate(text: str) -> tuple[str, list[str]]:
    """Return (text in PROCESS-2 markup, tags left untranslated)."""
    if not isinstance(text, str):
        return "", []

    out = _PAUSE.sub(lambda m: f"({m.group(1)} seconds)", text)

    unknown: list[str] = []

    def one(m):
        key = re.sub(r"\s+", " ", m.group(1).strip().lower())
        if key in EVENTS:
            return f"({EVENTS[key]})"
        unknown.append(m.group(0))
        return m.group(0)

    return _TAG.sub(one, out), unknown
