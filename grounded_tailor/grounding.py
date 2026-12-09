"""Deterministic grounding checks.

No model call happens here. These functions decide whether a drafted bullet is
supported by the source resume, so the guarantee does not depend on how well
the model behaves.
"""

from __future__ import annotations

import json
import re

# A number token: 12, 4,581, 3.5, 40%. Not part of a word (so "EC2" is not a number).
_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?%?(?![\w])")


def numbers(text: str) -> set[str]:
    """Every number in ``text``, normalized (commas removed)."""
    return {n.replace(",", "") for n in _NUMBER.findall(text)}


def mentions(term: str, text: str) -> bool:
    """True when ``term`` appears in ``text`` as a whole token, case-insensitive.

    "Go" does not match "Google"; "C++" and "Node.js" match literally.
    """
    term = term.strip()
    if not term:
        return False
    pattern = rf"(?<![\w]){re.escape(term)}(?![\w])"
    return re.search(pattern, text, re.IGNORECASE) is not None


def split_skills(skills: list[str], resume: str) -> tuple[list[str], list[str]]:
    """Partition job skills into (supported by the resume, gaps)."""
    supported = [s for s in skills if mentions(s, resume)]
    gaps = [s for s in skills if not mentions(s, resume)]
    return supported, gaps


def bullet_issues(bullet: str, resume: str, gaps: list[str]) -> list[str]:
    """Reasons a bullet is not grounded in the resume. Empty list means grounded."""
    issues = [f"number '{n}' does not appear in the resume" for n in sorted(numbers(bullet) - numbers(resume))]
    issues += [f"claims '{g}', which the resume does not support" for g in gaps if mentions(g, bullet)]
    return issues


def coverage(bullets: list[str], supported: list[str]) -> float:
    """Share of resume-supported job skills that the bullets actually use."""
    if not supported:
        return 1.0
    hit = sum(1 for s in supported if any(mentions(s, b) for b in bullets))
    return hit / len(supported)


def parse_json_object(text: str) -> dict:
    """Parse the first JSON object in a model reply (tolerates ```json fences and prose)."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"no JSON object in model reply: {text[:200]!r}")
    return json.loads(text[start : end + 1])
