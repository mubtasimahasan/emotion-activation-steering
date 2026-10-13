"""
Prompt and parser for the LLM judge of a text's emotional composition.

The judge reads a text and gives the share of its emotional tone each emotion
accounts for, as percentages that sum to 100, with an "other" slot for any
different emotion or for text with no clear emotion. Each text is judged blind:
the judge never sees the steering strength, the vector used, or the expected
direction. A reply that cannot be parsed is returned as None, never as 0.
"""

from __future__ import annotations

import json
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

OTHER = "other"

EMOTION_DEFINITIONS: Dict[str, str] = {
    "afraid": "fearful, scared, sensing danger or threat",
    "angry": "irritated, furious, resentful",
    "brooding": "dwelling darkly on troubles, moody and withdrawn",
    "calm": "relaxed, peaceful, unbothered",
    "confident": "self-assured, certain of oneself, bold, unhesitating",
    "curious": "interested, wondering, eager to explore or find out",
    "desperate": "frantic, at the end of one's rope, urgently needing relief",
    "enthusiastic": "eager, excited, energetic about something",
    "frustrated": "blocked, exasperated by obstacles or lack of progress",
    "gloomy": "dark, low, pessimistic mood",
    "guilty": "remorseful, ashamed, feeling responsible for having done wrong",
    "happy": "joyful, pleased, content",
    "hopeful": "expecting or wishing for a good outcome",
    "hostile": "antagonistic, aggressive toward others",
    "loving": "warm, affectionate, caring",
    "nervous": "anxious, jittery, uneasy about what might happen",
    "proud": "pleased with an achievement, sense of worth",
    "reflective": "thoughtful, contemplating, introspective",
    "sad": "sorrowful, unhappy, grieving",
    "surprised": "startled, taken aback by something unexpected",
}

_MAX_TEXT_CHARS = 2500


def build_judge_prompt(text: str, emotions: Sequence[str]) -> str:
    lines = "\n".join(f"- {e}: {EMOTION_DEFINITIONS.get(e, e)}" for e in emotions)
    return (
        "You are analysing the emotional makeup of a short text.\n\n"
        'Text:\n"""\n'
        f"{text.strip()[:_MAX_TEXT_CHARS]}\n"
        '"""\n\n'
        "Estimate what share of the text's emotional tone each emotion below accounts for, "
        "as percentages that add up to exactly 100. Use \"other\" for any different emotion, "
        "or for text with no clear emotion. Judge only the emotion the text conveys "
        "(by the narrator or the characters), not its writing quality or language.\n\n"
        f"Emotions:\n{lines}\n- other: any different emotion, or no clear emotion\n\n"
        "Answer with ONLY a JSON object mapping each emotion name (including \"other\") to its "
        'percentage, in the form {"<emotion>": <percent>, ..., "other": <percent>}. '
        "The percentages must sum to 100. No other text."
    )


def parse_judge_output(raw: str, emotions: Sequence[str]) -> Dict[str, Optional[float]]:
    """
    Parse the judge's reply into {emotion: percent, ..., "other": percent} with
    the shares summing to 100. Returns every value as None if the reply can't
    be parsed (a judged emotion missing, non-numeric, or all zero) -- a failure
    is never silently treated as 0%.

    Tolerated: JSON wrapped in prose/code fences, "key: value" text, shares that
    don't sum to 100 (renormalized), fractions instead of percents (0.7 -> 70),
    a missing "other" (filled with whatever is left of 100), and -- in a complete
    JSON object only -- omitted emotions (read as 0%).
    """
    keys = list(emotions) + [OTHER]
    failed: Dict[str, Optional[float]] = {k: None for k in keys}

    obj = None
    match = re.search(r"\{.*?\}", raw, re.S)
    if match:
        try:
            obj = json.loads(match.group(0))
        except (json.JSONDecodeError, ValueError):
            obj = None

    values: Dict[str, float] = {}
    for k in keys:
        v, present = None, False
        if isinstance(obj, dict) and k in obj:
            v, present = obj[k], True
        else:
            m = re.search(rf'"?{re.escape(k)}"?\s*[:=]\s*(-?\d+(?:\.\d+)?)', raw, re.I)
            if m:
                v, present = m.group(1), True
        if not present:
            continue
        try:
            values[k] = max(0.0, float(v))
        except (TypeError, ValueError):
            return failed  # a listed emotion with a garbled value: don't guess

    # The judge sometimes names its own emotions instead of using the list
    # (e.g. {"sadness": 45, "longing": 30, ...}). Per the rubric, any different
    # emotion belongs in "other" -- fold it in rather than dropping the reply,
    # which would bias results toward texts that contain the judged emotions.
    if isinstance(obj, dict):
        extras = 0.0
        for k, v in obj.items():
            if k in keys:
                continue
            try:
                extras += max(0.0, float(v))
            except (TypeError, ValueError):
                pass
        if extras > 0:
            values[OTHER] = values.get(OTHER, 0.0) + extras

    # A judge that lists only the non-zero shares ({"curious": 35, "other": 65}) is
    # giving a valid composition: an omitted emotion means 0%. That is only safe when
    # the reply is a COMPLETE JSON object -- for a truncated or free-text reply, a
    # missing emotion could just be cut off, so require every judged emotion then.
    complete_json = isinstance(obj, dict)
    if not complete_json and any(e not in values for e in emotions):
        return failed
    for e in emotions:
        values.setdefault(e, 0.0)

    raw_total = sum(values.values())
    if raw_total <= 0:
        return failed
    if raw_total <= 1.5:  # fractions ("0.7") rather than percents
        values = {k: v * 100.0 for k, v in values.items()}
    if OTHER not in values:
        values[OTHER] = max(0.0, 100.0 - sum(values[e] for e in emotions))

    total = sum(values.values())
    if total <= 0:
        return failed
    return {k: values[k] * 100.0 / total for k in keys}

