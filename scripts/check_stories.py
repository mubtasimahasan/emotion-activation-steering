"""
Quality checks for generated emotion stories.

Checks every line of one or more JSONL files: format, script purity, length band,
forbidden emotion words (data/story_gen/lexicons/{lang}.json), first/third-person
narration, and near-duplicates. Prints a per-language summary and writes a
per-story report next to the input as <file>.qc.jsonl.

Usage:
    python scripts/check_stories.py data/stories_sample/*.jsonl
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEX_DIR = ROOT / "data" / "story_gen" / "lexicons"
SPEC = json.loads((ROOT / "data" / "story_gen" / "spec.json").read_text())

SCRIPT_RANGES = {
    "en": [(0x41, 0x5A), (0x61, 0x7A)],
    "es": [(0x41, 0x5A), (0x61, 0x7A), (0xC0, 0x17F)],
    "hi": [(0x900, 0x97F)],
    "bn": [(0x980, 0x9FF)],
    "zh": [(0x4E00, 0x9FFF), (0x3400, 0x4DBF)],
    "sw": [(0x41, 0x5A), (0x61, 0x7A), (0xC0, 0x17F)],   # Swahili: Latin
}
# (min, max) in words; Chinese in Han characters
LENGTH_BANDS = {"en": (100, 150), "es": (100, 150), "sw": (90, 150), "hi": (90, 140), "bn": (90, 140), "zh": (180, 280)}
TOLERANCE = 0.15  # stories within 15% of the band are "near", not failures
FIRST_PERSON = {
    "en": r"\b(I|me|my|mine|myself)\b",
    "es": r"\b(yo|me|mi|mis|mí|conmigo)\b",
    "hi": r"(मैं|मुझे|मेरा|मेरी|मेरे|मुझ)",
    "bn": r"(আমি|আমার|আমাকে|আমায়)",
    "zh": r"我",
}
REQUIRED = {"emotion", "topic", "language", "text"}
QUOTED = re.compile(r'“[^”]*”|"[^"]*"|‘[^’]*’|«[^»]*»|「[^」]*」|『[^』]*』|—[^—\n]*?(?=[.!?।]|$)')


def narration_text(text: str) -> str:
    """Text with quoted dialogue removed, so a character saying "I" doesn't count as first-person narration."""
    return QUOTED.sub(" ", text)


def is_letter(ch: str) -> bool:
    return ch.isalpha()


def script_purity(text: str, lang: str) -> float:
    letters = [c for c in text if is_letter(c)]
    if not letters:
        return 0.0
    ranges = SCRIPT_RANGES[lang]
    ok = sum(1 for c in letters if any(lo <= ord(c) <= hi for lo, hi in ranges))
    return ok / len(letters)


def length_of(text: str, lang: str) -> int:
    if lang == "zh":
        return sum(1 for c in text if 0x4E00 <= ord(c) <= 0x9FFF)
    return len(text.split())


def leaked_words(text: str, lang: str, emotion: str, lexicons: dict) -> list[str]:
    words = lexicons[lang].get(emotion, [])
    hits = []
    for w in words:
        if lang in ("en", "es"):
            if re.search(r"\b" + re.escape(w) + r"\b", text, flags=re.IGNORECASE):
                hits.append(w)
        elif lang == "sw":   # agglutinative: match the lexicon form inside longer words, case-insensitive
            if w.lower() in text.lower():
                hits.append(w)
        elif w in text:
            hits.append(w)
    return hits


def char_ngrams(text: str, n: int = 4) -> set[str]:
    t = re.sub(r"\s+", " ", text.lower())
    return {t[i : i + n] for i in range(max(0, len(t) - n + 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def check_file(path: Path, lexicons: dict) -> list[dict]:
    reports = []
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        rep = {"file": path.name, "line": i, "problems": []}
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            rep["problems"].append("invalid_json")
            reports.append(rep)
            continue
        missing = REQUIRED - row.keys()
        if missing:
            rep["problems"].append(f"missing_fields:{sorted(missing)}")
            reports.append(rep)
            continue
        lang, emo, text = row["language"], row["emotion"], row["text"]
        rep.update(language=lang, emotion=emo, topic=row["topic"])
        if lang not in SCRIPT_RANGES:
            rep["problems"].append(f"unknown_language:{lang}")
            reports.append(rep)
            continue
        purity = script_purity(text, lang)
        n = length_of(text, lang)
        lo, hi = LENGTH_BANDS[lang]
        leaks = leaked_words(text, lang, emo, lexicons)
        first = bool(re.search(FIRST_PERSON[lang], narration_text(text), flags=re.IGNORECASE if lang in ("en", "es") else 0))
        rep.update(purity=round(purity, 3), length=n, leaks=leaks, first_person=first)
        if "narration" in row:
            rep["narration_asked"] = row["narration"]
            if (row["narration"] == "first") != first:
                rep["problems"].append("narration_mismatch")
        if purity < 0.95:
            rep["problems"].append("script_impure")
        if n < lo * (1 - TOLERANCE) or n > hi * (1 + TOLERANCE):
            rep["problems"].append("length_out_of_band")
        elif not lo <= n <= hi:
            rep["notes"] = ["length_near_band"]
        if leaks:
            rep["problems"].append("emotion_word_leak")
        reports.append(rep)
        rows.append((rep, char_ngrams(text)))
    for a in range(len(rows)):
        for b in range(a + 1, len(rows)):
            if rows[a][0].get("emotion") == rows[b][0].get("emotion") and jaccard(rows[a][1], rows[b][1]) > 0.5:
                rows[b][0]["problems"].append(f"near_duplicate_of_line_{rows[a][0]['line']}")
    return reports


def main(paths: list[str]) -> None:
    lexicons = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in LEX_DIR.glob("*.json")}
    for p in map(Path, paths):
        reports = check_file(p, lexicons)
        out = p.with_suffix(".qc.jsonl")
        out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in reports) + "\n", encoding="utf-8")
        bad = [r for r in reports if r["problems"]]
        counts: dict[str, int] = {}
        for r in bad:
            for prob in r["problems"]:
                key = prob.split(":")[0].split("_of_line")[0]
                counts[key] = counts.get(key, 0) + 1
        lengths = [r["length"] for r in reports if "length" in r]
        purities = [r["purity"] for r in reports if "purity" in r]
        print(f"{p.name}: {len(reports)} stories, {len(reports) - len(bad)} pass, {len(bad)} flagged {counts}")
        if lengths:
            print(f"  length min/median/max = {min(lengths)}/{sorted(lengths)[len(lengths)//2]}/{max(lengths)}, "
                  f"min purity = {min(purities)}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
