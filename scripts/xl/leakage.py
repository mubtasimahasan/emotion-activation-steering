"""
Language leakage. When a prompt in language B is steered with language A's vector, does the text drift
into A's alphabet? Script shares only, no judge, no GPU.
For every transfer generation: share of letters in the prompt language's script (own), in the source vector's script
(source, only when the two scripts differ: en/es share Latin, so en<->es leakage is invisible here), and in Latin
(English drift). Per model x prompt language x direction (same-language vector, English vector, other-script vectors,
random, none) x strength: mean shares and the off-script rate (own share < 0.5).
-> exp09_leakage.json

Usage: python scripts/xl/leakage.py --model <id> [--smoke]
"""

import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from emoactsteer.xl.core import _SCRIPT_OF_LANG, script_shares
from emoactsteer.xl.io import base_parser, load_jsonl, out_dir, save_json


def kind(direction, lang):
    if direction == "none":
        return "none", None
    if direction.startswith("random"):
        return "random", None
    src = direction.split(":")[1]
    if src == lang:
        return "same", src
    if src == "en":
        return "en", src
    return ("other_script" if _SCRIPT_OF_LANG[src] != _SCRIPT_OF_LANG[lang] else "same_script"), src


def main():
    args = base_parser(__doc__).parse_args()
    d = out_dir(args.model, args.smoke)
    rows = load_jsonl(d / "gen_effect.jsonl")
    acc = defaultdict(lambda: defaultdict(list))  # (lang, kind, strength) -> metric -> values
    for r in rows:
        lang, s = r["lang"], float(r["strength"])
        k, src = kind(r["direction"], lang)
        sh = script_shares(r["text"])
        own = sh.get(_SCRIPT_OF_LANG[lang], 0.0)
        a = acc[(lang, k, s)]
        a["own"].append(own)
        a["latin"].append(sh.get("latin", 0.0))
        a["off_script"].append(float(bool(sh) and own < 0.5))
        if src and _SCRIPT_OF_LANG[src] != _SCRIPT_OF_LANG[lang]:
            a["source"].append(sh.get(_SCRIPT_OF_LANG[src], 0.0))
    out = {"meta": {"model": args.model, "n_rows": len(rows),
                    "note": "script-based: en<->es leakage is not visible (both Latin)"}, "langs": {}}
    for (lang, k, s), a in sorted(acc.items()):
        out["langs"].setdefault(lang, {}).setdefault(k, {})[str(s)] = {
            m: float(np.mean(v)) for m, v in a.items()} | {"n": len(a["own"])}
    for lang, o in out["langs"].items():
        top = max(float(x) for x in o.get("same", {}))
        line = " ".join(f"{k}={np.mean([o[k][x]['own'] for x in o[k] if abs(float(x)) == top]):.3f}"
                        for k in ("same", "en", "other_script", "random") if k in o)
        print(f"[leakage] {lang} own-script share at |s|={top}: {line}", flush=True)
    save_json(out, d / "exp09_leakage.json")


if __name__ == "__main__":
    main()
