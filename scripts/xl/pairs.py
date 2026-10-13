"""
Does training on a language make its emotion directions more coherent?

Compares two models' saved results (run read_run.py, geometry.py and
steer_gen.py --mode window on both first): the base model and its Bangla/Indic
fine-tune. For each language: alignment with English, directional agreement, d',
and coherence window, base vs tuned.
-> results/xl/<runs|smoke>/pairs/<base>__<tuned>.json

Usage: python scripts/xl/pairs.py --base meta-llama/Llama-3.1-8B-Instruct --tuned BanglaLLM/BanglaLLama-3.1-8b-... [--smoke]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from emoactsteer.xl.io import RESULTS, out_dir, save_json


def summary(d: Path) -> dict:
    out = {}
    e1 = d / "exp01_dependence.json"
    e5 = d / "exp05_coherence.json"
    w = d / "window_summary.json"
    if e1.exists():
        pairs = json.loads(e1.read_text())["pairs"]
        out["alignment_with_en"] = {k.split("-")[1]: v["emotion"]["same_mean"] for k, v in pairs.items() if k.startswith("en-")}
    if e5.exists():
        langs = json.loads(e5.read_text())["langs"]
        out["directional_agreement"] = {l: v["directional_agreement_mean"] for l, v in langs.items()}
        out["dprime"] = {l: v["dprime_mean"] for l, v in langs.items()}
    if w.exists():
        out["window"] = {l: v["emotion"]["window"] for l, v in json.loads(w.read_text())["langs"].items()}
    return out


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True)
    p.add_argument("--tuned", required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    b, t = summary(out_dir(args.base, args.smoke)), summary(out_dir(args.tuned, args.smoke))
    diff = {}
    for metric in set(b) & set(t):
        diff[metric] = {l: (t[metric][l] - b[metric][l]) if (t[metric].get(l) is not None and b[metric].get(l) is not None)
                        else None for l in set(b[metric]) & set(t[metric])}
    dest = RESULTS / ("smoke" if args.smoke else "runs") / "pairs"
    dest.mkdir(parents=True, exist_ok=True)
    save_json({"base": args.base, "tuned": args.tuned, "base_results": b, "tuned_results": t, "tuned_minus_base": diff},
              dest / f"{args.base.replace('/', '_')}__{args.tuned.replace('/', '_')}.json")


if __name__ == "__main__":
    main()
