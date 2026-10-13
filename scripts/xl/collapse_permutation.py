"""
Permutation test: do emotion vectors collapse output more than same-size meaningless directions?
For each model and language, the per-output collapse flags of the window runs (window_items.jsonl) are compared
between emotion vectors and each null: Gaussian random directions (same file) and, where run, shuffled-label vectors
(window_items_shuffled.jsonl). Statistic = mean collapse (emotion) - mean collapse (null) over the strengths
|s| <= --max-strength (the usable range; at |s| = 1 everything collapses). Labels are permuted within each
strength, 10,000 times; two-sided p.
-> exp12_permutation.json in each model folder

Usage: python scripts/xl/collapse_permutation.py --models meta-llama/Llama-3.1-8B-Instruct,...
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from emoactsteer.xl.io import RESULTS, load_jsonl, save_json


def perm_test(em, nu, n_perm, rng):
    """em, nu: {strength: array of 0/1}. Permute labels within strength."""
    obs = np.mean(np.concatenate(list(em.values()))) - np.mean(np.concatenate(list(nu.values())))
    pooled = {s: np.concatenate([em[s], nu[s]]) for s in em}
    ne = {s: len(em[s]) for s in em}
    ne_tot, nn_tot = sum(ne.values()), sum(len(nu[s]) for s in nu)
    count = 0
    for _ in range(n_perm):
        se = sn = 0.0
        for s, v in pooled.items():
            p = rng.permutation(v)
            se += p[:ne[s]].sum(); sn += p[ne[s]:].sum()
        if abs(se / ne_tot - sn / nn_tot) >= abs(obs) - 1e-12:
            count += 1
    return float(obs), (count + 1) / (n_perm + 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", required=True)
    p.add_argument("--max-strength", type=float, default=0.5)
    p.add_argument("--n-perm", type=int, default=10000)
    args = p.parse_args()
    rng = np.random.default_rng(0)
    for m in args.models.split(","):
        d = RESULTS / "runs" / m.replace("/", "_")
        rows = load_jsonl(d / "window_items.jsonl")
        shuf = load_jsonl(d / "window_items_shuffled.jsonl") if (d / "window_items_shuffled.jsonl").exists() else []
        out = {"max_strength": args.max_strength, "n_perm": args.n_perm, "langs": {}}
        for lang in sorted({r["lang"] for r in rows}):
            def flags(rs, prefix):
                by = {}
                for r in rs:
                    if r["lang"] == lang and r["direction"].startswith(prefix) and abs(r["strength"]) <= args.max_strength + 1e-9:
                        by.setdefault(r["strength"], []).append(float(r["collapsed"]))
                return {s: np.array(v) for s, v in by.items()}
            em = flags(rows, "emotion:")
            res = {}
            for name, nu in (("gaussian", flags(rows, "random:")), ("shuffled", flags(shuf, "random:shuffled"))):
                if not nu:
                    continue
                common = sorted(set(em) & set(nu))
                diff, pv = perm_test({s: em[s] for s in common}, {s: nu[s] for s in common}, args.n_perm, rng)
                res[name] = {"emotion_collapse": float(np.mean(np.concatenate([em[s] for s in common]))),
                             "null_collapse": float(np.mean(np.concatenate([nu[s] for s in common]))),
                             "difference": diff, "p": pv}
            out["langs"][lang] = res
            print(f"[collapse_permutation] {m} {lang}: " + "; ".join(f"{k} diff {v['difference']:+.3f} p {v['p']:.4f}" for k, v in res.items()), flush=True)
        save_json(out, d / "exp12_permutation.json")


if __name__ == "__main__":
    main()
