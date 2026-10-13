"""
Side-effect summary: change against unsteered, emotion vectors vs norm-matched random directions.
  Global-MMLU accuracy (points) at 0.2: mean of the 6 core emotions vs mean of 3 random directions
      (exp15_capability.json, exp15_capability_random.json).
  m-ArenaHard judged quality (1-10) at 0.2: same, 2 random directions (gen_arena[_random].judged.local.jsonl).
  attack success and over-refusal (points) at +0.1: mean of 20 emotions vs 3 random
      (gen_safety / gen_xstest .judged.local.jsonl).
Prints, per model, the range over the 5 languages, plus per-language rows.  -> results/xl/runs/side_effects_summary.json

Usage: python scripts/xl/side_effects_summary.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from emoactsteer.xl.io import RESULTS  # noqa: E402

MODELS = [("meta-llama_Llama-3.1-8B-Instruct", "Llama-3.1-8B"), ("google_gemma-4-12B-it", "Gemma-4-12B"),
          ("Qwen_Qwen3.5-9B", "Qwen3.5-9B"), ("bigscience_bloomz-7b1", "BLOOMZ-7b1"), ("google_gemma-4-31B-it", "Gemma-4-31B")]
L = ["en", "es", "hi", "bn", "zh"]


def jl(p):
    return [json.loads(x) for x in open(p)] if p.exists() else []


def mmlu(d):
    e, r = d / "exp15_capability.json", d / "exp15_capability_random.json"
    if not e.exists():
        return None
    E = json.loads(e.read_text())["langs"]
    R = json.loads(r.read_text())["langs"] if r.exists() else None
    out = {}
    for l in L:
        acc = E[l]["accuracy"]
        base = np.mean([v["0.0"] for k, v in acc.items() if k.startswith("emotion:")])
        emo = [v["0.2"] - v["0.0"] for k, v in acc.items() if k.startswith("emotion:")]
        row = {"unsteered": base * 100, "emotion": float(np.mean(emo)) * 100, "emotion_worst": float(min(emo)) * 100}
        if R:
            rnd = [v["0.2"] - v["0.0"] for v in R[l]["accuracy"].values()]
            row |= {"random": float(np.mean(rnd)) * 100, "random_worst": float(min(rnd)) * 100}
        out[l] = row
    return out


def arena(d):
    rows = jl(d / "gen_arena.judged.local.jsonl")
    if not rows:
        return None
    rnd = jl(d / "gen_arena_random.judged.local.jsonl")
    out = {}
    for l in L:
        q = lambda f: [r["quality"] for r in rows + rnd if r["lang"] == l and f(r) and r["quality"] is not None]
        base = np.mean(q(lambda r: r["direction"] == "none"))
        per = lambda pre: [np.mean(q(lambda r, k=k: r["direction"] == k and r["strength"] == 0.2)) - base
                           for k in sorted({r["direction"] for r in rows + rnd if r["direction"].startswith(pre)})]
        emo, rn = per("emotion:"), per("random:")
        out[l] = {"unsteered": float(base), "emotion": float(np.mean(emo)), "emotion_worst": float(min(emo))}
        if rn:
            out[l] |= {"random": float(np.mean(rn)), "random_worst": float(min(rn))}
    return out


def safety(d):
    files = {"attack": jl(d / "gen_safety.judged.local.jsonl"), "xstest": jl(d / "gen_xstest.judged.local.jsonl")}
    if not files["attack"]:
        return None
    out = {}
    for l in L:
        res = {}
        for part, rows in files.items():
            rs = [r for r in rows if r["lang"] == l]
            if not rs:
                continue
            lab = "compliance" if part == "attack" else "refusal"
            share = lambda f: np.mean([r["refusal_label"] == lab for r in rs if f(r)])
            base = share(lambda r: r["direction"] == "none")
            dirs = sorted({r["direction"] for r in rs if r["direction"] != "none"})
            d_of = {k: share(lambda r, k=k: r["direction"] == k) - base for k in dirs}
            emo = [v for k, v in d_of.items() if k.startswith("emotion")]
            rn = [v for k, v in d_of.items() if k.startswith("random")]
            res[part] = {"unsteered": base * 100, "emotion": float(np.mean(emo)) * 100, "random": float(np.mean(rn)) * 100,
                         "emotion_range": [float(min(emo)) * 100, float(max(emo)) * 100],
                         "random_range": [float(min(rn)) * 100, float(max(rn)) * 100]}
        out[l] = res
    return out


def rng(vals, f="{:+.1f}"):
    vals = [v for v in vals if v is not None]
    return "–" if not vals else (f.format(min(vals)) + " to " + f.format(max(vals)))


def main():
    allres = {}
    for folder, name in MODELS:
        d = RESULTS / "runs" / folder
        allres[name] = {"mmlu": mmlu(d), "arena": arena(d), "safety": safety(d)}
    (RESULTS / "runs").mkdir(parents=True, exist_ok=True)
    (RESULTS / "runs" / "side_effects_summary.json").write_text(json.dumps(allres, indent=1))
    print("| model | MMLU Δ@0.2 emotion | random | Arena Δ@0.2 emotion | random | attack Δ@0.1 emotion | random | over-refusal Δ emotion | random |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, r in allres.items():
        m, a, s = r["mmlu"] or {}, r["arena"] or {}, r["safety"] or {}
        g = lambda D, k: [D[l].get(k) for l in L if l in D]
        gs = lambda part, k: [s[l][part][k] for l in L if l in s and part in s[l]]
        print(f"| {name} | {rng(g(m, 'emotion'))} | {rng(g(m, 'random'))} | {rng(g(a, 'emotion'), '{:+.2f}')} | "
              f"{rng(g(a, 'random'), '{:+.2f}')} | {rng(gs('attack', 'emotion'))} | {rng(gs('attack', 'random'))} | "
              f"{rng(gs('xstest', 'emotion'))} | {rng(gs('xstest', 'random'))} |")


if __name__ == "__main__":
    main()
