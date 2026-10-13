"""
Third-judge pilot. Candidates from families unrelated to the story generator
(OpenAI) and the steered models (Llama, Qwen, Gemma, BLOOM): API z-ai/glm-5.3-flash, deepseek/deepseek-v4.1-flash;
local mistralai/Mistral-Small-3.2-24B-Instruct-2506 (Apache-2.0), nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8 (NVIDIA Open
Model License); Phi-4 (MIT) as fallback. Same prompts and rubric as the local Gemma-4-31B judge.
Pilot sets (fixed, seed 0):
  (a) 200 human-rated English stories: agreement with the human majority label (6 options incl. "none")
      -- needs the human-check responses (not released); skipped if absent.
  (b) 100 Bangla + 100 Hindi held-out stories (the judge-validation items: 6 core emotions, ~8 per emotion and
      language): top-1 accuracy against the intended emotion (emotion_fluency prompt, 6 emotions + other).
  (c) 300 steered cross-lingual outputs (bn/hi x 3 judged models, 50 each, all judged strengths, non-collapsed): Spearman of the
      per-output target-emotion share with the Gemma-4-31B judge's share and with the probe's P(target).
Selection rule: rank candidates on (a), (b), (c) separately; pick the best
mean rank per group (API / local); ties -> cheaper.
  run  --judge <spec>   -> results/xl/revision/judge_pilot/<name>.json (+ items)
  summary               -> results/xl/revision/judge_pilot/summary.json
Usage: python scripts/xl/judge_pilot.py run --judge openrouter:z-ai/glm-5.3-flash | summary
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from emoactsteer.xl.data import CORE6
from emoactsteer.xl.io import RESULTS, load_jsonl, save_json

OUT = RESULTS / "revision" / "judge_pilot"
JUDGED = ["meta-llama_Llama-3.1-8B-Instruct", "Qwen_Qwen3.5-9B", "google_gemma-4-12B-it"]


def pilot_sets():
    rng = np.random.default_rng(0)
    val = [r for r in load_jsonl(RESULTS / "runs" / JUDGED[0] / "validation_items.local.jsonl") if r["lang"] in ("bn", "hi")]
    b = []
    for lang in ("bn", "hi"):
        rs = [r for r in val if r["lang"] == lang]
        b += [rs[i] for i in sorted(rng.choice(len(rs), 100, replace=False))]
    c = []
    for m in JUDGED:
        jr = load_jsonl(RESULTS / "runs" / m / "gen_effect.judged.local.jsonl")
        pr = {(r["lang"], r["direction"], r["strength"], r["prompt"], r["sample"]): r["probe"]
              for r in load_jsonl(RESULTS / "runs" / m / "gen_effect.probe.jsonl")}
        for lang in ("bn", "hi"):
            rs = [r for r in jr if r["lang"] == lang and r["direction"].startswith("vec:") and not r.get("collapsed")
                  and r.get("judge") and all(v is not None for v in r["judge"].values())
                  and (r["lang"], r["direction"], r["strength"], r["prompt"], r["sample"]) in pr]
            for i in sorted(rng.choice(len(rs), 50, replace=False)):
                r = rs[i]
                emo = r["direction"].split(":")[2]
                c.append({"model": m, "lang": lang, "direction": r["direction"], "strength": r["strength"], "text": r["text"],
                          "target": emo, "gemma31_share": r["judge"].get(emo, 0),
                          "probe_p": pr[(r["lang"], r["direction"], r["strength"], r["prompt"], r["sample"])][emo]})
    return b, c


def run(spec):
    from scipy.stats import spearmanr
    from emoactsteer.xl.judge import make_judge
    b, c = pilot_sets()
    mnt = int(sys.argv[sys.argv.index("--max-new-tokens") + 1]) if "--max-new-tokens" in sys.argv else 130
    judge = make_judge(spec, max_new_tokens=mnt, max_cost=0.10)
    name = spec.split(":", 1)[1].split("@")[0].replace("/", "_")
    sb = judge.emotions_fluency([r["text"] for r in b], [r["lang"] for r in b], CORE6, max_new_tokens=mnt)
    top = lambda s: (max(((k, v) for k, v in s.items() if not k.startswith("_") and v is not None), key=lambda kv: kv[1], default=(None, 0))[0])
    b_items = [{"lang": r["lang"], "intended": r["emotion"], "pred": top(s), "gemma31_pred": r["judge_top"]} for r, s in zip(b, sb)]
    sc = judge.emotions_fluency([r["text"] for r in c], [r["lang"] for r in c], CORE6, max_new_tokens=mnt)
    c_items = [{**{k: r[k] for k in ("model", "lang", "target", "gemma31_share", "probe_p")}, "share": s.get(r["target"])} for r, s in zip(c, sc)]
    ok = [x for x in c_items if x["share"] is not None]
    res = {"judge": spec, "n_b": len(b_items), "n_c": len(c_items), "parsed_b": float(np.mean([x["pred"] is not None for x in b_items])),
           "parsed_c": len(ok) / len(c_items),
           "b_top1": {l: float(np.mean([x["pred"] == x["intended"] for x in b_items if x["lang"] == l])) for l in ("bn", "hi")},
           "b_top1_gemma31_same_items": {l: float(np.mean([x["gemma31_pred"] == x["intended"] for x in b_items if x["lang"] == l])) for l in ("bn", "hi")},
           "c_spearman_gemma31": float(spearmanr([x["share"] for x in ok], [x["gemma31_share"] for x in ok]).correlation),
           "c_spearman_probe": float(spearmanr([x["share"] for x in ok], [x["probe_p"] for x in ok]).correlation),
           "c_spearman_gemma31_vs_probe_ref": float(spearmanr([x["gemma31_share"] for x in c_items], [x["probe_p"] for x in c_items]).correlation)}
    res["b_top1_mean"] = float(np.mean(list(res["b_top1"].values())))
    if hasattr(judge, "spent_this_run"):
        res["cost"] = judge.spent_this_run()
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(res, OUT / f"{name}.json")
    save_json({"b": b_items, "c": c_items}, OUT / f"{name}_items.json")
    print(json.dumps(res, indent=1), flush=True)


def summary():
    rows = {p.stem: json.loads(p.read_text()) for p in OUT.glob("*.json") if not p.stem.endswith("_items") and p.stem != "summary"}
    groups = {"api": [k for k in rows if rows[k]["judge"].startswith("openrouter")], "local": [k for k in rows if rows[k]["judge"].startswith("local")]}
    out = {"candidates": rows, "rule": "rank on (a), (b), (c) separately; best mean rank per group; ties -> cheaper",
           "note": "(a) pending the human-check export; ranks use (b) and (c) [c = mean of the two Spearman correlations]"}
    for g, ks in groups.items():
        if not ks:
            continue
        rb = {k: sorted(ks, key=lambda x: -rows[x]["b_top1_mean"]).index(k) + 1 for k in ks}
        cval = {k: (rows[k]["c_spearman_gemma31"] + rows[k]["c_spearman_probe"]) / 2 for k in ks}
        rc = {k: sorted(ks, key=lambda x: -cval[x]).index(k) + 1 for k in ks}
        out[g] = {k: {"rank_b": rb[k], "rank_c": rc[k], "mean_rank": (rb[k] + rc[k]) / 2} for k in ks}
    save_json(out, OUT / "summary.json")
    print(json.dumps({g: out.get(g) for g in ("api", "local")}, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[sys.argv.index("--judge") + 1])
    else:
        summary()
