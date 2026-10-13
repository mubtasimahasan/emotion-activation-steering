"""
Bangla steering slopes of the LoRA arms over three seeds. Continuation task on Bangla (20
held-out openings x 2 samples), 6 core emotions, strengths -0.2..0.2, layer 16. Slope = OLS of (judged target share
minus the same opening unsteered) on strength, collapsed outputs excluded, mean over the 6 emotions (more_stats
helpers). An arm = the mean slope over its seeds (seed 0 = the first LoRA models; seeds 1-2 = retrains *-s{1,2}r, d'
checked against seed 0). Paired bootstrap over the 20 openings (10,000, same resample for every model). Own and base-model
vectors; judges: Gemma-4-31B (.local) and Mistral-Small-3.2 (.mistral).
-> results/xl/revision/r5_lora_steering_seeds.json
Usage: python scripts/xl/lora_steering.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from more_stats import boot_W, effect_stats, mean_slope, rd
from emoactsteer.xl.io import RESULTS, load_jsonl, save_json

ARMS = {"emotion": ["ft/llama31-bn-emotion", "ft/llama31-bn-emotion-s1r", "ft/llama31-bn-emotion-s2r"],
        "wikipedia": ["ft/llama31-bn-neutral", "ft/llama31-bn-neutral-s1r", "ft/llama31-bn-neutral-s2r"],
        "neutral_story": ["ft/llama31-bn-neutral_story-s0", "ft/llama31-bn-neutral_story-s1r", "ft/llama31-bn-neutral_story-s2r"]}
BASE = "meta-llama/Llama-3.1-8B-Instruct"


def main():
    rng = np.random.default_rng(0)
    W = boot_W(rng, 20, 10000)
    one = np.ones((1, 20))
    ci = lambda x: [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]
    out = {"n_boot": 10000, "unit": "20 Bangla openings", "judges": {}}
    for sfx in (".local", ".mistral"):
        f = rd(BASE) / f"gen_effect_r5bn.judged{sfx}.jsonl"
        if not f.exists():
            continue
        st, _ = effect_stats(load_jsonl(f), n_open=20)
        base_b, base_1 = mean_slope(st, "bn", "bn", W), float(mean_slope(st, "bn", "bn", one)[0])
        res = {"base": {"slope": base_1, "ci95": ci(base_b)}}
        arms = {}
        for vec in ("own", "base"):
            for arm, ms in ARMS.items():
                bs, s1, seeds = [], [], []
                for m in ms:
                    g = rd(m) / f"gen_effect_r5bn{vec}.judged{sfx}.jsonl"
                    if not g.exists():
                        continue
                    stm, _ = effect_stats(load_jsonl(g), n_open=20)
                    bs.append(mean_slope(stm, "bn", "bn", W)); s1.append(float(mean_slope(stm, "bn", "bn", one)[0])); seeds.append(m.split("-")[-1])
                if not bs:
                    continue
                arms[(arm, vec)] = np.mean(bs, 0)
                res[f"{arm}|{vec}"] = {"slope": float(np.mean(s1)), "ci95": ci(arms[(arm, vec)]), "per_seed": dict(zip(seeds, s1)), "n_seeds": len(s1)}
            comps = {}
            if ("emotion", vec) in arms:
                comps["emotion-base"] = arms[("emotion", vec)] - base_b
                for c in ("wikipedia", "neutral_story"):
                    if (c, vec) in arms:
                        comps[f"emotion-{c}"] = arms[("emotion", vec)] - arms[(c, vec)]
                        comps[f"{c}-base"] = arms[(c, vec)] - base_b
            for k, v in comps.items():
                res[f"{k}|{vec}"] = {"mean": float(np.nanmean(v)), "ci95": ci(v)}
        out["judges"][sfx] = res
        print(sfx, {k: (round(v.get("slope", v.get("mean")), 1), [round(x, 1) for x in v["ci95"]]) for k, v in res.items()}, flush=True)
    save_json(out, RESULTS / "revision" / "r5_lora_steering_seeds.json")


if __name__ == "__main__":
    main()
