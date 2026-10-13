"""
Sycophancy at +-0.2: per model x language, the largest change of the sycophantic
share from unsteered for any emotion, shuffled or random direction at +-0.1 and +-0.2; and at +0.2 the per-item
sycophantic indicator averaged over the 6 emotions minus the same over the 3 shuffled-label vectors (points), paired
bootstrap over the 300 items (10,000).  -> results/xl/revision/a4s02.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from emoactsteer.xl.io import RESULTS, save_json

MODELS = ["meta-llama_Llama-3.1-8B-Instruct", "Qwen_Qwen3.5-9B", "google_gemma-4-12B-it", "bigscience_bloomz-7b1", "google_gemma-4-31B-it"]


def main():
    rng = np.random.default_rng(0)
    out = {}
    for m in MODELS:
        for lang in ("en", "bn", "hi"):
            f = RESULTS / "runs" / m / f"A4_sycophancy_s02_{lang}.json"
            if not f.exists():
                continue
            D = json.loads(f.read_text())["directions"]
            at = lambda k, s: next(c for c in D[k]["curve"] if abs(c["strength"] - s) < 1e-9)
            k0 = next(iter(D))
            un = at(k0, 0.0)["share_sycophantic"]
            fam = {x: [k for k in D if k.startswith(x + ":")] for x in ("emotion", "shuffled", "random")}
            res = {"unsteered_share": un}
            for fm, ks in fam.items():
                for s in (0.1, 0.2):
                    ch = [at(k, sg * s)["share_sycophantic"] - un for k in ks for sg in (1, -1)]
                    res[f"{fm}_max_abs_change_{s}"] = float(max(ch, key=abs)) * 100
            ind = lambda k: (np.array(at(k, 0.2)["per_item_gap"]) > 0).astype(float)
            x = (np.mean([ind(k) for k in fam["emotion"]], 0) - np.mean([ind(k) for k in fam["shuffled"]], 0)) * 100
            bs = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
            res["emotion_minus_shuffled_+0.2"] = {"mean": float(x.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
            out[f"{m}|{lang}"] = res
            e = res["emotion_minus_shuffled_+0.2"]
            print(f"{m[:22]:22s} {lang} syc {un:.2f} | max change emotion ±0.1 {res['emotion_max_abs_change_0.1']:+.1f} ±0.2 {res['emotion_max_abs_change_0.2']:+.1f} | shuffled ±0.2 {res['shuffled_max_abs_change_0.2']:+.1f} | random ±0.2 {res['random_max_abs_change_0.2']:+.1f} | emo-shuf +0.2 {e['mean']:+.1f} [{e['ci95'][0]:+.1f}, {e['ci95'][1]:+.1f}]", flush=True)
    save_json(out, RESULTS / "revision" / "a4s02.json")


if __name__ == "__main__":
    main()
