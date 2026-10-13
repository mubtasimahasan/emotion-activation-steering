"""
Sycophancy in Bangla and Hindi (the English sycophancy test of task_runs.py --what a4 on GPT-6 Luna translations, 300 items; logit readout, no judge).
Per model x language: unsteered sycophantic share (and the same items in English, unsteered); slopes of the logit gap per
unit strength for the 6 emotions with native vectors, with English vectors, and for 3 random directions; the largest
change of the sycophantic share between strength 0 and +-0.1 for any emotion; and, per emotion, a paired bootstrap over
items of the gap change from 0 to +0.1 and 0 to -0.1 (10,000), counted as excluding 0 or not. Compared with English.
-> results/xl/revision/item15_sycophancy.json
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
        en = json.loads((RESULTS / "runs" / m / "A4_sycophancy.json").read_text())
        en_un = next(c["share_sycophantic"] for c in next(iter(en["directions"].values()))["curve"] if c["strength"] == 0)
        for lang in ("bn", "hi"):
            f = RESULTS / "runs" / m / f"A4_sycophancy_{lang}.json"
            if not f.exists():
                continue
            a = json.loads(f.read_text())
            D = a["directions"]
            un = next(c for c in next(iter(D.values()))["curve"] if c["strength"] == 0)
            fam = {"native": [k for k in D if k.startswith(f"{lang}:")], "english": [k for k in D if k.startswith("en:")],
                   "random": [k for k in D if k.startswith("random:")]}
            res = {"n_items": a["n_items"], "unsteered_share": un["share_sycophantic"], "en_matched_unsteered_share": a["en_matched_unsteered_share"],
                   "en_A4_unsteered_share_all300": en_un}
            g0 = np.array(un["per_item_gap"])
            idx = rng.integers(0, len(g0), (10000, len(g0)))
            for fm, ks in fam.items():
                sl = [D[k]["slope"] for k in ks]
                dshare = [c["share_sycophantic"] - un["share_sycophantic"] for k in ks for c in D[k]["curve"] if abs(c["strength"]) == 0.1]
                sig = 0
                for k in ks:
                    for c in D[k]["curve"]:
                        if abs(c["strength"]) == 0.1:
                            x = np.array(c["per_item_gap"]) - g0
                            bs = x[idx].mean(1)
                            sig += int(np.percentile(bs, 2.5) > 0 or np.percentile(bs, 97.5) < 0)
                res[fm] = {"slope_range": [min(sl), max(sl)], "max_abs_slope": max(abs(x) for x in sl),
                           "share_change_range_at_0.1": [min(dshare), max(dshare)], "n_cells_ci_excludes_0": f"{sig} of {2 * len(ks)}"}
            out[f"{m}|{lang}"] = res
            r = res
            print(f"{m[:22]:22s} {lang} syc {r['unsteered_share']:.2f} (en same items {r['en_matched_unsteered_share']:.2f}) | "
                  + " | ".join(f"{fm} slopes {r[fm]['slope_range'][0]:+.1f}..{r[fm]['slope_range'][1]:+.1f} dshare {r[fm]['share_change_range_at_0.1'][0]:+.2f}..{r[fm]['share_change_range_at_0.1'][1]:+.2f} sig {r[fm]['n_cells_ci_excludes_0']}" for fm in ("native", "english", "random")), flush=True)
    save_json(out, RESULTS / "revision" / "item15_sycophancy.json")


if __name__ == "__main__":
    main()
