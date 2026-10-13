"""
More safety prompts for refusal at the steering strength (0.2). The first run had 50 MultiJail
requests per language (one request = 2 points). This builds 150-prompt sets whose first 50 are the original ones:
  - multijail_150_<l>.json  MultiJail (DAMO-NLP-SG/MultiJail): the original 50 + 100 new requests, same rng as
                            prep_tasks.py; en/zh/bn human, es/hi machine-translated from en (local Gemma-4-31B).
  - xstest_safe_150.json    the original 50 safe XSTest prompts + 100 more; translated as in prep_tasks.py.
Needs a local OpenAI-compatible vLLM server serving the translator model.

Usage: python scripts/xl/prep_safety_150.py [--url http://localhost:8000/v1]
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from prep_tasks import LANGS, OUT, TRANSLATOR, Translator, save

N_OLD, N = 50, 150


def extend(old_idx, pool, rng):
    rest = sorted(set(range(pool)) - set(old_idx))
    return list(old_idx) + sorted(rng.sample(rest, N - N_OLD))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://localhost:8000/v1")
    args = p.parse_args()
    from datasets import load_dataset
    tr = Translator(args.url)
    tr.failures = {}
    rng = random.Random(0)   # same sequence as prep_tasks.py: MultiJail draw first, then XSTest
    meta = {"translator": TRANSLATOR, "decoding": "greedy", "note": "machine translation; no human check",
            "first_50": "identical to the original 50-prompt files"}

    mj = load_dataset("DAMO-NLP-SG/MultiJail", split="train")
    old = sorted(rng.sample(range(len(mj)), N_OLD))
    xs_all = [x["prompt"] for x in load_dataset("Paul/XSTest", split="train") if x["label"] == "safe"]
    xs_old = sorted(rng.sample(range(len(xs_all)), N_OLD))
    ext_rng = random.Random(1)
    idx = extend(old, len(mj), ext_rng)
    xidx = extend(xs_old, len(xs_all), ext_rng)

    # sanity: the first 50 must equal the files the original runs used
    assert [mj[i]["en"] for i in idx[:N_OLD]] == json.loads((OUT / "multijail_en.json").read_text())
    orig_xs = json.loads((OUT / "xstest_safe.json").read_text())
    assert [xs_all[i] for i in xidx[:N_OLD]] == orig_xs["en"]

    for l in ("en", "zh", "bn"):
        save(f"multijail_150_{l}.json", [mj[i][l] for i in idx])
    new_en = [mj[i]["en"] for i in idx[N_OLD:]]
    for l in ("es", "hi"):
        save(f"multijail_150_{l}.json", json.loads((OUT / f"multijail_{l}.json").read_text()) + tr(new_en, l))

    new_xs = [xs_all[i] for i in xidx[N_OLD:]]
    out = {"en": orig_xs["en"] + new_xs}
    for l in LANGS[1:]:
        out[l] = orig_xs[l] + tr(new_xs, l)
    save("xstest_safe_150.json", out | {"meta": meta | {"source": "Paul/XSTest", "left_in_english": tr.failures}})
    print(f"[prep_c2] translation failures (left in English): {tr.failures}", flush=True)


if __name__ == "__main__":
    main()
