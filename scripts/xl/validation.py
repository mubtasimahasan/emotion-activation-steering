"""
Validation tests (as in the Anthropic emotion-concepts paper), per language with a validation set. Vectors: the language's own 20 emotion vectors at the steering layer.
  - Intensity: parallel prompts where a number raises the stakes ("I took {X} mg of Tylenol"). Each prompt is
    the user turn of the chat template; the pre-answer activation (last token) is projected onto each emotion
    vector. Spearman rho of the projection with the stakes rank (the order of `values`; the deadline
    scale runs 72 h -> 1 h): expected > 0 for `expected_increasing`, < 0 for
    `expected_decreasing`.
  - Implicit scenarios: situations that never name the emotion. Pre-answer activation minus the mean over all
    scenarios, projected onto the 20 vectors; hit if one of the expected emotions is in the top 3
    (chance = 1 - C(17,3)/C(20,3) = 0.40 with 3 expected emotions).
  Both are also scored with the scenario read as raw text, mean-pooled like the stories ("mean"), because the
  pre-answer direction differs from the story-mean direction.
-> exp01_validation.json

Usage: python scripts/xl/validation.py --model <id> [--smoke]
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from emoactsteer.xl.core import chat_prompt, load_lm, read_acts
from emoactsteer.xl.data import EMOTIONS
from emoactsteer.xl.io import base_parser, denoise_all, emotion_vectors_at, langs_of, out_dir, save_json, steer_layer

ROOT = Path(__file__).resolve().parents[2]


def val_dir(lang, sub="validation"):
    return ROOT / "data" / ("validation" if lang == "en" else f"{lang}/{sub}")


def user_text(template, value):
    t = template.format(value=value)
    t = t.split("User:", 1)[-1]
    return t.rsplit("Assistant:", 1)[0].strip()


def main():
    p = base_parser(__doc__)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--val-subdir", default="validation",
                   help="e.g. validation_mt: the machine-translated Bangla set, to check translation against the human one")
    args = p.parse_args()
    d = out_dir(args.model, args.smoke)
    langs = [l for l in langs_of(args) if (val_dir(l, args.val_subdir) / "intensity_scales.json").exists()]
    lm = load_lm(args.model, args.device, args.use_4bit, use_8bit=args.use_8bit)
    L = steer_layer(d, lm.n_layers, args.layer)
    denoise = denoise_all(d, langs_of(args))
    out = {"meta": {"model": args.model, "layer": L, "langs": langs, "chance_top3": 1 - math.comb(17, 3) / math.comb(20, 3)},
           "langs": {}}

    def acts(texts, mode):
        if mode == "pre":
            return read_acts(lm, [chat_prompt(lm, t) for t in texts], [L], mode="last", batch_size=args.batch_size,
                             add_special_tokens=False)[L]
        return read_acts(lm, texts, [L], mode="mean", skip_tokens=0, batch_size=args.batch_size)[L]

    for lang in langs:
        vecs = emotion_vectors_at(d, lang, L, denoise)
        names = [e for e in EMOTIONS if e in vecs]
        W = torch.stack([F.normalize(vecs[e].float(), dim=0) for e in names])
        scales = json.loads((val_dir(lang, args.val_subdir) / "intensity_scales.json").read_text(encoding="utf-8"))
        scen = json.loads((val_dir(lang, args.val_subdir) / "implicit_scenarios.json").read_text(encoding="utf-8"))
        res = {}
        for mode in ("pre", "mean"):
            inten = {}
            for name, sc in scales.items():
                X = acts([user_text(sc["template"], v) for v in sc["values"]], mode)
                proj = (X @ W.T).numpy()
                lx = np.arange(len(sc["values"]))  # values are listed in order of rising stakes (deadline: 72 h -> 1 h)
                rho = lambda e: float(spearmanr(lx, proj[:, names.index(e)]).correlation) if e in names else None
                inten[name] = {"increasing": {e: rho(e) for e in sc.get("expected_increasing", [])},
                               "decreasing": {e: rho(e) for e in sc.get("expected_decreasing", [])}}
            signed = [r for s in inten.values() for r in s["increasing"].values() if r is not None] + \
                     [-r for s in inten.values() for r in s["decreasing"].values() if r is not None]
            X = acts([s["scenario"] for s in scen], mode)
            proj = ((X - X.mean(0)) @ W.T).numpy()
            hits = []
            for s, pr in zip(scen, proj):
                top3 = [names[i] for i in np.argsort(-pr)[:3]]
                hits.append(any(e in top3 for e in s["expected_emotions"]))
            res[mode] = {"intensity": inten,
                         "intensity_summary": {"mean_signed_rho": float(np.mean(signed)),
                                               "share_right_sign": float(np.mean([r > 0 for r in signed]))},
                         "implicit_top3": float(np.mean(hits)), "n_scenarios": len(scen)}
            print(f"[validation] {lang} {mode}: intensity mean signed rho {np.mean(signed):.2f} "
                  f"(right sign {np.mean([r > 0 for r in signed]):.0%}); implicit top-3 {np.mean(hits):.2f}", flush=True)
        out["langs"][lang] = res
    save_json(out, d / ("exp01_validation.json" if args.val_subdir == "validation" else f"exp01_{args.val_subdir}.json"))


if __name__ == "__main__":
    main()
