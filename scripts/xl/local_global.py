"""
Is the locally effective direction the same as the global one, in every language?

Geometry: for each story (the "start") and each other target emotion, the local
direction is the step from the story's activation to the centroid of its k nearest
target-emotion stories (KNN steering, Li et al. 2026). Compare it with the global
emotion vector (cosine), by language, layer and start emotion; also with an English
neighbour bank for non-English starts.
Steering: on the two-option readout, steer each item with its own local direction
vs the global vector at the same strength (same push size).
-> exp18_local_global.json

Usage: python scripts/xl/local_global.py --model <id> [--smoke] [--steer-langs en,bn]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from emoactsteer.xl import geometry as G
from emoactsteer.xl.core import chat_prompt, load_lm, read_acts, scaled, steering
from emoactsteer.xl.data import CORE6, openings, task
from emoactsteer.xl.io import (base_parser, denoise_all, emotion_vectors_at, langs_of, load_acts, norms,
                                 out_dir, save_json, steer_layer, strengths)
from scripts.xl.steer_mc import build_items, propensity


def main():
    p = base_parser(__doc__)
    p.add_argument("--k", type=int, default=None, help="neighbours (default 32; smoke 1)")
    p.add_argument("--emotions", default=",".join(CORE6))
    p.add_argument("--steer-langs", default="en,bn")
    p.add_argument("--n-start", type=int, default=30, help="starting stories sampled per emotion")
    p.add_argument("--strengths", default=None)
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()
    smoke = args.smoke
    d = out_dir(args.model, smoke)
    langs = langs_of(args)
    k = args.k or (1 if smoke else 32)
    emotions = [e for e in args.emotions.split(",") if e]
    lm = load_lm(args.model, args.device, args.use_4bit, use_8bit=args.use_8bit)
    L = steer_layer(d, lm.n_layers, args.layer)
    denoise = denoise_all(d, langs)
    out = {"layer": L, "k": k, "geometry": {}, "steering": {}}

    A = {l: load_acts(d, l) for l in langs}
    dev = lm.device
    rng = np.random.default_rng(args.seed)
    for lang in langs:
        acts, lab = A[lang]["acts"][L].float(), np.array(A[lang]["emotion"])
        vecs = emotion_vectors_at(d, lang, L, denoise)
        # sample starting stories: up to n_start per emotion (batched on the GPU, all targets at once)
        starts = np.concatenate([rng.permutation(np.where(lab == e)[0])[: args.n_start] for e in sorted(set(lab))])
        S = acts[torch.tensor(starts)].to(dev)
        banks = {"same": (acts, lab)}
        if lang != "en" and "en" in A:
            banks["en"] = (A["en"]["acts"][L].float(), np.array(A["en"]["emotion"]))
        res = {}
        for bank_name, (bank, blab) in banks.items():
            sims = {}
            for e in emotions:
                if e not in vecs:
                    continue
                B = bank[torch.tensor(blab == e)].to(dev)
                keep = torch.tensor(lab[starts] != e, device=dev)  # starts from other emotions only
                dist = torch.cdist(S, B)                          # (n_start_total, n_bank_e)
                idx = dist.topk(min(k, B.shape[0]), largest=False).indices
                local = B[idx].mean(1) - S                        # step toward the k nearest e-stories
                c = torch.nn.functional.cosine_similarity(local, vecs[e].to(dev).unsqueeze(0), dim=1)
                for se, val in zip(lab[starts][keep.cpu().numpy()], c[keep].tolist()):
                    sims.setdefault(se, []).append(val)
            allv = [x for v in sims.values() for x in v]
            res[bank_name] = {"mean_cos_local_global": float(np.mean(allv)) if allv else None,
                              "ci": G.bootstrap_ci(allv), "n": len(allv),
                              "by_start_emotion": {s_: float(np.mean(v)) for s_, v in sims.items()}}
        out["geometry"][lang] = res
        print(f"[local_global] geometry {lang} done", flush=True)

    # steering: local vs global at the same push size, on the two-option readout
    nm = norms(d)[L]
    grid = strengths(args.strengths or ("0.1" if smoke else "0.05,0.1"))
    for lang in [l for l in args.steer_langs.split(",") if l in langs]:
        ops = openings(lang, "test")[: 1 if smoke else None]
        items = build_items(lang, emotions[:2] if smoke else emotions, ops, conditions=("plain",), seed=args.seed)
        acts, lab = A[lang]["acts"][L].float(), list(A[lang]["emotion"])
        vecs = emotion_vectors_at(d, lang, L, denoise)
        # the start point of an item = the opening read the same way as stories (mean over tokens)
        starts = read_acts(lm, [ops[it["opening"]] for it in items], [L], batch_size=args.batch_size)[L]
        prompts = [chat_prompt(lm, it["user"]) for it in items]
        letters = [it["target_letter"] for it in items]
        base = propensity(lm, prompts, letters, {}, args.batch_size)
        rec = {"global": [], "local": []}
        for i, it in enumerate(items):
            local = G.knn_direction(starts[i], acts, lab, it["emotion"], k)
            for name, v in (("global", vecs[it["emotion"]]), ("local", local)):
                ys = [propensity(lm, [prompts[i]], [letters[i]], {L: scaled(v, s, nm)}, 1)[0] - base[i] for s in grid]
                rec[name].append(float(np.mean(ys)))
        out["steering"][lang] = {m: {"mean_gain": float(np.mean(v)), "anti_steerable": float(np.mean(np.array(v) < 0)),
                                     "n": len(v)} for m, v in rec.items()}
    save_json(out, d / "exp18_local_global.json")


if __name__ == "__main__":
    main()
