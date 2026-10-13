"""
Does a steering push survive to later layers, and in which language's terms?
The unsteered continuations of the transfer runs (steer_gen.py --mode effect) are fed back through the model twice,
steered and unsteered, so both see the same tokens. At every saved layer from the steering layer L on,
Delta_l = h_steered - h_orig on the continuation tokens:
  - cos(Delta_l, v): does the push keep the injected direction?  (= 1 at layer L by construction: sanity check)
  - cos(Delta_l, v_native^l), cos(Delta_l, v_en^l): is it read in the prompt language's or English terms?
    (v^l = the emotion vector built at layer l from that language's stories)
  - gain = |Delta_l| / (strength x yardstick): does the push grow or fade?
  - nonlinearity = |Delta_l(2a) - 2 Delta_l(a)| / |2 Delta_l(a)|: where does the response stop being linear?
Directions: the 6 core emotions' native vectors, the English vectors (non-English prompts), one random direction.
-> A6_downstream.json
--probe (non-cosine version): at every later layer a 20-class probe (scaled, PCA 256, logistic) is trained on
the prompt language's train stories at that layer; each continuation's token mean is read with and without the push,
and the score is the rise in P(target emotion) ("probe_dp"; random pushes: mean over the 6 core emotions).
-> A6_downstream_probe.json

Usage: python scripts/xl/downstream.py --model <id> [--smoke]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn.functional as F

from emoactsteer.xl import geometry as G
from emoactsteer.xl.core import _capture, _forward_last, load_lm, scaled, steering
from emoactsteer.xl.data import EMOTIONS
from emoactsteer.xl.io import base_parser, langs_of, load_acts, load_jsonl, norms, out_dir, random_unit, save_json, \
    steer_layer, strengths
from scripts.xl.steer_gen import prompts_for

CORE6 = "desperate,afraid,hostile,calm,loving,confident"


def main():
    p = base_parser(__doc__)
    p.add_argument("--emotions", default=CORE6)
    p.add_argument("--strengths", default="0.05,0.1,0.2,0.4,0.8", help="each should be double the previous one")
    p.add_argument("--n-prompts", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=10)
    p.add_argument("--probe", action="store_true", help="add the probe readout (non-cosine) per later layer")
    args = p.parse_args()
    smoke = args.smoke
    d = out_dir(args.model, smoke)
    langs = langs_of(args)
    emotions = [e for e in args.emotions.split(",") if e in EMOTIONS]
    grid = strengths(args.strengths)
    lm = load_lm(args.model, args.device, args.use_4bit, use_8bit=args.use_8bit)
    L = steer_layer(d, lm.n_layers, args.layer)
    nm = norms(d)[L]
    gen = [r for r in load_jsonl(d / "gen_effect.jsonl") if r["direction"] == "none" and r["sample"] == 0]

    # vectors at every saved layer >= L, per language (train topics, neutral-denoised as everywhere else)
    V, layers = {}, None
    for l in sorted(set(langs) | {"en"}):
        a = load_acts(d, l)
        layers = [x for x in a["layers"] if x >= L]
        denoise = bool(a["neutral"])
        V[l] = {x: G.label_vectors(a["acts"][x].float(), a["emotion"], G.neutral_basis(a["neutral"][x].float())
                                   if denoise else None, emotions) for x in layers}
        del a
    print(f"[downstream] layer={L} later layers={layers} norm={nm:.1f}", flush=True)

    res = {"meta": {"model": args.model, "layer": L, "layers": layers, "grid": grid, "emotions": emotions,
                    "n_prompts": args.n_prompts, "yardstick": nm}, "langs": {}}
    probes = {}
    if args.probe:
        from sklearn.decomposition import PCA
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        for l in langs:
            a = load_acts(d, l)
            for x in layers:
                probes[(l, x)] = make_pipeline(StandardScaler(), PCA(256, random_state=0),
                                               LogisticRegression(C=0.05, max_iter=3000)).fit(
                    a["acts"][x].float().numpy(), a["emotion"])
            del a
            print(f"[downstream] probes for {l} at {len(layers)} layers", flush=True)

    def p_target(lang, x, H, emos):
        clf = probes[(lang, x)]
        P = clf.predict_proba(H.cpu().numpy())
        cls = list(clf.classes_)
        return np.mean([P[:, cls.index(e)] for e in emos], axis=0)

    for lang in langs:
        prompts = prompts_for(lm, lang, None)
        rows = sorted([r for r in gen if r["lang"] == lang], key=lambda r: r["prompt"])[:args.n_prompts or (2 if smoke else 10)]
        if not rows:
            print(f"[downstream] {lang}: no unsteered transfer continuations, skipped", flush=True)
            continue
        dirs = {f"native:{e}": (V[lang][L][e], e) for e in emotions}
        if lang != "en":
            dirs.update({f"en:{e}": (V["en"][L][e], e) for e in emotions})
        dirs["random:0"] = (random_unit(lm.d_model, 0), None)
        # acc[dir][layer][strength][metric] -> list over tokens/texts
        acc = {k: {x: {s: {"cos_v": [], "cos_native": [], "cos_en": [], "gain": [], "nonlin": [], "probe_dp": []} for s in grid}
                   for x in layers} for k in dirs}
        lm.tok.padding_side = "right"
        for i in range(0, len(rows), args.batch_size):
            batch = rows[i:i + args.batch_size]
            texts = [prompts[r["prompt"]] + r["text"] for r in batch]
            enc = lm.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(lm.device)
            n_prompt = [len(lm.tok(prompts[r["prompt"]], add_special_tokens=False).input_ids) for r in batch]
            mask = enc["attention_mask"].bool().clone()
            for b, n in enumerate(n_prompt):
                mask[b, :n] = False  # continuation tokens only
            with torch.no_grad(), _capture(lm, layers) as store:
                _forward_last(lm, enc)
                base = {x: store[x].float()[mask] for x in layers}
            row_of = mask.nonzero()[:, 0]   # which text each continuation token belongs to

            def text_means(H):
                return torch.stack([H[row_of == b].mean(0) for b in range(len(batch))])
            for name, (v, e) in dirs.items():
                prev = {}
                for s in grid:
                    with torch.no_grad(), steering(lm, {L: scaled(v, s, nm)}), _capture(lm, layers) as store:
                        _forward_last(lm, enc)
                        delta = {x: store[x].float()[mask] - base[x] for x in layers}
                    for x in layers:
                        D = delta[x]
                        a = acc[name][x][s]
                        a["cos_v"] += F.cosine_similarity(D, v.to(D).unsqueeze(0), dim=1).tolist()
                        if e is not None:
                            a["cos_native"] += F.cosine_similarity(D, V[lang][x][e].to(D).unsqueeze(0), dim=1).tolist()
                            a["cos_en"] += F.cosine_similarity(D, V["en"][x][e].to(D).unsqueeze(0), dim=1).tolist()
                        a["gain"] += (D.norm(dim=1) / (s * nm)).tolist()
                        if probes:
                            emos = [e] if e is not None else [k for k in CORE6.split(",")]
                            hb = text_means(base[x])
                            a["probe_dp"] += (p_target(lang, x, hb + text_means(D), emos) - p_target(lang, x, hb, emos)).tolist()
                        if s / 2 in prev:
                            P = 2 * prev[s / 2][x]
                            a["nonlin"] += ((D - P).norm(dim=1) / P.norm(dim=1).clamp(min=1e-6)).tolist()
                    prev = {s: delta}
        # aggregate: per direction kind (native / en / random), mean over emotions and tokens
        out = {}
        for kind in ("native", "en", "random"):
            names = [k for k in dirs if k.split(":")[0] == kind]
            if not names:
                continue
            out[kind] = {str(x): {str(s): {m: (float(np.mean(sum((acc[k][x][s][m] for k in names), [])))
                                               if any(acc[k][x][s][m] for k in names) else None)
                                           for m in ("cos_v", "cos_native", "cos_en", "gain", "nonlin", "probe_dp")}
                                  for s in grid} for x in layers}
        res["langs"][lang] = out
        last = str(layers[-1])
        print(f"[downstream] {lang}: last layer cos_v@0.2 native={out['native'][last]['0.2']['cos_v']:.3f}", flush=True)
        save_json(res, d / ("A6_downstream_probe.json" if args.probe else "A6_downstream.json"))


if __name__ == "__main__":
    main()
