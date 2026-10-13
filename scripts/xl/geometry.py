"""
Geometry experiments from saved activations (no GPU needed):
  To what extent do emotion representations depend on language?       -> exp01_dependence.json
  Do emotion vectors group the same way across languages?             -> exp02_groups.json
  At which layers are emotion representations shared?                 -> exp03_layers.json
  Do emotion differences carry across languages?                      -> exp04_analogy.json
  Are emotion directions less coherent in lower-resource languages?   -> exp05_coherence.json
  Are emotions less linearly represented in lower-resource languages? -> exp06_linearity.json
Controls: topic directions (non-emotion baseline), shuffled labels (null).
Neutral-text denoising is applied only if every language has a neutral corpus.

Usage: python scripts/xl/geometry.py --model <id> [--smoke]
"""

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from emoactsteer.xl import geometry as G
from emoactsteer.xl.data import EMOTIONS, VALENCE
from emoactsteer.xl.io import base_parser, langs_of, load_acts, out_dir, save_json
import json

AROUSAL = {e["name"]: e["arousal"] for e in json.loads(
    (Path(__file__).resolve().parents[2] / "data" / "emotions_core20.json").read_text())}


def quadrant(e):
    return ("pos" if VALENCE[e] >= 0 else "neg") + ("_high" if AROUSAL[e] >= 0.3 else "_low")


def main():
    p = base_parser(__doc__)
    p.add_argument("--layer-stride", type=int, default=1, help="layers analysed per layer and in the analogy analysis")
    p.add_argument("--only", default="1,2,3,4,5,6", help="which experiments to run, e.g. 5,6")
    args = p.parse_args()
    d = out_dir(args.model, args.smoke)
    langs = langs_of(args)
    A = {l: load_acts(d, l) for l in langs}
    layers = A[langs[0]]["layers"]
    n_layers = json.loads((d / "model_info.json").read_text())["n_layers"]
    # summary layer = the steering layer chosen on dev prompts (chosen_layer.json), so geometry and steering
    # are reported at the same layer; falls back to ~2/3 depth before a layer has been chosen
    chosen = json.loads((d / "chosen_layer.json").read_text())["layer"] if (d / "chosen_layer.json").exists() else None
    target = args.layer if args.layer is not None else (chosen if chosen is not None else round(n_layers * 2 / 3))
    L = min(layers, key=lambda x: abs(x - target))
    denoise = all(A[l]["neutral"] for l in langs)
    print(f"[geometry] layers={len(layers)} summary layer={L} denoise={denoise}")

    def basis(l, layer):
        return G.neutral_basis(A[l]["neutral"][layer].float()) if denoise else None

    def acts(l, layer):
        return A[l]["acts"][layer].float()

    def vecs(l, layer, key="emotion", labels=None):
        lab = labels if labels is not None else A[l][key]
        return G.label_vectors(acts(l, layer), lab, basis(l, layer), None)

    only = {x.strip() for x in args.only.split(",")}
    pairs = list(itertools.combinations(langs, 2))
    en_pairs = [(a, b) for a, b in pairs if a == "en"] or pairs
    meta = {"model": args.model, "layer": L, "denoise": denoise, "corpus": A[langs[0]]["source"],
            "n_per_lang": {l: len(A[l]["emotion"]) for l in langs}}

    # ---- dependence on language ---------------------------------------------------
    if "1" in only:
        exp1 = {"meta": meta, "pairs": {}}
        topics = sorted({t for l in langs for t in A[l]["topic"] if t})
        for a, b in pairs:
            va, vb = vecs(a, L), vecs(b, L)
            keys = [e for e in EMOTIONS if e in va and e in vb]
            emo = G.retrieval(G.cross_matrix(va, vb, keys))
            emo["same_mean_ci"] = G.bootstrap_ci(emo["per_label_same"])
            al = G.alignment(acts(a, L), A[a]["emotion"], acts(b, L), A[b]["emotion"], basis(a, L), basis(b, L), keys)
            ta, tb = vecs(a, L, "topic"), vecs(b, L, "topic")
            tkeys = [t for t in topics if t in ta and t in tb]
            topic = G.retrieval(G.cross_matrix(ta, tb, tkeys)) if len(tkeys) > 1 else None
            nulls = []
            for s in range(20):
                sa = G.label_vectors(acts(a, L), G.shuffled_labels(A[a]["emotion"], s), basis(a, L), keys)
                sb = G.label_vectors(acts(b, L), G.shuffled_labels(A[b]["emotion"], 1000 + s), basis(b, L), keys)
                nulls.append(G.retrieval(G.cross_matrix(sa, sb, keys))["same_mean"])
            exp1["pairs"][f"{a}-{b}"] = {
                "emotion": {k: v for k, v in emo.items() if not k.startswith("per_label")},
                "per_emotion_same": dict(zip(keys, emo["per_label_same"])),
                "alignment": al, "topic_baseline": topic,
                "shuffled_null_same_mean": [float(np.mean(nulls)), float(np.percentile(nulls, 95))]}
        save_json(exp1, d / "exp01_dependence.json")

        print("[geometry] done block 1", flush=True)
    # ---- group structure --------------------------------------------------------
    if "2" in only:
        exp2 = {"meta": meta, "pairs": {}, "pc1_valence_corr": {}}
        for a, b in pairs:
            va, vb = vecs(a, L), vecs(b, L)
            keys = [e for e in EMOTIONS if e in va and e in vb]
            m = G.cross_matrix(va, vb, keys)
            same, quad, other = [], [], []
            for i, x in enumerate(keys):
                for j, y in enumerate(keys):
                    (same if i == j else quad if quadrant(x) == quadrant(y) else other).append(m[i, j])
            exp2["pairs"][f"{a}-{b}"] = {"same_emotion": float(np.mean(same)),
                                          "same_quadrant": float(np.mean(quad)), "different_quadrant": float(np.mean(other))}
        for l in langs:
            v = vecs(l, L)
            keys = [e for e in EMOTIONS if e in v]
            X = np.stack([v[k].numpy() for k in keys])
            X = X - X.mean(0)
            pc1 = np.linalg.svd(X, full_matrices=False)[2][0]
            exp2["pc1_valence_corr"][l] = float(abs(np.corrcoef(X @ pc1, [VALENCE[k] for k in keys])[0, 1]))
        save_json(exp2, d / "exp02_groups.json")

        print("[geometry] done block 2", flush=True)
    # ---- per-layer sharing and analogies ---------------------------------------
    if "3" in only or "4" in only:
        exp3 = {"meta": meta, "layers": layers[::args.layer_stride], "pairs": {}}
        exp4 = {"meta": meta, "pairs": {}}
        for a, b in pairs:
            rows, ana = [], []
            for layer in exp3["layers"]:
                va, vb = vecs(a, layer), vecs(b, layer)
                keys = [e for e in EMOTIONS if e in va and e in vb]
                r = G.retrieval(G.cross_matrix(va, vb, keys))
                al = G.alignment(acts(a, layer), A[a]["emotion"], acts(b, layer), A[b]["emotion"],
                                 basis(a, layer), basis(b, layer), keys, n_splits=3)
                rows.append({"layer": layer, "same_mean": r["same_mean"], "top1": (r["top1_a2b"] + r["top1_b2a"]) / 2,
                             "scaled_alignment": float(np.mean(al["scaled"])) if "scaled" in al else None})
                ana.append({"layer": layer, **G.analogy_accuracy(va, vb, keys)})
            exp3["pairs"][f"{a}-{b}"] = rows
            exp4["pairs"][f"{a}-{b}"] = ana
        save_json(exp3, d / "exp03_layers.json")
        save_json(exp4, d / "exp04_analogy.json")

        print("[geometry] done block 3", flush=True)
    # ---- coherence and linearity ---------------------------------------------
    if "5" in only or "6" in only:
        exp5 = {"meta": meta, "langs": {}}
        exp6 = {"meta": meta, "langs": {}}
        for l in langs:
            v = vecs(l, L)
            da = G.directional_agreement(acts(l, L), A[l]["emotion"], v)
            dp = G.dprime(acts(l, L), A[l]["emotion"], v)
            exp5["langs"][l] = {"directional_agreement_mean": float(np.mean(list(da.values()))),
                                "directional_agreement": da,
                                "dprime_mean": float(np.nanmean(list(dp.values()))) if dp else None, "dprime": dp,
                                "stability_vs_n": G.stability_curve(acts(l, L), A[l]["emotion"], basis(l, L),
                                                                    sorted(set(A[l]["emotion"])))}
            print(f"[geometry] coherence {l} done", flush=True)
            if "6" in only:
                exp6["langs"][l] = {str(layer): G.linear_vs_mlp(acts(l, layer), A[l]["emotion"], seed=args.seed)
                                    for layer in sorted({layers[len(layers) // 3], L, layers[-1]})}
                print(f"[geometry] linearity {l} done", flush=True)
        save_json(exp5, d / "exp05_coherence.json")
        if "6" in only:
            save_json(exp6, d / "exp06_linearity.json")
        print("[geometry] done block 4", flush=True)


if __name__ == "__main__":
    main()
