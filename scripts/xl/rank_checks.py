"""
Non-cosine counterparts of the geometry experiments (CPU, saved activations).
Everything is a classifier readout or a rank statistic, never a cosine:
  - error structure: when a probe misreads a story's emotion, does it pick an emotion from the same
    valence x arousal quadrant? Share of errors in the same quadrant vs the share expected if errors were random.
    Own-language probe and the English probe applied to language X.
  - per layer: RSA (Spearman of the two 20x20 similarity maps) and cross-lingual probe transfer en -> X.
  - behavioural algebra on stories: shift language X's test stories of emotion B by language Y's class-mean
    difference (A - B), read the shifted stories with X's own probe, and count how often A is read
    (chance 1/20). Also norm-matched: Y's direction rescaled to the size of X's own A - B, which separates
    "points the right way" from "is big enough". Y = X is within-language algebra, Y != X tests whether the
    difference carries across languages.
  - full 5x5 probe-transfer matrix (probe trained on language S, tested on language T, / T's own probe).
  - does probe transfer (S -> T) predict relative steerability (S's vector steering T)? Spearman over the
    20 ordered pairs, per model and pooled.
Each language is centred on its own train mean before any probe, as the emotion vectors are.
-> noncos.json in each model folder

Usage: python scripts/xl/rank_checks.py --model <id> [--layer-stride 2] [--skip-layers]
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from emoactsteer.xl.data import EMOTIONS
from emoactsteer.xl.io import RESULTS, denoise_all, emotion_vectors_at, load_acts, save_json

LANGS = ["en", "es", "hi", "bn", "zh"]
CORE = json.loads((Path(__file__).resolve().parents[2] / "data" / "emotions_core20.json").read_text())
QUAD = {e["name"]: ("pos" if e["valence"] >= 0 else "neg") + ("_high" if e["arousal"] >= 0.3 else "_low") for e in CORE}


def probe(n_pca):
    return make_pipeline(StandardScaler(), PCA(n_pca, random_state=0), LogisticRegression(C=0.05, max_iter=3000))


class Data:
    """Centred train/test activations per language at one layer (raw files loaded once, see load_all)."""

    def __init__(self, raw, L):
        self.X, self.y = {}, {}
        for lang in LANGS:
            tr, te = raw[lang]["train"], raw[lang]["test"]
            Xtr, Xte = tr["acts"][L].float().numpy(), te["acts"][L].float().numpy()
            mu = Xtr.mean(0)
            self.X[lang] = {"train": Xtr - mu, "test": Xte - mu}
            self.y[lang] = {"train": np.array(tr["emotion"]), "test": np.array(te["emotion"])}


def load_all(d):
    return {lang: {"train": load_acts(d, lang, "train"), "test": load_acts(d, lang, "test")} for lang in LANGS}


def transfer_matrix(D, n_pca):
    clfs = {s: probe(n_pca).fit(D.X[s]["train"], D.y[s]["train"]) for s in LANGS}
    acc = {s: {t: float(np.mean(clfs[s].predict(D.X[t]["test"]) == D.y[t]["test"])) for t in LANGS} for s in LANGS}
    return clfs, acc


def quadrant_errors(clf, X, y):
    pred = clf.predict(X)
    wrong = pred != y
    same = np.mean([QUAD[p] == QUAD[t] for p, t in zip(pred[wrong], y[wrong])]) if wrong.any() else float("nan")
    # expected share if a wrong answer were a uniformly random other emotion
    exp = np.mean([(sum(QUAD[e] == QUAD[t] for e in EMOTIONS) - 1) / (len(EMOTIONS) - 1) for t in y[wrong]])
    return {"error_rate": float(wrong.mean()), "same_quadrant_share": float(same), "expected_random": float(exp)}


def algebra(D, clfs, src_langs=LANGS, tgt_langs=LANGS):
    """Shift target-language test stories of B by the source language's (mean A - mean B); read with the
    target's own probe. Returns P(read as A) over all ordered emotion pairs."""
    means = {s: {e: D.X[s]["train"][D.y[s]["train"] == e].mean(0) for e in EMOTIONS} for s in src_langs}
    out = {}
    for s, t in itertools.product(src_langs, tgt_langs):
        hits, hits_nm, base, n = 0, 0, 0, 0
        for a, b in itertools.permutations(EMOTIONS, 2):
            Xb = D.X[t]["test"][D.y[t]["test"] == b]
            if not len(Xb):
                continue
            diff = means[s][a] - means[s][b]
            # norm-matched: the source language's direction, at the size of the target language's own A - B
            nm = diff * (np.linalg.norm(means[t][a] - means[t][b]) / np.linalg.norm(diff))
            hits += int(np.sum(clfs[t].predict(Xb + diff) == a))
            hits_nm += int(np.sum(clfs[t].predict(Xb + nm) == a))
            base += int(np.sum(clfs[t].predict(Xb) == a))
            n += len(Xb)
        out[f"{s}->{t}"] = {"read_as_A": hits / n, "read_as_A_normmatched": hits_nm / n,
                            "read_as_A_unshifted": base / n, "chance": 1 / len(EMOTIONS)}
    return out


def rsa_at(d, L, den):
    sims = {}
    for lang in LANGS:
        v = emotion_vectors_at(d, lang, L, den)
        W = torch.nn.functional.normalize(torch.stack([v[e].float() for e in EMOTIONS]), dim=1)
        sims[lang] = (W @ W.T).numpy()
    iu = np.triu_indices(len(EMOTIONS), 1)
    return {l: float(spearmanr(sims["en"][iu], sims[l][iu]).correlation) for l in LANGS if l != "en"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--layer-stride", type=int, default=2, help="per-layer part: every k-th saved layer")
    p.add_argument("--skip-layers", action="store_true", help="skip the per-layer part")
    p.add_argument("--pca", type=int, default=256)
    args = p.parse_args()
    d = RESULTS / "runs" / args.model.replace("/", "_")
    L = json.loads((d / "chosen_layer.json").read_text())["layer"]
    print(f"[noncos] {args.model} L{L}", flush=True)
    raw = load_all(d)
    D = Data(raw, L)
    clfs, acc = transfer_matrix(D, args.pca)
    out = {"layer": L, "transfer_acc": acc,
           "transfer_ratio": {s: {t: acc[s][t] / acc[t][t] for t in LANGS} for s in LANGS},
           "quadrant_errors": {t: {"own": quadrant_errors(clfs[t], D.X[t]["test"], D.y[t]["test"]),
                                   "en_probe": quadrant_errors(clfs["en"], D.X[t]["test"], D.y[t]["test"])}
                               for t in LANGS}}
    print("  transfer:", {s: {t: round(v, 2) for t, v in r.items()} for s, r in out["transfer_ratio"].items()}, flush=True)
    out["algebra"] = algebra(D, clfs)
    print("  algebra:", {k: round(v["read_as_A"], 2) for k, v in out["algebra"].items()}, flush=True)

    mc = d / "mc_summary.json"
    if mc.exists():
        rel = json.loads(mc.read_text())["relative_steerability"]
        pts = [(out["transfer_ratio"][s][t], rel[f"{s}->{t}"]) for s, t in itertools.permutations(LANGS, 2)
               if f"{s}->{t}" in rel]
        r = spearmanr([a for a, _ in pts], [b for _, b in pts])
        out["transfer_vs_steerability"] = {"spearman": float(r.correlation), "p": float(r.pvalue), "n": len(pts),
                                           "points": pts}
        print(f"  probe transfer vs relative steerability: rho {r.correlation:.2f} (p {r.pvalue:.2f}, n {len(pts)})", flush=True)

    if not args.skip_layers:
        layers = sorted(raw["en"]["train"]["acts"].keys())[::args.layer_stride]
        den = denoise_all(d, LANGS)
        per = []
        for layer in layers:
            Dl = Data(raw, layer)
            en = probe(128).fit(Dl.X["en"]["train"], Dl.y["en"]["train"])
            row = {"layer": int(layer), "rsa_en": rsa_at(d, layer, den),
                   "en_probe_acc": {t: float(np.mean(en.predict(Dl.X[t]["test"]) == Dl.y[t]["test"])) for t in LANGS}}
            per.append(row)
            print(f"  L{layer}: rsa {row['rsa_en']}  en-probe {row['en_probe_acc']}", flush=True)
        out["per_layer"] = per
    save_json(out, d / "noncos.json")


if __name__ == "__main__":
    main()
