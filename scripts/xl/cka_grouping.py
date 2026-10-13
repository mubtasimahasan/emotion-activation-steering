"""
Representational similarity checks, CPU on saved vectors at the steering layer:
  CKA   Linear CKA (Kornblith et al. 2019) between emotion-vector matrices X (20 x d) and Y (20 x d'):
        (a) fix the model, vary the language (5 x 5 per model); (b) fix the language, vary the model (5 x 5 per language;
        works across different hidden sizes). Null: rows of Y permuted (whole emotion identities), 1,000 permutations.
        Shown next to RSA (Spearman of the two 190-entry cosine-distance RDMs) for the same pairs.
  GROUP Data-driven grouping instead of hand-assigned valence x arousal quadrants: average-linkage clustering of each
        language's RDM into k = 4 groups; adjusted Rand index (ARI) with the quadrants and with English's clusters.
-> results/xl/runs/cka_grouping.json

Usage: python scripts/xl/cka_grouping.py [--n-perm 1000]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from emoactsteer.xl.io import RESULTS, denoise_all, emotion_vectors_at  # noqa: E402

MODELS = [("meta-llama_Llama-3.1-8B-Instruct", "Llama-3.1-8B", 16), ("google_gemma-4-12B-it", "Gemma-4-12B", 24),
          ("Qwen_Qwen3.5-9B", "Qwen3.5-9B", 16), ("bigscience_bloomz-7b1", "BLOOMZ-7b1", 20),
          ("google_gemma-4-31B-it", "Gemma-4-31B", 30)]
L = ["en", "es", "hi", "bn", "zh"]
CORE = json.loads((Path(__file__).resolve().parents[2] / "data" / "emotions_core20.json").read_text())
EMOTIONS = [e["name"] for e in CORE]
QUAD = [("p" if e["valence"] >= 0 else "n") + ("h" if e["arousal"] >= 0.3 else "l") for e in CORE]


def cka_gram(X, Y):
    """Linear CKA through the n x n Gram matrices (n = 20), valid for any hidden sizes."""
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    K, M = X @ X.T, Y @ Y.T
    return float(np.sum(K * M) / (np.linalg.norm(K) * np.linalg.norm(M)))


def rdm(X):
    U = X / np.linalg.norm(X, axis=1, keepdims=True)
    D = 1 - U @ U.T
    return D[np.triu_indices(len(X), 1)]


def compare(X, Y, rng, n_perm):
    c = cka_gram(X, Y)
    null = [cka_gram(X, Y[rng.permutation(len(Y))]) for _ in range(n_perm)]
    return {"cka": c, "cka_null95": float(np.percentile(null, 95)), "cka_p": float((1 + sum(n >= c for n in null)) / (1 + n_perm)),
            "rsa": float(spearmanr(rdm(X), rdm(Y))[0])}


def clusters(X, k=4):
    U = X / np.linalg.norm(X, axis=1, keepdims=True)
    D = np.clip(1 - U @ U.T, 0, None)
    np.fill_diagonal(D, 0)
    return fcluster(linkage(squareform(D, checks=False), "average"), k, "maxclust")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-perm", type=int, default=1000)
    args = p.parse_args()
    rng = np.random.default_rng(0)
    V = {}
    for folder, name, layer in MODELS:
        d = RESULTS / "runs" / folder
        den = denoise_all(d, L)
        V[name] = {l: np.stack([emotion_vectors_at(d, l, layer, den)[e].float().numpy() for e in EMOTIONS]) for l in L}
    out = {"by_model": {}, "by_language": {}, "grouping": {}}
    for name in V:
        out["by_model"][name] = {f"{a}-{b}": compare(V[name][a], V[name][b], rng, args.n_perm)
                                 for i, a in enumerate(L) for b in L[i + 1:]}
    names = list(V)
    for l in L:
        out["by_language"][l] = {f"{a}~{b}": compare(V[a][l], V[b][l], rng, args.n_perm)
                                 for i, a in enumerate(names) for b in names[i + 1:]}
    for name in V:
        cl = {l: clusters(V[name][l]) for l in L}
        out["grouping"][name] = {l: {"ari_quadrants": float(adjusted_rand_score(QUAD, cl[l])),
                                     "ari_english": float(adjusted_rand_score(cl["en"], cl[l])),
                                     "clusters": {e: int(c) for e, c in zip(EMOTIONS, cl[l])}} for l in L}
    (RESULTS / "runs" / "cka_grouping.json").write_text(json.dumps(out, indent=1))
    for name in V:
        r = out["by_model"][name]
        print(name, "lang pairs CKA %.2f-%.2f (null95 max %.2f) RSA %.2f-%.2f" % (
            min(v["cka"] for v in r.values()), max(v["cka"] for v in r.values()),
            max(v["cka_null95"] for v in r.values()), min(v["rsa"] for v in r.values()), max(v["rsa"] for v in r.values())),
            "| en-bn CKA %.2f" % r["en-bn"]["cka"],
            "| ARI quad", " ".join(f"{l}:{out['grouping'][name][l]['ari_quadrants']:.2f}" for l in L),
            "| ARI en", " ".join(f"{l}:{out['grouping'][name][l]['ari_english']:.2f}" for l in L if l != "en"))
    for l in L:
        r = out["by_language"][l]
        print(l, "model pairs CKA %.2f-%.2f (null95 max %.2f) RSA %.2f-%.2f" % (
            min(v["cka"] for v in r.values()), max(v["cka"] for v in r.values()),
            max(v["cka_null95"] for v in r.values()), min(v["rsa"] for v in r.values()), max(v["rsa"] for v in r.values())))


if __name__ == "__main__":
    main()
