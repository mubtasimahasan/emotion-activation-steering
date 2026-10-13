"""
No native human valence/arousal (V/A) ratings exist for our 20 emotion words in es/hi/bn/zh.
Following Wu et al. (2025), who compare LLM ratings of affect words with human norms across languages, the judge
(Gemma-4-31B, a model we never steer) rates the V/A of each emotion word *in its own language* (1-9, three prompt
wordings, averaged). Steps:
  1. Validate in English against human NRC-VAD ratings (Pearson over the 20 words).
  2. Per language: RSA between each model's emotion RDM and that language's judge V/A RDM (Euclidean on z-scored V/A),
     permutation p over emotion identities; leave-one-emotion-out ridge decoding of judge V/A from the first k PCs.
  3. Data-driven grouping: ARI between each language's k = 4 RDM clusters and quadrants from that language's judge V/A.
Needs the local judge server (vLLM, http://localhost:8000/v1).  -> results/xl/runs/va_judge.json

Usage: python scripts/xl/va_judge.py [--n-perm 5000]
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from emoactsteer.xl.data import task  # noqa: E402
from emoactsteer.xl.io import RESULTS, denoise_all, emotion_vectors_at  # noqa: E402
from emoactsteer.xl.judge import LocalServerJudge  # noqa: E402
from scripts.xl.cka_grouping import MODELS, L, EMOTIONS, clusters, rdm  # noqa: E402
from scripts.xl.robustness_checks import nrc_va  # noqa: E402

LANG_NAME = {"en": "English", "es": "Spanish", "hi": "Hindi", "bn": "Bengali", "zh": "Chinese"}
PROMPTS = [
    "Consider the {lang} word \"{word}\" as a native speaker of {lang} understands it. Rate the feeling it names on two "
    "scales from 1 to 9. Valence: 1 = very unpleasant, 9 = very pleasant. Arousal: 1 = very calm or sleepy, 9 = very "
    "excited or activated. Answer with only JSON: {{\"valence\": <number>, \"arousal\": <number>}}",
    "A native {lang} speaker reads the emotion word \"{word}\". How pleasant is this feeling (valence, 1 = extremely "
    "negative, 9 = extremely positive), and how much energy or activation does it carry (arousal, 1 = extremely low, "
    "9 = extremely high)? Reply only with JSON: {{\"valence\": <number>, \"arousal\": <number>}}",
    "Emotion word in {lang}: \"{word}\". Give its valence (unpleasant 1 to pleasant 9) and arousal (calm 1 to excited 9) "
    "as rated by native {lang} speakers in a word-norm study. Output only JSON: {{\"valence\": <number>, \"arousal\": <number>}}",
]


def parse(t):
    m = re.search(r"\{.*?\}", t or "", re.S)
    try:
        d = json.loads(m.group(0))
        return float(d["valence"]), float(d["arousal"])
    except Exception:
        return None


def loo_decode(V, y, k):
    pred = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        pca = PCA(n_components=min(k, tr.sum() - 1)).fit(V[tr])
        sc = StandardScaler().fit(pca.transform(V[tr]))
        m = Ridge(alpha=1.0).fit(sc.transform(pca.transform(V[tr])), y[tr])
        pred[i] = m.predict(sc.transform(pca.transform(V[i:i + 1])))[0]
    return float(pearsonr(pred, y)[0])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-perm", type=int, default=5000)
    args = p.parse_args()
    rng = np.random.default_rng(0)
    names = task("emotion_names")
    judge = LocalServerJudge("google/gemma-4-31B-it", max_new_tokens=60)
    ratings, raw = {}, {}
    for l in L:
        word = dict(names[l])
        prompts = [t.format(lang=LANG_NAME[l], word=word[e]) for e in EMOTIONS for t in PROMPTS]
        ans = [parse(a) for a in judge._ask(prompts, 60)]
        raw[l] = ans
        R = np.array([[np.nanmean([a[j] if a else np.nan for a in ans[i * 3:(i + 1) * 3]]) for j in (0, 1)]
                      for i in range(len(EMOTIONS))])
        ratings[l] = R
        print(f"[va_judge] {l}: parsed {sum(a is not None for a in ans)}/{len(ans)}", flush=True)
    human = nrc_va()
    out = {"judge": "local:google/gemma-4-31B-it", "ratings": {l: {e: list(map(float, ratings[l][i])) for i, e in enumerate(EMOTIONS)} for l in L},
           "validation_en_vs_nrc": {"r_valence": float(pearsonr(ratings["en"][:, 0], human[:, 0])[0]),
                                    "r_arousal": float(pearsonr(ratings["en"][:, 1], human[:, 1])[0])},
           "agreement_with_english_judge": {l: {"r_valence": float(pearsonr(ratings[l][:, 0], ratings["en"][:, 0])[0]),
                                                "r_arousal": float(pearsonr(ratings[l][:, 1], ratings["en"][:, 1])[0])} for l in L},
           "models": {}}
    print("[va_judge] English judge vs NRC-VAD:", out["validation_en_vs_nrc"])
    for folder, name, layer in MODELS:
        d = RESULTS / "runs" / folder
        den = denoise_all(d, L)
        res = {}
        for l in L:
            V = np.stack([emotion_vectors_at(d, l, layer, den)[e].float().numpy() for e in EMOTIONS])
            z = (ratings[l] - ratings[l].mean(0)) / ratings[l].std(0)
            hr = rdm_euclid(z)
            mr = rdm(V)
            rho = float(spearmanr(mr, hr)[0])
            null = []
            for _ in range(args.n_perm):
                pi = rng.permutation(len(z))
                null.append(spearmanr(mr, rdm_euclid(z[pi]))[0])
            quad = [("p" if v >= 5 else "n") + ("h" if a >= np.median(ratings[l][:, 1]) else "l") for v, a in ratings[l]]
            res[l] = {"rsa_judge_va": rho, "p_perm": float((1 + sum(n >= rho for n in null)) / (1 + args.n_perm)),
                      "decode_k2": {"r_valence": loo_decode(V, ratings[l][:, 0], 2), "r_arousal": loo_decode(V, ratings[l][:, 1], 2)},
                      "decode_k10": {"r_valence": loo_decode(V, ratings[l][:, 0], 10), "r_arousal": loo_decode(V, ratings[l][:, 1], 10)},
                      "ari_clusters_vs_judge_quadrants": float(adjusted_rand_score(quad, clusters(V)))}
        out["models"][name] = res
        print(name, " ".join(f"{l}: RSA {res[l]['rsa_judge_va']:.2f} (p {res[l]['p_perm']:.3f}) V {res[l]['decode_k2']['r_valence']:.2f} "
                             f"A10 {res[l]['decode_k10']['r_arousal']:.2f}" for l in L), flush=True)
    (RESULTS / "runs" / "va_judge.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


def rdm_euclid(Z):
    D = np.linalg.norm(Z[:, None] - Z[None], axis=-1)
    return D[np.triu_indices(len(Z), 1)]


if __name__ == "__main__":
    main()
