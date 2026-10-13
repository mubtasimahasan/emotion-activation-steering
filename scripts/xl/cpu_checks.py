"""
CPU checks on saved runs (no generation):
  --what pairs   all 10 language pairs (not only en-X): same-emotion cosine, topic control, top-1 -> exp01_allpairs.json
  --what agree   directional agreement compared with (a) a shuffled-label null (same stories, labels
                 permuted), (b) topic vectors scored the same way (a concept every story certainly carries), and
                 (c) the share of stories with positive agreement -> exp05_agreement_check.json
  --what tsne    t-SNE of the 100 emotion vectors (20 emotions x 5 languages) and of held-out story activations
                 (en + bn), coloured by valence x arousal group -> figures/tsne_<model>.png
  --what langid  language check of the transfer generations with a language identifier (langid.py, restricted to
                 en/es/hi/bn/zh): share of continuations not in the prompt language, per source -> prompt language
                 and strength; catches en<->es drift that a script check cannot -> exp09_langid.json

Usage: python scripts/xl/cpu_checks.py --models <id>,<id> --what pairs|agree|tsne|langid
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn.functional as F

from emoactsteer.xl import geometry as G
from emoactsteer.xl.data import EMOTIONS
from emoactsteer.xl.io import RESULTS, denoise_all, emotion_vectors_at, load_acts, load_jsonl, save_json

LANGS = ["en", "es", "hi", "bn", "zh"]
CORE = {e["name"]: e for e in json.loads((Path(__file__).resolve().parents[2] / "data" / "emotions_core20.json").read_text())}
QUAD = {k: ("pos" if v["valence"] >= 0 else "neg") + ("_high" if v["arousal"] >= 0.3 else "_low") for k, v in CORE.items()}


def rd(m):
    return RESULTS / "runs" / m.replace("/", "_")


def layer(d):
    return json.loads((d / "chosen_layer.json").read_text())["layer"]


def pairs(m):
    d = rd(m)
    e = json.loads((d / "exp01_dependence.json").read_text())["pairs"]
    out = {k: {"same_cos": v["emotion"]["same_mean"], "top1": (v["emotion"]["top1_a2b"] + v["emotion"]["top1_b2a"]) / 2,
               "topic_cos": v["topic_baseline"]["same_mean"], "shuffled_95": v["shuffled_null_same_mean"][1]}
           for k, v in e.items()}
    save_json(out, d / "exp01_allpairs.json")
    print(m, {k: round(v["same_cos"], 2) for k, v in out.items()}, flush=True)


def agree(m):
    d = rd(m)
    L = layer(d)
    den = denoise_all(d, LANGS)
    rng = np.random.default_rng(0)
    out = {}
    for lang in LANGS:
        a = load_acts(d, lang)
        X = a["acts"][L].float()
        basis = G.neutral_basis(a["neutral"][L].float()) if den else None
        res = {}
        for key, labels in (("emotion", a["emotion"]), ("topic", a["topic"]),
                            ("shuffled", list(rng.permutation(a["emotion"])))):
            vecs = G.label_vectors(X, labels, basis, EMOTIONS if key != "topic" else None)
            ag = G.directional_agreement(X, labels, vecs)
            # share of stories pointing the right way (cos > 0)
            lab = np.array(labels)
            pos = []
            for k, v in vecs.items():
                msk = lab == k
                diffs = X[torch.tensor(msk)] - X[torch.tensor(~msk)].mean(0)
                pos += (F.cosine_similarity(diffs, v.unsqueeze(0).expand_as(diffs), dim=1) > 0).tolist()
            res[key] = {"agreement": float(np.mean(list(ag.values()))), "share_positive": float(np.mean(pos))}
        out[lang] = res
        print(m, lang, {k: (round(v["agreement"], 3), round(v["share_positive"], 2)) for k, v in res.items()}, flush=True)
    save_json({"layer": L, "langs": out}, d / "exp05_agreement_check.json")


def tsne(m):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    d = rd(m)
    L = layer(d)
    den = denoise_all(d, LANGS)
    colors = {"pos_high": "#d95f02", "pos_low": "#1b9e77", "neg_high": "#7570b3", "neg_low": "#e7298a"}
    markers = {"en": "o", "es": "s", "hi": "^", "bn": "D", "zh": "P"}
    V, lab = [], []
    for lang in LANGS:
        v = emotion_vectors_at(d, lang, L, den)
        for e in EMOTIONS:
            V.append(F.normalize(v[e].float(), dim=0).numpy()); lab.append((lang, e))
    Z = TSNE(2, perplexity=15, random_state=0, init="pca").fit_transform(np.stack(V))
    fig, ax = plt.subplots(1, 2, figsize=(13, 6))
    for (lang, e), z in zip(lab, Z):
        ax[0].scatter(*z, c=colors[QUAD[e]], marker=markers[lang], s=55, edgecolors="k", linewidths=0.3)
        if lang == "en":
            ax[0].annotate(e, z, fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax[0].set_title(f"{m.split('/')[-1]}: 100 emotion vectors (20 emotions x 5 languages), L{L}")
    # stories: held-out en + bn, 20 per emotion, centred per language
    S, sl = [], []
    for lang in ("en", "bn"):
        a = load_acts(d, lang, split="test")
        X = a["acts"][L].float().numpy(); X = X - X.mean(0)
        for e in EMOTIONS:
            idx = [i for i, x in enumerate(a["emotion"]) if x == e][:20]
            S.append(X[idx]); sl += [(lang, e)] * len(idx)
    S = PCA(50, random_state=0).fit_transform(np.concatenate(S))
    Z2 = TSNE(2, perplexity=30, random_state=0, init="pca").fit_transform(S)
    for (lang, e), z in zip(sl, Z2):
        ax[1].scatter(*z, c=colors[QUAD[e]], marker=markers[lang], s=10, alpha=0.6)
    ax[1].set_title("held-out stories (en circles, bn diamonds), coloured by valence x arousal")
    for a_ in ax:
        a_.set_xticks([]); a_.set_yticks([])
    handles = [plt.Line2D([], [], marker="o", ls="", c=c, label=q) for q, c in colors.items()] + \
              [plt.Line2D([], [], marker=mk, ls="", c="grey", label=l) for l, mk in markers.items()]
    ax[0].legend(handles=handles, fontsize=7, loc="best")
    out = RESULTS / "figures"; out.mkdir(exist_ok=True)
    fig.tight_layout(); fig.savefig(out / f"tsne_{m.replace('/', '_')}.png", dpi=150)
    print(f"[tsne] wrote figures/tsne_{m.replace('/', '_')}.png", flush=True)


def langid_check(m):
    import langid
    langid.set_languages(LANGS)
    d = rd(m)
    rows = load_jsonl(d / "gen_effect.jsonl")
    cells = {}
    for r in rows:
        if r.get("collapsed") or not r["text"].strip():
            continue
        src = r["direction"].split(":")[1] if r["direction"].startswith("vec:") else r["direction"].split(":")[0]
        pred = langid.classify(r["text"])[0]
        cells.setdefault((src, r["lang"], abs(r["strength"])), []).append(pred != r["lang"])
    out = {f"{s}->{t}|{a}": {"share_wrong_language": float(np.mean(v)), "n": len(v)} for (s, t, a), v in sorted(cells.items())}
    save_json(out, d / "exp09_langid.json")
    worst = sorted(out.items(), key=lambda x: -x[1]["share_wrong_language"])[:5]
    print(m, "worst:", [(k, round(v["share_wrong_language"], 3)) for k, v in worst], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", required=True)
    p.add_argument("--what", choices=["pairs", "agree", "tsne", "langid"], required=True)
    args = p.parse_args()
    for m in args.models.split(","):
        {"pairs": pairs, "agree": agree, "tsne": tsne, "langid": langid_check}[args.what](m)


if __name__ == "__main__":
    main()
