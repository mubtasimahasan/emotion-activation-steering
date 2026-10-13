"""
Robustness checks of the emotion geometry, all CPU-only on saved activations.

  geometry  (per model, steering layer)
    frozen frozen-vector zero-shot transfer: every held-out target story is scored by cosine against the 20 frozen
           source-language vectors; argmax = prediction; accuracy and macro-F1 for all 25 source->target pairs.
           Three feature versions: raw activation, language-mean subtracted (target's train mean, no labels),
           language-ID subspace projected out (language classifier fitted on train stories). Shuffled-label source
           vectors as the negative control; language-ID accuracy left after each version.
    aniso  anisotropy: mean cosine of random story pairs (raw / centred / centred+denoised), PC1 variance share and
           effective rank of story activations, per language.
    rsa    cross-language RSA (Spearman over the 190 upper-triangle cosine distances) with a permutation p over whole
           emotion identities (5,000) and a 95% CI from resampling training topics (200 draws).
    human  English-anchored human check: NRC-VAD (Mohammad 2018) valence/arousal of the 20 emotion words.
           RSA of each language's RDM with the human V/A RDM (permutation p), and leave-one-emotion-out ridge
           decoding of V and A from the first k PCs of the emotion vectors (k = 2, 5, 10, 19) vs random subspaces.
    extract extraction sensitivity: RDM under raw class means / centred / centred+denoised (reference) / other layers;
           Spearman with the reference RDM and the en-bn RSA under each pipeline.
  external (per model; needs external_read.py)
    EmoBank: zero-shot V/A of 10k English sentences from frozen vectors of each language, mapped through the
             NRC-VAD ratings (fixed, no EmoBank labels); supervised ridge upper bound on the train split.
    crowd-enVENT: zero-shot emotion category (7 categories shared with our inventory, macro-F1) and pleasantness;
             appraisal R^2 from the 20 vector scores vs from V/A only vs from the full activation (5-fold CV).
  crossmodel: Spearman between model RDMs, per language.

-> sup_geometry.json, sup_external.json in each run folder; results/xl/runs/sup_crossmodel.json

Usage: python scripts/xl/robustness_checks.py geometry|external --model <id>;  python scripts/xl/robustness_checks.py crossmodel
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from emoactsteer.xl import geometry as G
from emoactsteer.xl.data import EMOTIONS
from emoactsteer.xl.io import RESULTS, base_parser, langs_of, out_dir, save_json, steer_layer

NRC = Path(os.environ.get("NRC_VAD", "data/external/nrc/NRC-VAD-Lexicon/NRC-VAD-Lexicon.txt"))
ENVENT_MAP = {"anger": "angry", "fear": "afraid", "joy": "happy", "sadness": "sad", "guilt": "guilty",
              "pride": "proud", "surprise": "surprised"}
MODELS = ["meta-llama/Llama-3.1-8B-Instruct", "google/gemma-4-12B-it", "Qwen/Qwen3.5-9B", "bigscience/bloomz-7b1",
          "google/gemma-4-31B-it"]


def nrc_va():
    va = {}
    for line in open(NRC, encoding="utf-8"):
        w, *x = line.rstrip("\n").split("\t")
        if w in EMOTIONS:
            va[w] = (float(x[0]), float(x[1]))
    return np.array([va[e] for e in EMOTIONS])  # (20, 2): valence, arousal on 0-1


def project_out(x, basis):
    return x if basis is None else x - (x @ basis) @ basis.T


def mat(vecs):
    return torch.stack([vecs[e] for e in EMOTIONS]).float()


def rdm(V):
    V = torch.nn.functional.normalize(V, dim=1)
    return (1 - V @ V.T).numpy()


def upper(m):
    i, j = np.triu_indices(len(m), 1)
    return m[i, j]


def rsa(a, b):
    return float(spearmanr(upper(a), upper(b))[0])


def perm_p(a, b, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    obs = rsa(a, b)
    ub = upper(b)
    i, j = np.triu_indices(len(a), 1)
    cnt = 0
    for _ in range(n):
        p = rng.permutation(len(a))
        cnt += spearmanr(a[p][:, p][i, j], ub)[0] >= obs
    return float((1 + cnt) / (n + 1))


def load_lang(d, lang, layer):
    a = torch.load(d / f"acts_{lang}.pt", weights_only=False)
    X = a["acts"][layer].float()
    split = np.array(a["split"])
    return {"X": X, "emo": np.array(a["emotion"]), "topic": np.array(a["topic"]), "train": split == "train",
            "neutral": a["neutral"][layer].float() if a.get("neutral") else None}


def geometry(args):
    d = out_dir(args.model, False)
    info = json.loads((d / "model_info.json").read_text())
    L = steer_layer(d, info["n_layers"])
    langs = langs_of(args)
    D = {l: load_lang(d, l, L) for l in langs}
    out = {"layer": L}
    basis, mean, vecs, shuf = {}, {}, {}, {}
    for l, x in D.items():
        tr = x["train"]
        basis[l] = G.neutral_basis(x["neutral"])
        mean[l] = x["X"][tr].mean(0)
        vecs[l] = mat(G.label_vectors(x["X"][tr], x["emo"][tr], basis[l], EMOTIONS))
        shuf[l] = mat(G.label_vectors(x["X"][tr], G.shuffled_labels(list(x["emo"][tr]), seed=1), basis[l], EMOTIONS))

    # ---- frozen-vector zero-shot transfer ----
    rng = np.random.default_rng(0)
    tr_idx = {l: np.where(D[l]["train"])[0] for l in langs}
    sub = {l: rng.choice(tr_idx[l], min(600, len(tr_idx[l])), replace=False) for l in langs}
    Xlid = torch.cat([D[l]["X"][sub[l]] for l in langs])
    ylid = np.concatenate([[l] * len(sub[l]) for l in langs])
    lid = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1)).fit(Xlid.numpy(), ylid)
    W = lid[-1].coef_ / lid[0].scale_  # directions in activation space that separate languages
    Q = torch.tensor(np.linalg.qr(W.T)[0], dtype=torch.float32)  # (d, 5)
    # a stronger language subspace: top PCs of the five language means' differences plus classifier directions
    M5 = torch.stack([D[l]["X"][D[l]["train"]].mean(0) for l in langs])
    Q = torch.tensor(np.linalg.qr(np.concatenate([W.T, (M5 - M5.mean(0)).T.numpy()], 1))[0], dtype=torch.float32)

    def feats(l, X, version):
        if version == "raw":
            return X
        if version == "lang_mean":
            return project_out(X - mean[l], basis[l])
        if version == "global_mean":
            return X - gmean
        return project_out(X - gmean, Q)  # pooled mean removed, then the language-ID subspace

    gmean = torch.stack([mean[l] for l in langs]).mean(0)
    trans, lid_left = {}, {}
    for version in ("raw", "global_mean", "lang_id_proj", "lang_mean"):
        trans[version] = {}
        te_feats = {l: feats(l, D[l]["X"][~D[l]["train"]], version) for l in langs}
        for s in langs:
            for t in langs:
                y = D[t]["emo"][~D[t]["train"]]
                for kind, V in (("emotion", vecs[s]), ("shuffled", shuf[s])):
                    sc = torch.nn.functional.normalize(te_feats[t], dim=1) @ torch.nn.functional.normalize(V, dim=1).T
                    pred = np.array(EMOTIONS)[sc.argmax(1).numpy()]
                    trans[version][f"{s}->{t}|{kind}"] = {"acc": float((pred == y).mean()),
                                                          "macro_f1": float(f1_score(y, pred, average="macro"))}
        # how much language identity is left after this version (held-out stories)
        Xtr = torch.cat([feats(l, D[l]["X"][sub[l]], version) for l in langs]).numpy()
        Xte = torch.cat([te_feats[l][:300] for l in langs]).numpy()
        yte = np.concatenate([[l] * min(300, len(te_feats[l])) for l in langs])
        clf = make_pipeline(StandardScaler(), PCA(64, random_state=0), LogisticRegression(max_iter=2000)).fit(Xtr, ylid)
        lid_left[version] = float((clf.predict(Xte) == yte).mean())
    out["transfer"] = trans
    out["language_id_accuracy"] = lid_left

    # ---- anisotropy ----
    an = {}
    for l, x in D.items():
        X = x["X"][x["train"]]
        idx = rng.choice(len(X), 2000, replace=False)
        Xs = X[idx]
        i, j = rng.integers(0, 2000, 3000), rng.integers(0, 2000, 3000)
        ok = i != j

        def mcos(Z):
            Z = torch.nn.functional.normalize(Z, dim=1)
            c = (Z[i[ok]] * Z[j[ok]]).sum(1).numpy()
            return {"mean": float(c.mean()), "p5": float(np.percentile(c, 5)), "p95": float(np.percentile(c, 95))}
        ev = np.linalg.svd((Xs - Xs.mean(0)).numpy(), compute_uv=False) ** 2
        pr = ev / ev.sum()
        an[l] = {"cos_raw": mcos(Xs), "cos_centred": mcos(Xs - mean[l]),
                 "cos_centred_denoised": mcos(project_out(Xs - mean[l], basis[l])),
                 "pc1_share": float(pr[0]), "top10_share": float(pr[:10].sum()),
                 "effective_rank": float(np.exp(-(pr * np.log(pr + 1e-12)).sum())),
                 "raw_pc1_share_uncentred": float((np.linalg.svd(Xs.numpy(), compute_uv=False)[0] ** 2) /
                                                  (Xs.numpy() ** 2).sum())}
    out["anisotropy"] = an

    # ---- RSA with emotion-permutation p and topic-bootstrap CI ----
    R = {l: rdm(vecs[l]) for l in langs}
    out["rdm"] = {l: R[l].tolist() for l in langs}
    topics = sorted(set(D["en"]["topic"][D["en"]["train"]]))
    sums = {}
    for l, x in D.items():
        tr = x["train"]
        X, e, t = x["X"][tr], x["emo"][tr], x["topic"][tr]
        S = torch.zeros(len(topics), len(EMOTIONS), X.shape[1])
        C = torch.zeros(len(topics), len(EMOTIONS))
        ti = {k: i for i, k in enumerate(topics)}
        ei = {k: i for i, k in enumerate(EMOTIONS)}
        for r in range(len(X)):
            if t[r] in ti:
                S[ti[t[r]], ei[e[r]]] += X[r]
                C[ti[t[r]], ei[e[r]]] += 1
        sums[l] = (S, C)

    def boot_vecs(l, draw):
        S, C = sums[l]
        s, c = S[draw].sum(0), C[draw].sum(0)
        means = s / c.clamp(min=1).unsqueeze(1)
        grand = s.sum(0) / c.sum()
        return project_out(means - grand, basis[l])

    pairs = [(a, b) for i, a in enumerate(langs) for b in langs[i + 1:]]
    boots = {f"{a}-{b}": [] for a, b in pairs}
    for _ in range(200):
        draw = torch.tensor(rng.integers(0, len(topics), len(topics)))
        Rb = {l: rdm(boot_vecs(l, draw)) for l in langs}
        for a, b in pairs:
            boots[f"{a}-{b}"].append(rsa(Rb[a], Rb[b]))
    out["rsa"] = {f"{a}-{b}": {"rho": rsa(R[a], R[b]), "p_perm": perm_p(R[a], R[b], n=args.n_perm),
                               "ci95": [float(np.percentile(boots[f"{a}-{b}"], 2.5)),
                                        float(np.percentile(boots[f"{a}-{b}"], 97.5))]} for a, b in pairs}

    # ---- English-anchored human check (NRC-VAD) ----
    va = nrc_va()
    z = (va - va.mean(0)) / va.std(0)
    H = np.sqrt(((z[:, None, :] - z[None, :, :]) ** 2).sum(-1))
    hum = {}
    for l in langs:
        V = vecs[l].numpy()
        res = {"rsa_va": rsa(R[l], H), "p_perm": perm_p(R[l], H, n=args.n_perm)}
        def loo(F, T):
            pred = np.zeros_like(T)
            for i in range(20):
                tr = np.arange(20) != i
                m = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(F[tr], T[tr])
                pred[i] = m.predict(F[i:i + 1])[0]
            return pred

        for k in (2, 5, 10, 19):
            # PCA basis refitted without the held-out emotion inside each fold
            pred = np.zeros_like(z)
            for i in range(20):
                tr = np.arange(20) != i
                pca = PCA(k).fit(V[tr])
                m = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(pca.transform(V[tr]), z[tr])
                pred[i] = m.predict(pca.transform(V[i:i + 1]))[0]
            rv, ra = pearsonr(pred[:, 0], z[:, 0])[0], pearsonr(pred[:, 1], z[:, 1])[0]
            null = []  # permutation null: emotion labels of the human ratings shuffled
            F = PCA(k).fit_transform(V)
            for _ in range(200):
                zp = z[rng.permutation(20)]
                pp = loo(F, zp)
                null.append([pearsonr(pp[:, 0], zp[:, 0])[0], pearsonr(pp[:, 1], zp[:, 1])[0]])
            null = np.array(null)
            res[f"k{k}"] = {"r_valence": float(rv), "r_arousal": float(ra),
                            "null95_valence": float(np.percentile(null[:, 0], 95)),
                            "null95_arousal": float(np.percentile(null[:, 1], 95)),
                            "p_valence": float((1 + (null[:, 0] >= rv).sum()) / 201),
                            "p_arousal": float((1 + (null[:, 1] >= ra).sum()) / 201)}
        pcs = PCA(5).fit_transform(V)
        res["pc_corr"] = {f"PC{i + 1}": {"valence": float(pearsonr(pcs[:, i], z[:, 0])[0]),
                                         "arousal": float(pearsonr(pcs[:, i], z[:, 1])[0])} for i in range(5)}
        hum[l] = res
    out["human_nrc"] = hum

    # ---- extraction sensitivity (CPU part) ----
    m2 = {}
    for l in langs:
        x = D[l]
        tr = x["train"]
        raw = torch.stack([x["X"][tr][x["emo"][tr] == e].mean(0) for e in EMOTIONS])
        cen = mat(G.label_vectors(x["X"][tr], x["emo"][tr], None, EMOTIONS))
        m2[l] = {"raw_means": rsa(rdm(raw), R[l]), "centred_only": rsa(rdm(cen), R[l])}
    m2["en-bn"] = {"reference": rsa(R["en"], R["bn"])}
    for name in ("raw_means", "centred_only"):
        rr = {}
        for l in ("en", "bn"):
            x = D[l]
            tr = x["train"]
            if name == "raw_means":
                rr[l] = rdm(torch.stack([x["X"][tr][x["emo"][tr] == e].mean(0) for e in EMOTIONS]))
            else:
                rr[l] = rdm(mat(G.label_vectors(x["X"][tr], x["emo"][tr], None, EMOTIONS)))
        m2["en-bn"][name] = rsa(rr["en"], rr["bn"])
    a_en = torch.load(d / "acts_en.pt", weights_only=False)
    tr = np.array(a_en["split"]) == "train"
    emo = np.array(a_en["emotion"])[tr]
    layers = a_en["layers"]
    m2["en_other_layers"] = {}
    for ll in layers[::max(1, len(layers) // 6)]:
        Xl = a_en["acts"][ll].float()[torch.tensor(tr)]
        b = G.neutral_basis(a_en["neutral"][ll].float()) if a_en.get("neutral") else None
        m2["en_other_layers"][str(ll)] = rsa(rdm(mat(G.label_vectors(Xl, emo, b, EMOTIONS))), R["en"])
    out["m2"] = m2
    save_json(out, d / "sup_geometry.json")
    print("[sup] geometry done", args.model)


def external(args):
    d = out_dir(args.model, False)
    info = json.loads((d / "model_info.json").read_text())
    L = steer_layer(d, info["n_layers"])
    langs = langs_of(args)
    va = nrc_va()
    z = (va - va.mean(0)) / va.std(0)
    vecs = {}
    for l in langs:
        x = load_lang(d, l, L)
        tr = x["train"]
        vecs[l] = mat(G.label_vectors(x["X"][tr], x["emo"][tr], G.neutral_basis(x["neutral"]), EMOTIONS))
    en_basis = G.neutral_basis(load_lang(d, "en", L)["neutral"])
    rng = np.random.default_rng(0)
    out = {"layer": L}

    eb = torch.load(d / "ext_emobank.pt", weights_only=False)
    rows = eb["rows"]
    X = eb["acts"].float()
    split = np.array([r["split"] for r in rows])
    Y = np.array([[r["V"], r["A"]] for r in rows])
    Xc = project_out(X - X[split == "train"].mean(0), en_basis)  # unlabelled centring on EmoBank train sentences
    Xn = torch.nn.functional.normalize(Xc, dim=1)
    te = split == "test"
    res = {"n_test": int(te.sum())}
    for l in langs:
        S = (Xn @ torch.nn.functional.normalize(vecs[l], dim=1).T).numpy()
        pv, pa = S @ z[:, 0], S @ z[:, 1]
        res[l] = {"r_valence": float(pearsonr(pv[te], Y[te, 0])[0]), "r_arousal": float(pearsonr(pa[te], Y[te, 1])[0])}
    rr = []
    for _ in range(20):
        Rv = torch.nn.functional.normalize(torch.randn(20, X.shape[1]), dim=1)
        S = (Xn @ Rv.T).numpy()
        rr.append([abs(pearsonr((S @ z[:, 0])[te], Y[te, 0])[0]), abs(pearsonr((S @ z[:, 1])[te], Y[te, 1])[0])])
    res["random_abs_r"] = {"valence": float(np.mean([x[0] for x in rr])), "arousal": float(np.mean([x[1] for x in rr]))}
    trn = split == "train"
    pca = PCA(256, random_state=0).fit(Xc[trn].numpy())
    for name, F in (("full_activation", pca.transform(Xc.numpy())),
                    ("story_vector_scores_en", (Xn @ torch.nn.functional.normalize(vecs["en"], dim=1).T).numpy())):
        m = Ridge(alpha=10.0).fit(F[trn], Y[trn])
        P = m.predict(F[te])
        res[f"supervised_{name}"] = {"r_valence": float(pearsonr(P[:, 0], Y[te, 0])[0]),
                                     "r_arousal": float(pearsonr(P[:, 1], Y[te, 1])[0])}
    out["emobank"] = res

    ev = torch.load(d / "ext_envent.pt", weights_only=False)
    rows = ev["rows"]
    X = ev["acts"].float()
    Xc = project_out(X - X.mean(0), en_basis)
    Xn = torch.nn.functional.normalize(Xc, dim=1)
    lab = np.array([r["emotion"] for r in rows])
    keep = np.isin(lab, list(ENVENT_MAP))
    gold = np.array([ENVENT_MAP.get(x, "") for x in lab])
    targets = list(ENVENT_MAP.values())
    ti = [EMOTIONS.index(e) for e in targets]
    from scripts.xl.external_read import APPRAISALS
    A = np.array([[r[a] for a in APPRAISALS] for r in rows])
    res = {"n_mapped": int(keep.sum()), "n": len(rows), "chance_f1": 1 / len(targets)}
    for l in langs:
        S = (Xn @ torch.nn.functional.normalize(vecs[l], dim=1).T).numpy()
        pred = np.array(targets)[S[keep][:, ti].argmax(1)]
        res[l] = {"macro_f1": float(f1_score(gold[keep], pred, average="macro")),
                  "acc": float((pred == gold[keep]).mean()),
                  "r_pleasantness": float(pearsonr(S @ z[:, 0], A[:, APPRAISALS.index("pleasantness")])[0])}
    S = (Xn @ torch.nn.functional.normalize(vecs["en"], dim=1).T).numpy()
    kf = KFold(5, shuffle=True, random_state=0)
    feats = {"va_only": np.stack([S @ z[:, 0], S @ z[:, 1]], 1), "vector_scores": S,
             "full_activation": PCA(256, random_state=0).fit_transform(Xc.numpy())}
    for name, F in feats.items():
        P = cross_val_predict(Ridge(alpha=10.0), F, A, cv=kf)
        r2 = 1 - ((P - A) ** 2).sum(0) / ((A - A.mean(0)) ** 2).sum(0)
        res[f"appraisal_r2_{name}"] = {"mean": float(r2.mean()), **{a: float(v) for a, v in zip(APPRAISALS, r2)}}
    out["envent"] = res
    save_json(out, d / "sup_external.json")
    print("[sup] external done", args.model)


def crossmodel(args):
    R = {}
    for m in MODELS:
        f = RESULTS / "runs" / m.replace("/", "_") / "sup_geometry.json"
        if f.exists():
            R[m] = {l: np.array(v) for l, v in json.loads(f.read_text())["rdm"].items()}
    out = {}
    names = list(R)
    for l in ("en", "es", "hi", "bn", "zh"):
        out[l] = {f"{a.split('/')[-1]}~{b.split('/')[-1]}": rsa(R[a][l], R[b][l])
                  for i, a in enumerate(names) for b in names[i + 1:]}
    save_json(out, RESULTS / "runs" / "sup_crossmodel.json")
    print(json.dumps({l: (min(v.values()), max(v.values())) for l, v in out.items()}, indent=1))


def main():
    p = base_parser(__doc__)
    p.add_argument("what", choices=["geometry", "external", "crossmodel"])
    p.add_argument("--n-perm", type=int, default=5000)
    args = p.parse_args()
    {"geometry": geometry, "external": external, "crossmodel": crossmodel}[args.what](args)


if __name__ == "__main__":
    main()
