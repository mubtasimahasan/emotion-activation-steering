"""
Cross-lingual directional agreement (H2). Does each held-out Bangla "happy" story point along the
*English* "happy" vector, and how does that compare with Bangla's own vector?
  - Emotion: every test-topic story in language B, minus B's train grand mean, neutral components removed, is
    compared (cosine) with language A's vector for its emotion and with B's own vector (both from train topics).
  - Topic control: topic vectors are built from the stories of 10 emotions and tested on the stories of the other
    10, so the same comparison can be made for topics without leakage.
  - Per ordered pair (A, B): median cosine, wrong-way share (cosine < 0), and cross / same ratio of the medians.
-> exp05x_cross_agreement.json (no GPU)

Usage: python scripts/xl/cross_agree.py --model <id> [--smoke]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn.functional as F

from emoactsteer.xl import geometry as G
from emoactsteer.xl.data import EMOTIONS
from emoactsteer.xl.io import base_parser, langs_of, load_acts, out_dir, save_json, steer_layer


def project_out(x, basis):
    return x if basis is None else x - (x @ basis) @ basis.T


def summary(cos):
    c = np.asarray(cos, dtype=float)
    return {"median": float(np.median(c)), "mean": float(c.mean()), "wrong_way": float((c < 0).mean()), "n": len(c)}


def main():
    p = base_parser(__doc__)
    args = p.parse_args()
    d = out_dir(args.model, args.smoke)
    langs = langs_of(args)
    n_layers = json.loads((d / "model_info.json").read_text())["n_layers"]
    full = {l: load_acts(d, l, split=None) for l in langs}
    layers = full[langs[0]]["layers"]
    L = min(layers, key=lambda x: abs(x - steer_layer(d, n_layers, args.layer)))
    denoise = all(full[l]["neutral"] for l in langs)
    print(f"[cross_agree] layer={L} denoise={denoise}", flush=True)

    emo_half = set(EMOTIONS[::2])  # topic control: vectors from these emotions' stories, tested on the rest
    V, T, X, XT = {}, {}, {}, {}
    for l in langs:
        a = full[l]
        acts = a["acts"][L].float()
        basis = G.neutral_basis(a["neutral"][L].float()) if denoise else None
        emo, top, split = np.array(a["emotion"]), np.array(a["topic"]), np.array(a["split"])
        tr, te = split == "train", split == "test"
        V[l] = G.label_vectors(acts[torch.tensor(tr)], list(emo[tr]), basis, EMOTIONS)
        mu = acts[torch.tensor(tr)].mean(0)
        X[l] = (F.normalize(project_out(acts[torch.tensor(te)] - mu, basis), dim=1), list(emo[te]))
        # topic control: train topics only, split by emotion
        fit = tr & np.isin(emo, list(emo_half))
        held = tr & ~np.isin(emo, list(emo_half))
        T[l] = G.label_vectors(acts[torch.tensor(fit)], list(top[fit]), basis)
        mu_t = acts[torch.tensor(fit)].mean(0)
        XT[l] = (F.normalize(project_out(acts[torch.tensor(held)] - mu_t, basis), dim=1), list(top[held]))
    del full

    def cosines(x, labels, vecs):
        keep = [i for i, k in enumerate(labels) if k in vecs]
        if not keep:
            return []
        W = torch.stack([F.normalize(vecs[labels[i]].float(), dim=0) for i in keep])
        return (x[torch.tensor(keep)] * W).sum(1).tolist()

    out = {"meta": {"model": args.model, "layer": L, "denoise": denoise,
                    "topic_control": "topic vectors from 10 emotions' stories, tested on the other 10"},
           "pairs": {}, "same": {}, "per_emotion": {}}
    for b in langs:
        same_e = cosines(*X[b], V[b])
        same_t = cosines(*XT[b], T[b])
        out["same"][b] = {"emotion": summary(same_e), "topic": summary(same_t)}
        for a in langs:
            if a == b:
                continue
            ce = cosines(*X[b], V[a])
            ct = cosines(*XT[b], T[a])
            se, st = summary(ce), summary(ct)
            out["pairs"][f"{a}->{b}"] = {
                "emotion": {**se, "ratio_to_same": se["median"] / out["same"][b]["emotion"]["median"]},
                "topic": {**st, "ratio_to_same": st["median"] / out["same"][b]["topic"]["median"]}}
        if b != "en" and "en" in langs:  # per-emotion en->b, the main cross-lingual case
            x, lab = X[b]
            out["per_emotion"][f"en->{b}"] = {
                e: summary(cosines(x[torch.tensor([i for i, k in enumerate(lab) if k == e])], [e] * lab.count(e),
                                   V["en"]))["median"] for e in EMOTIONS if e in lab}
        print(f"[cross_agree] {b}: same {out['same'][b]['emotion']['median']:.3f}", flush=True)
    save_json(out, d / "exp05x_cross_agreement.json")


if __name__ == "__main__":
    main()
