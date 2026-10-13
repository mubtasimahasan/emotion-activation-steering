"""
Do story-built emotion vectors read emotion in HUMAN-WRITTEN Bangla text?
Data: "Bengali & Banglish" emotion dataset (Mendeley Data, DOI 10.17632/4dnrwbxt8n.2, CC BY 4.0; 80,098 social-media /
news texts in Bengali script with an English translation; labels joy, sadness, anger, disgust, surprise, fear).
Labels mapped to ours: joy->happy, sadness->sad, anger->angry, fear->afraid, surprise->surprised; disgust has no
counterpart and is dropped. A balanced sample of 400 texts per label (2,000; seed 0) is read in Bengali and in the
dataset's English translation (reference), mean-pooled over tokens at the steering layer.

  read  (GPU): -> ext_bnemo.pt in each model folder {layer, acts_bn, acts_en, labels}
  eval  (CPU): frozen classifiers, no training on this data; 5-way macro-F1 (chance about 0.20):
          * vectors: argmax over the 5 emotions' unit vectors of (text activation - mean of the sample), neutral PCs
            removed with the vector language's basis; Bangla texts with Bangla vectors and with English vectors;
            English texts with English vectors;
          * shuffled-label vectors (3 seeds) as the null;
          * probe: 20-way logistic regression trained on the story activations (train topics) of the vector
            language, predictions restricted to the 5 emotions.
        -> results/xl/revision/ext_bnemo.json

Usage: python scripts/xl/ext_bn_emotion.py read --model <id> [--use-8bit];  python scripts/xl/ext_bn_emotion.py eval|eval_lora
(eval_lora: base + the seed-0 LoRA arms (emotion, Wikipedia, neutral stories) -> ext_bnemo_lora.json)
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

DATA = Path(os.environ.get("BN_EMOTION_XLSX", "data/external/bn_emotion_mendeley/data.xlsx"))
MAP = {"joy": "happy", "sadness": "sad", "anger": "angry", "fear": "afraid", "surprise": "surprised"}
N_PER = 400
MODELS = ["meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen3.5-9B", "google/gemma-4-12B-it", "bigscience/bloomz-7b1",
          "google/gemma-4-31B-it"]


def sample():
    import pandas as pd
    df = pd.read_excel(DATA)
    df = df[df["Label"].isin(MAP)]
    df = df[df["Bengali"].astype(str).str.len().between(20, 600) & df["English"].astype(str).str.len().ge(10)]
    parts = [g.sample(N_PER, random_state=0) for _, g in df.groupby("Label")]
    s = pd.concat(parts).sample(frac=1, random_state=0)
    return [str(x).strip() for x in s["Bengali"]], [str(x).strip() for x in s["English"]], [MAP[x] for x in s["Label"]]


def read(argv):
    from emoactsteer.xl.core import load_lm, read_acts
    from emoactsteer.xl.io import base_parser, out_dir, steer_layer
    p = base_parser(__doc__)
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args(argv)
    d = out_dir(args.model, args.smoke)
    lm = load_lm(args.model, args.device, args.use_4bit, use_8bit=args.use_8bit)
    L = steer_layer(d, lm.n_layers, args.layer)
    bn, en, labels = sample()
    out = {"layer": L, "labels": labels}
    for key, texts in (("acts_bn", bn), ("acts_en", en)):
        out[key] = read_acts(lm, texts, [L], mode="mean", batch_size=args.batch_size)[L].half()
    torch.save(out, d / "ext_bnemo.pt")
    print(f"[ext_bnemo] {args.model}: {len(labels)} texts read at layer {L}", flush=True)


LORA = ["meta-llama/Llama-3.1-8B-Instruct", "ft/llama31-bn-emotion", "ft/llama31-bn-neutral", "ft/llama31-bn-neutral_story-s0"]


def evaluate(models=None, out_name="ext_bnemo.json"):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.preprocessing import StandardScaler
    from emoactsteer.xl import geometry as G
    from emoactsteer.xl.data import EMOTIONS
    from emoactsteer.xl.io import RESULTS, load_acts, save_json
    keys = list(MAP.values())
    preds = {}
    out = {"data": "Mendeley 10.17632/4dnrwbxt8n.2 (CC BY 4.0), 400 per label, 5 labels", "chance_macro_f1": 0.2, "models": {}}
    for m in models or MODELS:
        d = RESULTS / "runs" / m.replace("/", "_")
        f = d / "ext_bnemo.pt"
        if not f.exists():
            continue
        e = torch.load(f, weights_only=False)
        L, y = e["layer"], np.array(e["labels"])
        res = {}
        story = {l: load_acts(d, l) for l in ("en", "bn")}
        basis = {l: G.neutral_basis(story[l]["neutral"][L].float()) if story[l]["neutral"] else None for l in story}

        def vec_f1(X, vl, labels_for_vecs):
            v = G.label_vectors(story[vl]["acts"][L].float(), labels_for_vecs, basis[vl], EMOTIONS)
            Z = X.float() - X.float().mean(0)
            if basis[vl] is not None:
                Z = Z - (Z @ basis[vl]) @ basis[vl].T
            V = torch.stack([v[k] for k in keys])
            pred = np.array(keys)[(Z @ V.T).argmax(1).numpy()]
            preds.setdefault(m, {}).setdefault(f"{tl}|{vl}", pred) if labels_for_vecs is story[vl]["emotion"] else None
            return float(f1_score(y, pred, labels=keys, average="macro"))

        for tl, vl in (("bn", "bn"), ("bn", "en"), ("en", "en")):
            X = e[f"acts_{tl}"]
            real = vec_f1(X, vl, story[vl]["emotion"])
            shuf = [vec_f1(X, vl, G.shuffled_labels(story[vl]["emotion"], seed=100 + r)) for r in range(3)]
            # frozen probe: 20-way logistic regression on the vector language's story activations
            S = story[vl]["acts"][L].float().numpy()
            sc = StandardScaler().fit(S)
            clf = LogisticRegression(C=0.05, max_iter=2000).fit(sc.transform(S), story[vl]["emotion"])
            Xt = X.float().numpy()
            Xt = Xt - Xt.mean(0) + S.mean(0)   # centre the external texts on the story mean (domain shift)
            P = clf.predict_proba(sc.transform(Xt))
            cols = [list(clf.classes_).index(k) for k in keys]
            probe = float(f1_score(y, np.array(keys)[P[:, cols].argmax(1)], labels=keys, average="macro"))
            res[f"{tl}_text|{vl}_vectors"] = {"vectors": real, "shuffled_vectors": shuf, "shuffled_mean": float(np.mean(shuf)),
                                              "probe": probe}
        out["models"][m.split("/")[-1] if models is None else m] = {"layer": L, **res}
        print(m.split("/")[-1], {k: (round(v["vectors"], 3), round(v["shuffled_mean"], 3), round(v["probe"], 3)) for k, v in res.items()}, flush=True)
    if models is not None:   # paired bootstrap over texts: macro-F1 of each LoRA arm minus base (vectors readout)
        rng = np.random.default_rng(0)
        base, idx = models[0], None
        for m in models[1:]:
            for c in preds.get(m, {}):
                if c not in preds.get(base, {}):
                    continue
                n = len(y); idx = rng.integers(0, n, (2000, n)) if idx is None else idx
                bs = [f1_score(y[i], preds[m][c][i], labels=keys, average="macro") - f1_score(y[i], preds[base][c][i], labels=keys, average="macro") for i in idx]
                dlt = out["models"][m][c.replace("|", "_text|") + "_vectors"]["vectors"] - out["models"][base][c.replace("|", "_text|") + "_vectors"]["vectors"]
                out["models"][m][c.replace("|", "_text|") + "_vectors"]["minus_base"] = {"mean": float(dlt), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
                print(f"{m} {c}: minus base {dlt:+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]", flush=True)
    save_json(out, RESULTS / "revision" / out_name)


if __name__ == "__main__":
    if sys.argv[1] == "read":
        read(sys.argv[2:])
    elif sys.argv[1] == "eval_lora":   # the LoRA arms (seed 0) vs base on human-written Bengali
        evaluate(LORA, "ext_bnemo_lora.json")
    else:
        evaluate()
