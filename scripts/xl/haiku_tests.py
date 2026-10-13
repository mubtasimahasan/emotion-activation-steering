"""
Tests with the second generator (Claude Haiku 5.5 stories; haiku_corpus.py), en + bn, the 20
held-out topics. Stories are cleaned as the main corpus and read like it (mean over tokens after the first 20) at the
steering layer only. Vectors are mean-difference vectors with the model's own neutral-text denoising (as geometry.py).
  read (GPU): -> runs/<model>/haiku_acts_{en,bn}.pt {layer, acts, emotion, topic}
  eval (CPU): per model and language
    (a) cosine of Haiku-built vs Luna-built vectors on the SAME held-out topics (diagonal mean, 20-way top-1
        retrieval), next to Luna train-topic vs Luna held-out (a same-generator reference);
    (b) Luna train-topic vectors classify Haiku stories (top-1 of 20 by projection, stories centred, neutral PCs
        removed), next to Luna's own held-out stories; null = vectors from 3 shuffled-label runs;
    (c) d' of Haiku stories along Haiku-built vectors (as geometry.py), bn vs en, next to Luna held-out stories (same topics);
    (d) the same on the LoRA arms (seed 0) for Bangla.
  -> results/xl/revision/haiku_tests.json
Usage: python scripts/xl/haiku_tests.py read --model <id> [--use-8bit];  python scripts/xl/haiku_tests.py eval
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
MODELS = ["meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen3.5-9B", "google/gemma-4-12B-it", "bigscience/bloomz-7b1",
          "google/gemma-4-31B-it"]
LORA = ["ft/llama31-bn-emotion", "ft/llama31-bn-neutral", "ft/llama31-bn-neutral_story-s0"]
ROOT = Path(__file__).resolve().parents[2]
# --corpus haiku (second generator, default) | diary (second template, same generator); files are prefixed by it
CORPUS = sys.argv[sys.argv.index("--corpus") + 1] if "--corpus" in sys.argv else "haiku"
if "--corpus" in sys.argv:
    i = sys.argv.index("--corpus"); del sys.argv[i:i + 2]


def haiku_rows(lang):
    from emoactsteer.xl.data import _clean, _hf_stories_dir
    p = ROOT / "data" / f"stories_{CORPUS}" / f"{lang}.jsonl"
    if not p.exists() and _hf_stories_dir() is not None:   # same file in the Hugging Face corpus
        p = _hf_stories_dir() / f"stories_{CORPUS}" / f"{lang}.jsonl"
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return _clean(rows, lang)


def read(argv):
    from emoactsteer.xl.core import load_lm, read_acts
    from emoactsteer.xl.io import base_parser, out_dir, steer_layer
    p = base_parser(__doc__)
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args(argv)
    d = out_dir(args.model, args.smoke)
    lm = load_lm(args.model, args.device, args.use_4bit, use_8bit=args.use_8bit)
    L = steer_layer(d, lm.n_layers, args.layer)
    langs = ["bn"] if args.model.startswith("ft/") else ["en", "bn"]
    for lang in langs:
        rows = haiku_rows(lang)
        a = read_acts(lm, [r["text"] for r in rows], [L], mode="mean", skip_tokens=20, batch_size=args.batch_size)[L].half()
        from emoactsteer.xl.data import load_neutral
        neu = load_neutral(lang)
        na = read_acts(lm, neu, [L], mode="mean", skip_tokens=0, batch_size=args.batch_size)[L].half() if neu else None
        torch.save({"layer": L, "acts": a, "neutral": na, "emotion": [r["emotion"] for r in rows], "topic": [r.get("topic") for r in rows]},
                   d / f"{CORPUS}_acts_{lang}.pt")
        print(f"[{CORPUS}] {args.model} {lang}: {len(rows)} stories at layer {L}", flush=True)


def evaluate():
    from emoactsteer.xl import geometry as G
    from emoactsteer.xl.data import EMOTIONS
    from emoactsteer.xl.io import RESULTS, load_acts, save_json
    keys = list(EMOTIONS)
    out = {"models": {}}

    def classify(X, basis, V):
        Z = X - X.mean(0)
        if basis is not None:
            Z = Z - (Z @ basis) @ basis.T
        M = torch.stack([V[k] for k in keys])
        return np.array(keys)[(Z @ M.T).argmax(1).numpy()]

    def dp(X, lab, basis):
        v = G.label_vectors(X, lab, basis, None)
        x = G.dprime(X, lab, v)
        return float(np.nanmean(list(x.values())))

    for m in MODELS + (LORA if CORPUS == "haiku" else []):
        d = RESULTS / "runs" / m.replace("/", "_")
        res = {}
        for lang in ("en", "bn"):
            f = d / f"{CORPUS}_acts_{lang}.pt"
            if not f.exists():
                continue
            h = torch.load(f, weights_only=False)
            L, H, hl = h["layer"], h["acts"].float(), h["emotion"]
            full = load_acts(d, lang, split=None)
            tr = [i for i, s in enumerate(full["split"]) if s == "train"]
            te = [i for i, s in enumerate(full["split"]) if s == "test"]
            A = full["acts"][L].float()
            basis = G.neutral_basis(full["neutral"][L].float()) if full["neutral"] else None
            tr_lab, te_lab = [full["emotion"][i] for i in tr], [full["emotion"][i] for i in te]
            v_tr = G.label_vectors(A[tr], tr_lab, basis, None)
            v_te = G.label_vectors(A[te], te_lab, basis, None)
            v_h = G.label_vectors(H, hl, basis, None)
            cm_h, cm_ref = G.cross_matrix(v_h, v_te, keys), G.cross_matrix(v_tr, v_te, keys)
            acc = lambda X, lab, V: float(np.mean(classify(X, basis, V) == np.array(lab)))
            shuf = [G.label_vectors(A[tr], G.shuffled_labels(tr_lab, seed=100 + r), basis, None) for r in range(3)]
            res[lang] = {
                "layer": L, "n_haiku": len(hl), "n_luna_heldout": len(te),
                "a_cos_haiku_vs_luna_heldout": float(np.mean(np.diag(cm_h))), "a_top1_haiku_vs_luna_heldout": G.retrieval(cm_h)["top1_a2b"],
                "a_cos_luna_train_vs_heldout": float(np.mean(np.diag(cm_ref))), "a_top1_luna_train_vs_heldout": G.retrieval(cm_ref)["top1_a2b"],
                "b_top1_haiku": acc(H, hl, v_tr), "b_top1_luna_heldout": acc(A[te], te_lab, v_tr),
                "b_top1_haiku_shuffled": float(np.mean([acc(H, hl, s) for s in shuf])), "chance": 1 / len(keys),
                "c_dprime_haiku": dp(H, hl, basis), "c_dprime_luna_heldout": dp(A[te], te_lab, basis)}
        if res:
            out["models"][m] = res
            print(m.split("/")[-1], {l: {k: round(v, 3) for k, v in r.items() if isinstance(v, float)} for l, r in res.items()}, flush=True)
    save_json(out, RESULTS / "revision" / f"{CORPUS}_tests.json")


SEEDS = {"emotion": ["ft/llama31-bn-emotion", "ft/llama31-bn-emotion-s1r", "ft/llama31-bn-emotion-s2r"],
         "neutral_story": ["ft/llama31-bn-neutral_story-s0", "ft/llama31-bn-neutral_story-s1r", "ft/llama31-bn-neutral_story-s2r"],
         "wikipedia": ["ft/llama31-bn-neutral", "ft/llama31-bn-neutral-s1r", "ft/llama31-bn-neutral-s2r"]}


def ci():
    """95% bootstrap CIs over the 20 emotions (10,000 resamples).
    (a) per emotion: Haiku-Luna cosine of the same emotion minus its mean cosine to the 19 other emotions (null);
    (b) per emotion: top-1 of its Haiku stories with Luna vectors minus the same with shuffled-label vectors (3 seeds);
    (c) per emotion: Bangla minus English d' (Haiku stories, Haiku-built vectors);
    (d) Haiku bn d' per emotion, arm minus arm, the arm = mean over the seeds that are read (s1r/s2r = the retrains, d' checked against seed 0). -> haiku_tests_ci.json"""
    from emoactsteer.xl import geometry as G
    from emoactsteer.xl.data import EMOTIONS
    from emoactsteer.xl.io import RESULTS, load_acts, save_json
    keys, rng = list(EMOTIONS), np.random.default_rng(0)
    idx = rng.integers(0, len(keys), (10000, len(keys)))
    boot = lambda x: {"mean": float(np.mean(x)), "ci95": [float(np.percentile(np.mean(np.asarray(x)[idx], 1), q)) for q in (2.5, 97.5)]}
    rd = lambda m: RESULTS / "runs" / m.replace("/", "_")

    def haiku(m, lang):
        f = rd(m) / f"{CORPUS}_acts_{lang}.pt"
        return torch.load(f, weights_only=False) if f.exists() else None

    def basis_of(m, lang, h):
        try:
            a = load_acts(rd(m), lang, split=None)
            return G.neutral_basis(a["neutral"][h["layer"]].float()) if a["neutral"] else None, a
        except FileNotFoundError:
            return (G.neutral_basis(h["neutral"].float()) if h.get("neutral") is not None else None), None

    def dprime_per_e(h, basis):
        X, lab = h["acts"].float(), h["emotion"]
        v = G.label_vectors(X, lab, basis, None)
        return G.dprime(X, lab, v)

    out = {"n_boot": 10000, "unit": "the 20 emotions", "models": {}, "lora": {}}
    for m in MODELS:
        res, dp = {}, {}
        for lang in ("en", "bn"):
            h = haiku(m, lang)
            if h is None:
                continue
            basis, a = basis_of(m, lang, h)
            L = h["layer"]
            A = a["acts"][L].float()
            tr = [i for i, x in enumerate(a["split"]) if x == "train"]
            te = [i for i, x in enumerate(a["split"]) if x == "test"]
            tr_lab, te_lab = [a["emotion"][i] for i in tr], [a["emotion"][i] for i in te]
            v_h = G.label_vectors(h["acts"].float(), h["emotion"], basis, None)
            v_te = G.label_vectors(A[te], te_lab, basis, None)
            cm = G.cross_matrix(v_h, v_te, keys)
            a_e = [cm[i, i] - np.mean(np.delete(cm[i], i)) for i in range(len(keys))]
            v_tr = G.label_vectors(A[tr], tr_lab, basis, None)
            H, hl = h["acts"].float(), np.array(h["emotion"])

            def pred(V):
                Z = H - H.mean(0)
                if basis is not None:
                    Z = Z - (Z @ basis) @ basis.T
                return np.array(keys)[(Z @ torch.stack([V[k] for k in keys]).T).argmax(1).numpy()]
            p_real = pred(v_tr)
            p_sh = [pred(G.label_vectors(A[tr], G.shuffled_labels(tr_lab, seed=100 + r), basis, None)) for r in range(3)]
            b_e = [np.mean(p_real[hl == k] == k) - np.mean([np.mean(p[hl == k] == k) for p in p_sh]) for k in keys]
            dp[lang] = dprime_per_e(h, basis)
            res[lang] = {"a_cos_same_minus_other": boot(a_e), "b_top1_minus_shuffled": boot(b_e)}
        if "en" in dp and "bn" in dp:
            res["c_dprime_bn_minus_en"] = boot([dp["bn"][k] - dp["en"][k] for k in keys])
        out["models"][m] = res
        print(m.split("/")[-1], {l: {k: (round(v["mean"], 3), [round(x, 3) for x in v["ci95"]]) for k, v in r.items()} if l in ("en", "bn") else (round(r["mean"], 3), [round(x, 3) for x in r["ci95"]]) for l, r in res.items()}, flush=True)
    # (d) LoRA arms on Haiku Bangla
    per = {}
    for arm, ms in (list(SEEDS.items()) + [("base", ["meta-llama/Llama-3.1-8B-Instruct"])] if CORPUS == "haiku" else []):
        rows = []
        for m in ms:
            h = haiku(m, "bn")
            if h is None:
                continue
            basis, _ = basis_of(m, "bn", h)
            d = dprime_per_e(h, basis)
            rows.append([d[k] for k in keys])
        if rows:
            per[arm] = (np.mean(rows, 0), len(rows))
    for a_, b_ in (("emotion", "base"), ("emotion", "neutral_story"), ("emotion", "wikipedia"), ("neutral_story", "base")):
        if a_ in per and b_ in per:
            out["lora"][f"{a_}-{b_}"] = {**boot(per[a_][0] - per[b_][0]), "n_seeds": [per[a_][1], per[b_][1]]}
            print(f"(d) {a_} - {b_} (seeds {per[a_][1]}/{per[b_][1]}): {out['lora'][f'{a_}-{b_}']['mean']:+.3f} {[round(x, 3) for x in out['lora'][f'{a_}-{b_}']['ci95']]}", flush=True)
    save_json(out, RESULTS / "revision" / f"{CORPUS}_tests_ci.json")


if __name__ == "__main__":
    {"read": lambda: read(sys.argv[2:]), "eval": evaluate, "ci": ci}[sys.argv[1]]()
