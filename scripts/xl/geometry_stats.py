"""
CPU statistics on saved runs (no generation):
  - beyond cosine (H1):
      * cross-lingual probe transfer: a 20-class logistic probe trained on English train-topic stories, tested on
        language X's test-topic stories (each language centred on its own train mean); reported next to X's own
        probe (ratio 1.0 = English probe reads X as well as X's own probe does). Chance 0.05.
      * RSA: Spearman correlation between the 20x20 emotion-similarity matrices of English and X (rotation
        invariant: asks whether the emotions are arranged the same way, not whether the vectors coincide).
  - starting point: plain vs "imagine the opposite" items, matched by language, emotion and opening
    (native vector); Wilcoxon signed-rank on steerability and on the starting projection; Spearman with p.
  - vocabulary lens table: share of each vector's top-10 decoded tokens in the language's own script, per layer
    (mean over the 20 emotions), and the top tokens of "afraid" at the most readable layer.
  - fine-tunes: cosine between the base model's and each fine-tune's vectors (en, bn).
-> extra_stats.json in each model folder (and runs/pairs/transplant_cosine.json)

Usage: python scripts/xl/geometry_stats.py --models meta-llama/Llama-3.1-8B-Instruct,...
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr, wilcoxon
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from emoactsteer.xl.data import EMOTIONS
from emoactsteer.xl.io import RESULTS, denoise_all, emotion_vectors_at, load_acts, save_json

LANGS = ["en", "es", "hi", "bn", "zh"]
OWN_SCRIPT = {"en": "latin", "es": "latin", "hi": "devanagari", "bn": "bengali", "zh": "han"}


def run_dir(model):
    return RESULTS / "runs" / model.replace("/", "_")


def layer_of(d):
    return json.loads((d / "chosen_layer.json").read_text())["layer"]


def probe(d, L, langs):
    # Each language is centred on its own train mean (as the emotion vectors are), so the transfer test asks
    # whether the emotion directions carry over, not whether the language offsets match.
    mu = {lang: load_acts(d, lang)["acts"][L].float().numpy().mean(0) for lang in langs}

    def xy(lang, split, centre=True):
        a = load_acts(d, lang, split=split)
        X = a["acts"][L].float().numpy()
        return (X - mu[lang] if centre else X), np.array(a["emotion"])
    # PCA inside the pipeline keeps 20 x 4,800 x 4,096 fits to minutes; the same for every language.
    make = lambda: make_pipeline(StandardScaler(), PCA(256, random_state=0),
                                 LogisticRegression(C=0.05, max_iter=3000))
    Xen, yen = xy("en", "train")
    en_clf = make().fit(Xen, yen)
    out = {}
    for lang in langs:
        Xte, yte = xy(lang, "test")
        own = en_clf if lang == "en" else make().fit(*xy(lang, "train"))
        own_acc = float(np.mean(own.predict(Xte) == yte))
        en_acc = float(np.mean(en_clf.predict(Xte) == yte))
        Xraw, _ = xy(lang, "test", centre=False)
        raw_acc = float(np.mean(en_clf.predict(Xraw - mu["en"]) == yte))   # no per-language centring
        out[lang] = {"own_probe_acc": own_acc, "en_probe_acc": en_acc, "ratio": en_acc / own_acc,
                     "en_probe_acc_uncentred": raw_acc}
        print(f"  probe {lang}: own {own_acc:.2f}  en->{lang} {en_acc:.2f} (uncentred {raw_acc:.2f})  ratio {en_acc / own_acc:.2f}", flush=True)
    return out


def rsa(d, L, langs):
    den = denoise_all(d, langs)
    sims = {}
    for lang in langs:
        v = emotion_vectors_at(d, lang, L, den)
        W = torch.stack([F.normalize(v[e].float(), dim=0) for e in EMOTIONS])
        sims[lang] = (W @ W.T).numpy()
    iu = np.triu_indices(len(EMOTIONS), 1)
    return {lang: float(spearmanr(sims["en"][iu], sims[lang][iu]).correlation) for lang in langs if lang != "en"}


def paired17(d):
    rows = [json.loads(l) for l in (d / "mc_items.jsonl").read_text().splitlines() if l.strip()]
    out = {}
    for lang in LANGS:
        native = f"vec:{lang}"
        key = lambda r: (r["emotion"], r["opening"])
        plain = {key(r): r for r in rows if r["lang"] == lang and r["direction"] == native and r["condition"] == "plain"}
        opp = {key(r): r for r in rows if r["lang"] == lang and r["direction"] == native and r["condition"] == "opposite"}
        ks = sorted(set(plain) & set(opp))
        if len(ks) < 10:
            continue
        sp = np.array([plain[k]["steerability"] for k in ks]); so = np.array([opp[k]["steerability"] for k in ks])
        pp = np.array([plain[k]["start_projection"] for k in ks]); po = np.array([opp[k]["start_projection"] for k in ks])
        t1 = spearmanr(pp, sp)
        out[lang] = {
            "n_pairs": len(ks),
            "test1_spearman": float(t1.correlation), "test1_p": float(t1.pvalue),
            "slope_plain_median": float(np.median(sp)), "slope_opposite_median": float(np.median(so)),
            "slope_change_pct": float((np.mean(so) - np.mean(sp)) / abs(np.mean(sp)) * 100),
            "slope_wilcoxon_p": float(wilcoxon(sp, so).pvalue),
            "share_items_slope_drops": float(np.mean(so < sp)),
            "start_shift_mean": float(np.mean(po - pp)), "start_wilcoxon_p": float(wilcoxon(pp, po).pvalue),
        }
    return out


def vocab_table(d):
    f = d / "A5_vocab_lens.json"
    if not f.exists():
        return None
    a = json.loads(f.read_text())
    out = {}
    for lang, emos in a["langs"].items():
        layers = sorted({int(l) for e in emos.values() for l in e})
        own = {l: float(np.mean([emos[e][str(l)]["scripts"].get(OWN_SCRIPT[lang], 0.0) for e in emos])) for l in layers}
        latin = {l: float(np.mean([emos[e][str(l)]["scripts"].get("latin", 0.0) for e in emos])) for l in layers}
        han = {l: float(np.mean([emos[e][str(l)]["scripts"].get("han", 0.0) for e in emos])) for l in layers}
        out[lang] = {"own_script_share": own, "latin_share": latin, "han_share": han,
                     "afraid_tokens": {l: emos["afraid"][str(l)]["tokens"] for l in layers} if "afraid" in emos else {}}
    return out


def transplant_cos():
    base = run_dir("meta-llama/Llama-3.1-8B-Instruct")
    L = layer_of(base)
    out = {}
    for name, d in [("emotion", RESULTS / "runs" / "ft_llama31-bn-emotion"), ("neutral", RESULTS / "runs" / "ft_llama31-bn-neutral"),
                    ("banglallama", run_dir("BanglaLLM/BanglaLLama-3.1-8b-bangla-alpaca-orca-instruct-v0.0.1"))]:
        if not d.exists():
            continue
        out[name] = {}
        for lang in ("en", "bn"):
            vb = emotion_vectors_at(base, lang, L, True); vt = emotion_vectors_at(d, lang, L, True)
            c = [float(F.cosine_similarity(vb[e].float(), vt[e].float(), dim=0)) for e in EMOTIONS]
            out[name][lang] = {"mean": float(np.mean(c)), "min": float(np.min(c))}
        print(f"  transplant cos {name}: en {out[name]['en']['mean']:.3f}  bn {out[name]['bn']['mean']:.3f}", flush=True)
    save_json(out, RESULTS / "runs" / "pairs" / "transplant_cosine.json")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", required=True)
    p.add_argument("--skip-probe", action="store_true")
    args = p.parse_args()
    for m in args.models.split(","):
        d = run_dir(m)
        L = layer_of(d)
        print(f"[extra] {m} (L{L})", flush=True)
        out = {"layer": L, "rsa_en": rsa(d, L, LANGS), "paired17": paired17(d) if (d / "mc_items.jsonl").exists() else None,
               "vocab": vocab_table(d)}
        print(f"  RSA en-X: {out['rsa_en']}", flush=True)
        if not args.skip_probe:
            out["probe_transfer"] = probe(d, L, LANGS)
        save_json(out, d / "extra_stats.json")
    transplant_cos()


if __name__ == "__main__":
    main()
