"""
Probe readout of the transfer generations (a third readout, no judge): a linear probe trained on the stories reads
the emotion of each generated text.
  - Probe: per language, 20-class logistic regression on the train-topic story activations at the steering layer
    (the same mean pooling as the stories: raw text, first 20 tokens skipped); accuracy on test-topic stories.
  - Readout: every continuation is read the same way by the UNSTEERED model (text only, like the judge) and the
    prompt language's probe gives P(emotion) for the 6 core emotions.
  - Effect = slope of P(target) over strength per (source vector language -> prompt language, emotion), collapsed
    outputs excluded; random directions give the null (slope of every core emotion's P under a random push).
-> gen_effect.probe.jsonl (per row), exp09_probe.json (summary)

Other text sets (--what), read the same way with all 20 emotion probabilities kept:
  window  dose-response: P(steered emotion) at every strength of the window grid, next to the collapse rate
          (collapsed outputs are kept in the rate and excluded from the mean P)  -> window_items.probe.jsonl,
          exp07_dose.json
  interp  algebra: mean P(A) and P(B) for A - B, A + B and the interpolation, vs unsteered
          -> gen_interp.probe.jsonl, exp04_probe.json
  mixed   mixed-language algebra: the same for lang1:A + lang2:B etc., plus the output script
          -> gen_mixed.probe.jsonl, exp04_mixed_probe.json

Usage: python scripts/xl/probe_readout.py --model <id> [--what effect|window|interp|mixed] [--smoke]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from emoactsteer.xl.core import load_lm, read_acts
from emoactsteer.xl.data import CORE6, EMOTIONS
from emoactsteer.xl.geometry import slope
from emoactsteer.xl.io import base_parser, langs_of, load_acts, load_jsonl, out_dir, save_json, save_jsonl, steer_layer


def fit_probe(d, lang, L, seed):
    tr, full = load_acts(d, lang), load_acts(d, lang, split=None)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000, random_state=seed))
    clf.fit(tr["acts"][L].float().numpy(), tr["emotion"])
    te = [i for i, s in enumerate(full["split"]) if s == "test"]
    acc = float(np.mean(clf.predict(full["acts"][L][te].float().numpy()) == np.array(full["emotion"])[te])) if te else None
    return clf, acc, int(tr["skip_tokens"]) if "skip_tokens" in tr else 20


SOURCES = {"window": "window_items", "interp": "gen_interp", "mixed": "gen_mixed",
           "all20": "gen_effect_all20"}   # response 20 emotions steered, all 20 probabilities kept


def read_all(lm, d, L, rows, langs, args):
    """All 20 probabilities for every row, read by the unsteered model with the row language's probe."""
    out, acc = [], {}
    for lang in langs:
        rs = [r for r in rows if r["lang"] == lang]
        if not rs:
            continue
        clf, acc[lang], skip = fit_probe(d, lang, L, args.seed)
        X = read_acts(lm, [r["text"] for r in rs], [L], mode="mean", skip_tokens=skip, batch_size=args.batch_size)[L]
        P, cls = clf.predict_proba(X.numpy()), list(clf.classes_)
        for r, pr in zip(rs, P):
            out.append({k: r.get(k) for k in ("lang", "pair", "direction", "strength", "prompt", "sample", "collapsed",
                                               "dominant")}
                       | {"p": {e: round(float(pr[cls.index(e)]), 5) for e in EMOTIONS if e in cls}})
        print(f"[probe] {lang}: {len(rs)} texts read (probe acc {acc[lang]:.2f})", flush=True)
    return out, acc


def summarise(what, scored, langs):
    mean = lambda xs: float(np.mean(xs)) if xs else None
    res = {}
    for lang in langs:
        S = [s for s in scored if s["lang"] == lang]
        if what == "window":
            grid = sorted({s["strength"] for s in S})
            per = {}
            for dname in sorted({s["direction"] for s in S}):
                e = dname.split(":")[1] if dname.startswith("emotion:") else None
                sel = [s for s in S if s["direction"] == dname]
                per[dname] = {"collapse": {x: mean([s["collapsed"] for s in sel if s["strength"] == x]) for x in grid}}
                targets = [e] if e else CORE6   # random: mean over the 6 core emotions (null)
                per[dname]["p_target"] = {x: mean([np.mean([s["p"][t] for t in targets]) for s in sel
                                                   if s["strength"] == x and not s["collapsed"]]) for x in grid}
            res[lang] = per
        else:
            base = [s for s in S if s["direction"] == "none" and not s["collapsed"]]
            per = {"none": {e: mean([s["p"][e] for s in base]) for e in EMOTIONS}}
            for s_ in S:
                if s_["direction"] == "none":
                    continue
                a, b = s_["pair"].split(":")
                key = f"{s_['pair']}|{s_['direction']}|{s_['strength']}"
                if key in per:
                    continue
                sel = [s for s in S if s["pair"] == s_["pair"] and s["direction"] == s_["direction"]
                       and s["strength"] == s_["strength"]]
                ok = [s for s in sel if not s["collapsed"]]
                per[key] = {"p_A": mean([s["p"][a] for s in ok]), "p_B": mean([s["p"][b] for s in ok]),
                            "base_A": per["none"][a], "base_B": per["none"][b],
                            "collapse": mean([s["collapsed"] for s in sel]), "n": len(sel),
                            "script": {k: sum(1 for s in sel if s.get("dominant") == k) / len(sel)
                                       for k in {s.get("dominant") for s in sel} if k}}
            res[lang] = per
    return res


def main():
    p = base_parser(__doc__)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--what", choices=["effect", "window", "interp", "mixed", "all20"], default="effect")
    p.add_argument("--max-sample", type=int, default=None, help="keep only rows with sample < N (speed, e.g. 8-bit models)")
    args = p.parse_args()
    d = out_dir(args.model, args.smoke)
    langs = langs_of(args)
    if args.what != "effect":
        rows = load_jsonl(d / f"{SOURCES[args.what]}.jsonl")
        if args.max_sample is not None:
            rows = [r for r in rows if r.get("sample", 0) < args.max_sample]
        langs = [l for l in langs if any(r["lang"] == l for r in rows)]
        lm = load_lm(args.model, args.device, args.use_4bit, use_8bit=args.use_8bit)
        L = steer_layer(d, lm.n_layers, args.layer)
        scored, acc = read_all(lm, d, L, rows, langs, args)
        save_jsonl(scored, d / f"{SOURCES[args.what]}.probe.jsonl")
        if args.what == "all20":
            return
        name = {"window": "exp07_dose.json", "interp": "exp04_probe.json", "mixed": "exp04_mixed_probe.json"}[args.what]
        save_json({"meta": {"model": args.model, "layer": L, "probe_accuracy": acc},
                   "langs": summarise(args.what, scored, langs)}, d / name)
        return
    rows = load_jsonl(d / "gen_effect.jsonl")
    lm = load_lm(args.model, args.device, args.use_4bit, use_8bit=args.use_8bit)
    L = steer_layer(d, lm.n_layers, args.layer)
    out = {"meta": {"model": args.model, "layer": L, "probe": "20-class logistic regression, C=0.05, standardised"},
           "probe_accuracy": {}, "langs": {}}
    scored = []
    for lang in langs:
        rs = [r for r in rows if r["lang"] == lang]
        if not rs:
            continue
        clf, acc, skip = fit_probe(d, lang, L, args.seed)
        out["probe_accuracy"][lang] = acc
        print(f"[probe] {lang}: test-topic story accuracy {acc:.3f} (chance 0.05), {len(rs)} texts", flush=True)
        X = read_acts(lm, [r["text"] for r in rs], [L], mode="mean", skip_tokens=skip, batch_size=args.batch_size)[L]
        P = clf.predict_proba(X.numpy())
        cls = list(clf.classes_)
        for r, pr in zip(rs, P):
            scored.append({k: r[k] for k in ("lang", "direction", "strength", "prompt", "sample", "collapsed")}
                          | {"probe": {e: float(pr[cls.index(e)]) for e in CORE6}, "probe_top": cls[int(pr.argmax())]})
        # effect slopes
        ok = [s for s in scored if s["lang"] == lang and not s["collapsed"]]
        grid = sorted({s["strength"] for s in ok})
        base = [s for s in ok if s["direction"] == "none"]

        def curve(sel, e):
            ys = [np.mean([s["probe"][e] for s in sel if s["strength"] == x] or [np.nan]) for x in grid]
            ys = [np.mean([s["probe"][e] for s in base]) if (x == 0 and np.isnan(y)) else y for x, y in zip(grid, ys)]
            keep = [(x, y) for x, y in zip(grid, ys) if not np.isnan(y)]
            return slope([x for x, _ in keep], [y for _, y in keep]) if len(keep) > 2 else None

        res = {"vec": {}, "random": {}}
        for src in sorted({s["direction"].split(":")[1] for s in ok if s["direction"].startswith("vec:")}):
            res["vec"][src] = {e: curve([s for s in ok if s["direction"] == f"vec:{src}:{e}"], e) for e in CORE6}
        rnd = [s for s in ok if s["direction"].startswith("random")]
        res["random"] = {e: curve(rnd, e) for e in CORE6}
        same = res["vec"].get(lang, {})
        res["relative"] = {src: (np.nanmean([v[e] for e in CORE6 if v[e] is not None])
                                 / np.nanmean([same[e] for e in CORE6 if same.get(e) is not None]))
                           for src, v in res["vec"].items() if same}
        res["mean_slope"] = {src: float(np.nanmean([x for x in v.values() if x is not None])) for src, v in res["vec"].items()}
        res["mean_slope"]["random"] = float(np.nanmean([x for x in res["random"].values() if x is not None]))
        out["langs"][lang] = res
        print(f"[probe] {lang}: mean P(target) slope per source {res['mean_slope']}", flush=True)
        save_json(out, d / "exp09_probe.json")
    save_jsonl(scored, d / "gen_effect.probe.jsonl")
    save_json(out, d / "exp09_probe.json")


if __name__ == "__main__":
    main()
