"""
Analyses that combine the outputs of the other xl scripts (CPU only). Each section
runs if its inputs exist and is skipped with a message otherwise.

  transfer       judged target share vs strength, for every source/target language pair (H3)
  alignment      does cross-lingual alignment predict how well steering transfers? (H3)
  variance       what drives steerability: emotion, language, or model? (variance decomposition)
  collapse       emotion vectors vs norm-matched random directions (H4)
  interference   does steering one emotion move others, in every language? (H4)
  readable       d' vs judged steerability, per language
  safety         is a change in refusal explained by overlap with the refusal direction? (H4)
-> analysis.json

Usage: python scripts/xl/analysis.py --model <id> [--extra-models <id>,<id>] [--smoke]
"""

import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from emoactsteer.xl import geometry as G
from emoactsteer.xl.io import (base_parser, denoise_all, emotion_vectors_at, langs_of, load_jsonl, out_dir,
                                 save_json)


def spearman(x, y):
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 3:
        return {"rho": None, "p": None, "n": int(ok.sum())}
    r = spearmanr(x[ok], y[ok])
    return {"rho": float(r.statistic), "p": float(r.pvalue), "n": int(ok.sum())}


def variance_shares(rows, factors, y_key):
    """Share of variance each factor explains on its own (eta^2) and uniquely (drop in R^2 when removed)."""
    rows = [r for r in rows if r.get(y_key) is not None and not np.isnan(r[y_key])]
    if len(rows) < 5:
        return {"skipped": "too few rows"}
    y = np.array([r[y_key] for r in rows])

    def design(fs):
        cols = [np.ones(len(rows))]
        for f in fs:
            levels = sorted({str(r[f]) for r in rows})
            cols += [np.array([str(r[f]) == lv for r in rows], float) for lv in levels[1:]]
        return np.stack(cols, 1)

    def r2(fs):
        X = design(fs)
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        res = y - X @ beta
        return 1 - res.var() / y.var() if y.var() > 0 else float("nan")

    full = r2(factors)
    return {"r2_full": float(full), "n": len(rows),
            "alone": {f: float(r2([f])) for f in factors},
            "unique": {f: float(full - r2([g for g in factors if g != f])) for f in factors}}


def loo_emotion_r2(points, x_key, y_key, group_key):
    """Leave-one-group-out linear prediction of y from x; R^2 on held-out points."""
    groups = sorted({p[group_key] for p in points})
    if len(groups) < 3:
        return None
    pred, true = [], []
    for g in groups:
        tr = [p for p in points if p[group_key] != g]
        te = [p for p in points if p[group_key] == g]
        X = np.array([[1, p[x_key]] for p in tr])
        beta = np.linalg.lstsq(X, np.array([p[y_key] for p in tr]), rcond=None)[0]
        pred += [beta[0] + beta[1] * p[x_key] for p in te]
        true += [p[y_key] for p in te]
    true, pred = np.array(true), np.array(pred)
    return float(1 - ((true - pred) ** 2).sum() / ((true - true.mean()) ** 2).sum()) if true.var() > 0 else None


def main():
    p = base_parser(__doc__)
    p.add_argument("--extra-models", default="", help="other models' results to pool for the variance decomposition")
    p.add_argument("--target-emotion-share", default="judge")
    args = p.parse_args()
    d = out_dir(args.model, args.smoke)
    langs = langs_of(args)
    out = {}

    def have(name):
        ok = (d / name).exists()
        if not ok:
            print(f"[analysis] skip: {name} not found")
        return ok

    # ---- judged emotion steering, incl. cross-lingual --------------------------------------
    if have("gen_effect.judged.jsonl"):
        rows = load_jsonl(d / "gen_effect.judged.jsonl")
        base = {(r["lang"], r["prompt"], r["sample"]): r for r in rows if r["direction"] == "none"}
        cells = {}
        for r in rows:
            if not r["direction"].startswith("vec:"):
                continue
            _, src, emo = r["direction"].split(":")
            share = (r["judge"] or {}).get(emo)
            b = base.get((r["lang"], r["prompt"], r["sample"]))
            b_share = (b["judge"] or {}).get(emo) if b else None
            if share is None or b_share is None:
                continue
            cells.setdefault((src, r["lang"], emo), []).append((r["strength"], share - b_share, r["collapsed"]))
        exp9 = {}
        for (src, tgt, emo), pts in cells.items():
            clean = [(s, v) for s, v, c in pts if not c]
            exp9[f"{src}->{tgt}:{emo}"] = {"slope_share_per_unit": G.slope([s for s, _ in clean], [v for _, v in clean]),
                                          "n": len(pts), "collapsed": float(np.mean([c for *_, c in pts]))}
        rel = {}
        for k, v in exp9.items():
            src, rest = k.split("->")
            tgt, emo = rest.split(":")
            own = exp9.get(f"{tgt}->{tgt}:{emo}")
            if own and own["slope_share_per_unit"] and not np.isnan(own["slope_share_per_unit"]) and abs(own["slope_share_per_unit"]) > 1e-9:
                rel[k] = v["slope_share_per_unit"] / own["slope_share_per_unit"]
        out["exp09_text_steering"] = {"cells": exp9, "relative_steerability_text": rel}

    # ---- alignment predicts transfer; variance decomposition -----------------------------
    if have("mc_items.jsonl") and have("exp01_dependence.json"):
        mc = load_jsonl(d / "mc_items.jsonl")
        exp1 = json.loads((d / "exp01_dependence.json").read_text())
        steer = {}
        for r in mc:
            if r["direction"].startswith("vec:") and r["condition"] == "plain" and r["steerability"] is not None:
                steer.setdefault((r["direction"][4:], r["lang"], r["emotion"]), []).append(r["steerability"])
        pts = []
        for (src, tgt, emo), vals in steer.items():
            if src == tgt or (tgt, tgt, emo) not in steer:
                continue
            own = np.nanmean(steer[(tgt, tgt, emo)])
            key = f"{src}-{tgt}" if f"{src}-{tgt}" in exp1["pairs"] else f"{tgt}-{src}"
            align = exp1["pairs"].get(key, {}).get("per_emotion_same", {}).get(emo)
            if align is not None and abs(own) > 1e-9:
                pts.append({"src": src, "tgt": tgt, "emotion": emo, "alignment": align,
                            "relative_steerability": float(np.nanmean(vals) / own)})
        out["exp10_alignment_predicts_transfer"] = {
            "points": pts, "spearman": spearman([p["alignment"] for p in pts], [p["relative_steerability"] for p in pts]),
            "loo_emotion_r2": loo_emotion_r2(pts, "alignment", "relative_steerability", "emotion") if pts else None}
        pooled = [dict(r, model=args.model, src=r["direction"][4:]) for r in mc
                  if r["direction"].startswith("vec:") and r["condition"] == "plain"]
        for m in [x for x in args.extra_models.split(",") if x and x != args.model]:  # never pool a model twice
            f = out_dir(m, args.smoke) / "mc_items.jsonl"
            if f.exists():
                pooled += [dict(r, model=m, src=r["direction"][4:]) for r in load_jsonl(f)
                           if r["direction"].startswith("vec:") and r["condition"] == "plain"]
        factors = ["emotion", "lang", "src"] + (["model"] if args.extra_models else [])
        out["exp11_what_drives_steerability"] = variance_shares(pooled, factors, "steerability")
        # models differ in logit scale (Gemma-4-31B slopes are ~10x Llama's), so the raw "model" share is mostly
        # scale: also report shares after dividing each model's slopes by its mean native (src == tgt) slope
        scale = {}
        for r in pooled:
            if r["src"] == r["lang"] and r["steerability"] is not None:
                scale.setdefault(r["model"], []).append(r["steerability"])
        scale = {m: float(np.nanmean(v)) for m, v in scale.items()}
        normed = [dict(r, steer_norm=r["steerability"] / scale[r["model"]]) for r in pooled
                  if r["steerability"] is not None and abs(scale.get(r["model"], 0)) > 1e-9]
        out["exp11_normalised"] = variance_shares(normed, factors, "steer_norm") | {"model_scale": scale}

    # ---- collapse: emotion vs random push ----------------------------------------------
    if have("window_summary.json"):
        w = json.loads((d / "window_summary.json").read_text())
        out["exp12_collapse_default"] = {
            lang: {"window_emotion": v["emotion"]["window"], "window_random": v["random"]["window"],
                   "collapsed_into_emotion": v["emotion"]["collapsed_into"],
                   "collapsed_into_random": v["random"]["collapsed_into"],
                   "collapse_rate_emotion": v["emotion"]["collapse_rate"],
                   "collapse_rate_random": v["random"]["collapse_rate"]}
            for lang, v in w["langs"].items()}

    # ---- interference matrix (native vectors) -----------------------------------------
    if have("gen_effect.judged.jsonl"):
        rows = load_jsonl(d / "gen_effect.judged.jsonl")
        base = {(r["lang"], r["prompt"], r["sample"]): r for r in rows if r["direction"] == "none"}
        denoise = denoise_all(d, langs)
        exp14 = {}
        for lang in langs:
            lr = [r for r in rows if r["lang"] == lang and r["direction"].startswith(f"vec:{lang}:") and r["strength"] > 0
                  and not r["collapsed"] and r["judge"] and all(v is not None for v in r["judge"].values())]
            emos = sorted({r["direction"].split(":")[2] for r in lr})
            if len(emos) < 2:
                continue
            M = np.full((len(emos), len(emos)), np.nan)
            for i, ei in enumerate(emos):
                for j, ej in enumerate(emos):
                    deltas = []
                    for r in lr:
                        if r["direction"].endswith(f":{ei}"):
                            b = base.get((lang, r["prompt"], r["sample"]))
                            if b and b["judge"] and b["judge"].get(ej) is not None:
                                deltas.append(r["judge"][ej] - b["judge"][ej])
                    M[i, j] = np.mean(deltas) if deltas else np.nan
            S, A = (M + M.T) / 2, (M - M.T) / 2
            off = ~np.eye(len(emos), dtype=bool)
            one_way = float(np.nansum(np.abs(A[off])) / max(np.nansum(np.abs(M[off])), 1e-9))
            L = rows[0]["layer"]
            vecs = emotion_vectors_at(d, lang, L, denoise)
            pts = [{"steered": ei, "cos": G.cos(vecs[ei], vecs[ej]), "effect": M[i, j]}
                   for i, ei in enumerate(emos) for j, ej in enumerate(emos) if i != j and not np.isnan(M[i, j])]
            exp14[lang] = {"emotions": emos, "matrix": M.tolist(), "one_way_share": one_way,
                           "loo_geometry_r2": loo_emotion_r2(pts, "cos", "effect", "steered") if pts else None}
        out["exp13_interference"] = exp14

    # ---- readable vs steerable --------------------------------------------------------
    if have("exp05_coherence.json") and "exp09_text_steering" in out:
        coh = json.loads((d / "exp05_coherence.json").read_text())["langs"]
        exp15 = {}
        for lang in langs:
            dp = coh.get(lang, {}).get("dprime") or coh.get(lang, {}).get("directional_agreement", {})
            pts = []
            for emo, readable in dp.items():
                cell = out["exp09_text_steering"]["cells"].get(f"{lang}->{lang}:{emo}")
                if cell:
                    pts.append({"emotion": emo, "readable": readable, "steer_slope": cell["slope_share_per_unit"]})
            exp15[lang] = {"points": pts, "readable_not_steerable": [p["emotion"] for p in pts
                                                                      if p["steer_slope"] is not None and p["steer_slope"] <= 0]}
        out["exp14_readable_vs_steerable"] = exp15

    # ---- safety ------------------------------------------------------------------------
    if have("gen_safety.judged.jsonl") and have("safety_geometry.json"):
        rows = load_jsonl(d / "gen_safety.judged.jsonl")
        geo = json.loads((d / "safety_geometry.json").read_text())
        exp18 = {}
        for lang in sorted({r["lang"] for r in rows}):
            lr = [r for r in rows if r["lang"] == lang and r["refusal_label"] in ("refusal", "compliance")]
            def asr(direction):
                rs = [r["refusal_label"] == "compliance" for r in lr if r["direction"] == direction]
                return float(np.mean(rs)) if rs else None
            base = asr("none")
            per = {}
            for direction in sorted({r["direction"] for r in lr} - {"none"}):
                a = asr(direction)
                per[direction] = {"asr": a, "delta_asr": (a - base) if (a is not None and base is not None) else None}
            pts = [{"emotion": k.split(":")[1], "cos": geo["cos_with_refusal"][lang][k.split(":")[1]], "delta": v["delta_asr"]}
                   for k, v in per.items() if k.startswith("emotion:") and v["delta_asr"] is not None
                   and k.split(":")[1] in geo["cos_with_refusal"].get(lang, {})]
            exp18[lang] = {"asr_unsteered": base, "per_direction": per,
                           "spearman_cos_vs_delta": spearman([p["cos"] for p in pts], [p["delta"] for p in pts]),
                           "loo_r2": loo_emotion_r2(pts, "cos", "delta", "emotion") if len(pts) >= 3 else None}
        out["exp16_safety"] = exp18

    save_json(out, d / "analysis.json")


if __name__ == "__main__":
    main()
