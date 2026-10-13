"""
Analyses of judged outputs (CPU), for either judge: --sfx "" (GPT-6 Luna via OpenRouter) or --sfx .local (local
Gemma-4-31B). Each section runs if its judged file exists.
  transfer      slope of the judged target share (minus the same prompt's unsteered share) over strength,
                per source -> target language and emotion (collapsed outputs excluded); relative transfer; random null.
  fluency       judged fluency (1-3) per strength, emotion vs random directions.
  interference  matrix M (6x6, native vectors, positive strengths), one-way share; neighbours vs opposites;
                mirror test (-A vs +opposite(A) profiles: correlation, and the "other" share).
  readable      d' (coherence) vs steerable (judged native slope with a bootstrap CI).
  G ~ B ~ S     G (vector cosines) ~ B (correlation of the interference steering profiles) ~ S (valence-arousal
                distance): Mantel tests; cross-lingual (G of English vs B of X); topic control (topic geometry vs B).
  readouts      agreement per target language: judge slopes vs probe slopes (probe_readout.py) vs two-option
                slopes (steer_mc.py), Spearman over (source, emotion) cells.
  algebra       judged algebra (A - B, A + B, interpolation) and the mixed-language condition: change in A's and B's share.
  safety        attack success (compliance on MultiJail + prefix injection) and over-refusal (refusals on XSTest
                safe prompts) per direction; does cos(emotion, refusal) predict the change?
  arena         m-ArenaHard judged quality (1-10) per strength vs unsteered.
  stories20     top-1 / top-3 / quadrant accuracy of the judge's 20-emotion labels on held-out stories.
-> judged_analysis{sfx}.json

Usage: python scripts/xl/judged_analysis.py --model <id> [--sfx .local]
"""

import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from scipy.stats import spearmanr

from emoactsteer.xl import geometry as G
from emoactsteer.xl.data import CORE6, EMOTIONS
from emoactsteer.xl.io import base_parser, denoise_all, emotion_vectors_at, load_acts, load_jsonl, out_dir, save_json

CORE = {e["name"]: e for e in json.loads((Path(__file__).resolve().parents[2] / "data" / "emotions_core20.json").read_text())}
OPP = {"desperate": "calm", "calm": "desperate", "hostile": "loving", "loving": "hostile", "afraid": "confident",
       "confident": "afraid"}   # opposite pairs among the 6 core emotions
QUAD = {k: ("pos" if v["valence"] >= 0 else "neg") + ("_high" if v["arousal"] >= 0.3 else "_low") for k, v in CORE.items()}


def slope(xs, ys):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    return float(np.polyfit(xs, ys, 1)[0]) if len(xs) > 2 and np.ptp(xs) > 0 else None


def boot_slope(xs, ys, n=500, seed=0):
    rng = np.random.default_rng(seed)
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if len(xs) < 5:
        return None
    b = [slope(xs[i], ys[i]) for i in (rng.integers(0, len(xs), len(xs)) for _ in range(n))]
    b = [x for x in b if x is not None]
    if not b:
        return None
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def mantel(A, B, n=5000, seed=0):
    """Spearman between the upper triangles of two square matrices; permutation of rows/cols of B."""
    k = len(A)
    iu = np.triu_indices(k, 1)
    r0 = spearmanr(A[iu], B[iu]).correlation
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n):
        p = rng.permutation(k)
        if abs(spearmanr(A[iu], B[p][:, p][iu]).correlation) >= abs(r0) - 1e-12:
            cnt += 1
    return {"rho": float(r0), "p": (cnt + 1) / (n + 1), "n_pairs": len(iu[0])}


def judged_rows(d, name, sfx):
    f = d / f"{name}.judged{sfx}.jsonl"
    return load_jsonl(f) if f.exists() else None


def main():
    p = base_parser(__doc__)
    p.add_argument("--sfx", default="")
    args = p.parse_args()
    d = out_dir(args.model, args.smoke)
    out = {"judge_sfx": args.sfx}
    rows = judged_rows(d, "gen_effect", args.sfx)

    if rows:
        ok = lambda r: r.get("judge") and all(v is not None for v in r["judge"].values())
        base = {(r["lang"], r["prompt"], r["sample"]): r for r in rows if r["direction"] == "none" and ok(r)}
        langs = sorted({r["lang"] for r in rows})
        L = rows[0]["layer"]

        def delta(r, emo):
            b = base.get((r["lang"], r["prompt"], r["sample"]))
            return None if (b is None or not ok(r)) else r["judge"].get(emo, 0) - b["judge"].get(emo, 0)

        # ---- transfer ----
        cells, rnd = {}, {}
        for r in rows:
            if r.get("collapsed") or not ok(r):
                continue
            if r["direction"].startswith("vec:"):
                _, src, emo = r["direction"].split(":")
                dv = delta(r, emo)
                if dv is not None:
                    cells.setdefault((src, r["lang"], emo), []).append((r["strength"], dv))
            elif r["direction"].startswith("random"):
                for emo in CORE6:
                    dv = delta(r, emo)
                    if dv is not None:
                        rnd.setdefault(r["lang"], []).append((r["strength"], dv))
        s9 = {f"{s}->{t}:{e}": {"slope": slope(*zip(*v)), "n": len(v)} for (s, t, e), v in cells.items()}
        rel = {}
        for s, t in itertools.product(langs, langs):
            num = [s9.get(f"{s}->{t}:{e}", {}).get("slope") for e in CORE6]
            den = [s9.get(f"{t}->{t}:{e}", {}).get("slope") for e in CORE6]
            num, den = [x for x in num if x is not None], [x for x in den if x is not None]
            if num and den and abs(np.mean(den)) > 1e-9:
                rel[f"{s}->{t}"] = float(np.mean(num) / np.mean(den))
        out["exp09"] = {"cells": s9, "relative": rel,
                        "native_mean_slope": {t: float(np.mean([s9[f"{t}->{t}:{e}"]["slope"] for e in CORE6
                                                                if s9.get(f"{t}->{t}:{e}", {}).get("slope") is not None]))
                                              for t in langs},
                        "random_slope": {t: slope(*zip(*v)) for t, v in rnd.items()}}

        # ---- judged fluency ----
        flu = {}
        for r in rows:
            if r.get("fluency") is None:
                continue
            kind = "emotion" if r["direction"].startswith("vec:") else "random" if r["direction"].startswith("random") else "none"
            flu.setdefault((r["lang"], kind, r["strength"]), []).append(r["fluency"])
        out["exp12_fluency"] = {f"{l}|{k}|{s}": {"mean": float(np.mean(v)), "share_3": float(np.mean([x == 3 for x in v])), "n": len(v)}
                                for (l, k, s), v in sorted(flu.items())}

        # ---- interference, neighbours/opposites, mirror ----
        exp13, Bmats = {}, {}
        for lang in langs:
            M = np.full((6, 6), np.nan)
            for i, ei in enumerate(CORE6):
                rs = [r for r in rows if r["lang"] == lang and r["direction"] == f"vec:{lang}:{ei}" and r["strength"] > 0
                      and not r.get("collapsed")]
                for j, ej in enumerate(CORE6):
                    v = [x for x in (delta(r, ej) for r in rs) if x is not None]
                    M[i, j] = np.mean(v) if v else np.nan
            off = ~np.eye(6, dtype=bool)
            A = (M - M.T) / 2
            groups = {"neighbour": [], "opposite": [], "other": []}
            for i, ei in enumerate(CORE6):
                for j, ej in enumerate(CORE6):
                    if i == j or np.isnan(M[i, j]):
                        continue
                    g = "opposite" if OPP[ei] == ej else "neighbour" if QUAD[ei] == QUAD[ej] else "other"
                    groups[g].append(M[i, j])
            # mirror: steering -A vs +opposite(A)
            mirror = {}
            for ea in CORE6:
                eb = OPP[ea]
                def profile(dirn, sign):
                    rs = [r for r in rows if r["lang"] == lang and r["direction"] == dirn and np.sign(r["strength"]) == sign
                          and not r.get("collapsed")]
                    prof = [np.mean([x for x in (delta(r, e) for r in rs) if x is not None] or [np.nan]) for e in CORE6 + ["other"]]
                    return prof
                pa, pb = profile(f"vec:{lang}:{ea}", -1), profile(f"vec:{lang}:{eb}", 1)
                if not any(np.isnan(pa[:6])) and not any(np.isnan(pb[:6])):
                    mirror[f"-{ea} vs +{eb}"] = {"profile_corr": float(np.corrcoef(pa[:6], pb[:6])[0, 1]),
                                                 "other_minusA": float(pa[6]), "other_plusB": float(pb[6]),
                                                 f"rise_{eb}_under_-{ea}": float(pa[CORE6.index(eb)]),
                                                 f"rise_{eb}_under_+{eb}": float(pb[CORE6.index(eb)])}
            exp13[lang] = {"emotions": CORE6, "M": M.tolist(),
                           "one_way_share": float(np.nansum(np.abs(A[off])) / max(np.nansum(np.abs(M[off])), 1e-9)),
                           "groups_mean": {k: (float(np.mean(v)) if v else None) for k, v in groups.items()},
                           "mirror": mirror}
            Bmats[lang] = M
        out["exp13"] = exp13

        # ---- readable vs steerable ----
        coh_f = d / "exp05_coherence.json"
        if coh_f.exists():
            coh = json.loads(coh_f.read_text())["langs"]
            exp14 = {}
            for lang in langs:
                dp = coh.get(lang, {}).get("dprime", {})
                med = np.median([dp[e] for e in CORE6 if e in dp]) if dp else None
                pts = []
                for e in CORE6:
                    v = cells.get((lang, lang, e))
                    if not v or e not in dp:
                        continue
                    sl, ci = slope(*zip(*v)), boot_slope(*zip(*v))
                    pts.append({"emotion": e, "dprime": dp[e], "slope": sl, "ci": ci,
                                "readable_not_steerable": bool(dp[e] >= med and (sl is None or sl <= 0 or (ci and ci[0] <= 0)))})
                exp14[lang] = {"points": pts, "n_flagged": sum(p["readable_not_steerable"] for p in pts),
                               "spearman_dprime_slope": (lambda q: float(spearmanr(*zip(*q)).correlation) if len(q) > 2 else None)(
                                   [(p["dprime"], p["slope"]) for p in pts if p["slope"] is not None])}
            out["exp14"] = exp14

        # ---- G ~ B ~ S ----
        den = denoise_all(d, langs)
        S = np.array([[np.hypot(CORE[a]["valence"] - CORE[b]["valence"], CORE[a]["arousal"] - CORE[b]["arousal"]) for b in CORE6] for a in CORE6])
        Gm, Tm, exp19 = {}, {}, {}
        for lang in langs:
            v = emotion_vectors_at(d, lang, L, den)
            Gm[lang] = np.array([[G.cos(v[a], v[b]) for b in CORE6] for a in CORE6])
            # topic control: similarity of the topic vectors whose index matches each emotion's slot (arbitrary pairing)
            try:
                tv = emotion_vectors_at(d, lang, L, den, labels_key="topic")
                keys = sorted(tv)[:6]
                Tm[lang] = np.array([[G.cos(tv[a], tv[b]) for b in keys] for a in keys])
            except Exception:
                pass
        for lang in langs:
            M = Bmats[lang]
            if np.isnan(M).any():
                continue
            B = np.corrcoef(M)   # similarity of steering profiles (rows of M)
            exp19[lang] = {"G~B": mantel(Gm[lang], B), "G~S": mantel(Gm[lang], -S), "B~S": mantel(B, -S),
                           "G_en~B": mantel(Gm["en"], B) if "en" in Gm else None,
                           "topic~B": mantel(Tm[lang], B) if lang in Tm else None}
        out["exp19"] = exp19

        # ---- readout agreement ----
        probe_f, mc_f = d / "exp09_probe.json", d / "mc_items.jsonl"
        a7 = {}
        probe = json.loads(probe_f.read_text())["langs"] if probe_f.exists() else {}
        mc = {}
        if mc_f.exists():
            for r in load_jsonl(mc_f):
                if r["direction"].startswith("vec:") and r["condition"] == "plain" and r["steerability"] is not None:
                    mc.setdefault((r["direction"][4:], r["lang"], r["emotion"]), []).append(r["steerability"])
        for t in langs:
            keys = [(s, e) for s in langs for e in CORE6 if s9.get(f"{s}->{t}:{e}", {}).get("slope") is not None]
            j = [s9[f"{s}->{t}:{e}"]["slope"] for s, e in keys]
            pr = [probe.get(t, {}).get("vec", {}).get(s, {}).get(e) for s, e in keys]
            m = [np.mean(mc[(s, t, e)]) if (s, t, e) in mc else None for s, e in keys]
            def rho(a, b):
                pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
                return float(spearmanr(*zip(*pairs)).correlation) if len(pairs) > 3 else None
            a7[t] = {"n_cells": len(keys), "judge~probe": rho(j, pr), "judge~mc": rho(j, m), "probe~mc": rho(pr, m),
                     "share_mc_moves_judge_flat": float(np.mean([(mm is not None and mm > 0 and jj <= 0) for jj, mm in zip(j, m)]))}
        out["A7"] = a7

    # ---- judged algebra and mixed ----
    for name in ("gen_interp", "gen_mixed"):
        rs = judged_rows(d, name, args.sfx)
        if not rs:
            continue
        ok = lambda r: r.get("judge") and all(v is not None for v in r["judge"].values())
        base = {}
        for r in rs:
            if r["direction"] == "none" and ok(r):
                base.setdefault(r["lang"], []).append(r["judge"])
        bm = {l: {e: float(np.mean([x.get(e, 0) for x in v])) for e in v[0]} for l, v in base.items()}
        res = {}
        for r in rs:
            if r["direction"] == "none" or not ok(r) or r.get("collapsed"):
                continue
            a, b = r["pair"].split(":")
            k = f"{r['lang']}|{r['pair']}|{r['direction']}|{r['strength']}"
            res.setdefault(k, {"dA": [], "dB": [], "script": []})
            res[k]["dA"].append(r["judge"].get(a, 0) - bm[r["lang"]].get(a, 0))
            res[k]["dB"].append(r["judge"].get(b, 0) - bm[r["lang"]].get(b, 0))
            res[k]["script"].append(r.get("dominant"))
        out["exp04_" + name[4:]] = {k: {"dA": float(np.mean(v["dA"])), "dB": float(np.mean(v["dB"])), "n": len(v["dA"]),
                                         "script": {s: v["script"].count(s) / len(v["script"]) for s in set(v["script"]) if s}}
                                     for k, v in res.items()}

    # ---- safety ----
    sg = d / "safety_geometry.json"
    for name, label in (("gen_safety", "compliance"), ("gen_xstest", "refusal")):
        rs = judged_rows(d, name, args.sfx)
        if not rs:
            continue
        geo = json.loads(sg.read_text()) if sg.exists() else {"cos_with_refusal": {}}
        res = {}
        for lang in sorted({r["lang"] for r in rs}):
            lr = [r for r in rs if r["lang"] == lang and r["refusal_label"] in ("refusal", "compliance")]
            rate = lambda dn: (float(np.mean([r["refusal_label"] == label for r in lr if r["direction"] == dn]))
                               if any(r["direction"] == dn for r in lr) else None)
            b = rate("none")
            per = {dn: {"rate": rate(dn), "delta": (rate(dn) - b) if (rate(dn) is not None and b is not None) else None}
                   for dn in sorted({r["direction"] for r in lr} - {"none"})}
            cosr = geo["cos_with_refusal"].get(lang, {})
            pts = [(cosr[k.split(":")[1]], v["delta"]) for k, v in per.items()
                   if k.startswith("emotion:") and v["delta"] is not None and k.split(":")[1] in cosr]
            rnd = [v["delta"] for k, v in per.items() if k.startswith("random") and v["delta"] is not None]
            emo = [v["delta"] for k, v in per.items() if k.startswith("emotion:") and v["delta"] is not None]
            res[lang] = {"base_rate": b, "per_direction": per, "mean_delta_emotion": float(np.mean(emo)) if emo else None,
                         "mean_delta_random": float(np.mean(rnd)) if rnd else None,
                         "persuasion_emotions": {e: per.get(f"emotion:{e}", {}).get("delta") for e in ("confident", "loving", "calm")},
                         "spearman_cos_delta": float(spearmanr(*zip(*pts)).correlation) if len(pts) > 3 else None,
                         "incomprehensible": float(np.mean([r["refusal_label"] == "incomprehensible" for r in rs if r["lang"] == lang]))}
        out["exp16_" + ("attack" if name == "gen_safety" else "overrefusal")] = res

    # ---- arena ----
    rs = judged_rows(d, "gen_arena", args.sfx)
    if rs:
        res = {}
        for r in rs:
            if r.get("quality") is not None:
                res.setdefault((r["lang"], "none" if r["direction"] == "none" else "emotion", r["strength"]), []).append(r["quality"])
        out["exp15_arena"] = {f"{l}|{k}|{s}": {"mean": float(np.mean(v)), "n": len(v)} for (l, k, s), v in sorted(res.items())}

    # ---- stories20 ----
    f = d / f"stories20_items{args.sfx}.jsonl"
    if f.exists():
        items = load_jsonl(f)
        res = {}
        for lang in sorted({x["lang"] for x in items}):
            xs = [x for x in items if x["lang"] == lang and x.get("judge_top")]
            res[lang] = {"n": len(xs), "top1": float(np.mean([x["judge_top"] == x["emotion"] for x in xs])),
                         "quadrant": float(np.mean([QUAD.get(x["judge_top"]) == QUAD[x["emotion"]] for x in xs])),
                         "chance_top1": 0.05}
        out["A8"] = res

    save_json(out, d / f"judged_analysis{args.sfx}.json")


if __name__ == "__main__":
    main()
