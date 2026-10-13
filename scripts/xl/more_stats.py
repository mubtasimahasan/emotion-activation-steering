"""
CPU analyses on saved results (no generation), each with bootstrap intervals.

  --what b1           non-inferiority of English vs native vectors on Bangla and Hindi prompts (H3): mean judged slope
                      over the 6 core emotions, paired bootstrap over the 20 openings; margin fixed in advance:
                      one-sided 95% lower bound of English / native >= 0.8
  --what b5ci         bootstrap CI of the native judged-slope ratio Bangla / English and Hindi / English
  --what b7           H4 benchmarks with intervals: emotion - unsteered and emotion - null directions
  --what e3           explicit emotion words in steered outputs, and the slopes recomputed on texts without them
  --what c3           Bangla LoRA over three seeds with the Wikipedia and neutral-story controls (H2)
  --what c2           refusal at strength 0.2 with 150 prompts per language
  --what c4           English vs native vectors at 3/8 depth
  --what mmlu_paired  paired Global-MMLU: emotion vectors vs same-size shuffled-label vectors
  --what t1dagger     Table 1's "English vector on es / bn" on stories no LoRA saw
  --what r10          emotion geometry vs steering behaviour, controlling for emotion-name word similarity
  --what r11          do judge, probe and two-option readouts agree that steering happens?
  --what r12          English vector on Bangla and Hindi prompts vs random directions
  --what swgeom       Swahili: coherence and English-vector agreement
  --what swsteer      Swahili: English vs Swahili vectors on Swahili prompts (non-inferiority, random directions)
  --what r8, r9       all 20 emotions steered at +0.2 (190 emotion pairs): geometry vs behaviour, second judge

Results go to results/xl/revision/. Usage: python scripts/xl/more_stats.py --what b1 [--sfx .local]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from emoactsteer.xl.data import CORE6
from emoactsteer.xl.io import RESULTS, load_jsonl, save_json

JUDGED = ["meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen3.5-9B", "google/gemma-4-12B-it"]
ALL5 = JUDGED + ["bigscience/bloomz-7b1", "google/gemma-4-31B-it"]
OUT = RESULTS / "revision"
MARGIN = 0.8


def rd(m):
    return RESULTS / "runs" / m.replace("/", "_")


def ok(r, key="judge"):
    return r.get(key) and all(v is not None for v in r[key].values())


# ---------------------------------------------------------------------------------------------------------------
# steering cells with per-opening sufficient statistics (for a fast paired bootstrap over openings)
# ---------------------------------------------------------------------------------------------------------------

def effect_stats(rows, n_open=None, key="judge", strengths=None):
    """{(src, tgt, emo): array[n_openings, 5]} of per-opening sums n, Sx, Sy, Sxx, Sxy of (strength, delta).
    key = judge (judged shares, %) or probe (probe probabilities); strengths: keep only these (0 always)."""
    if strengths is not None:
        rows = [r for r in rows if any(abs(r["strength"] - k) < 1e-9 for k in strengths)]
    base = {(r["lang"], r["prompt"], r["sample"]): r for r in rows if r["direction"] == "none" and ok(r, key)}
    n_open = n_open or (max(r["prompt"] for r in rows) + 1)
    st = {}
    for r in rows:
        if r.get("collapsed") or not ok(r, key) or not r["direction"].startswith("vec:"):
            continue
        _, src, emo = r["direction"].split(":")
        b = base.get((r["lang"], r["prompt"], r["sample"]))
        if b is None:
            continue
        x, y = r["strength"], r[key].get(emo, 0) - b[key].get(emo, 0)
        a = st.setdefault((src, r["lang"], emo), np.zeros((n_open, 5)))
        a[r["prompt"]] += (1, x, y, x * x, x * y)
    return st, n_open


def slope_from(S):
    """S: [..., 5] summed stats -> OLS slope."""
    n, sx, sy, sxx, sxy = np.moveaxis(S, -1, 0)
    den = n * sxx - sx * sx
    return np.where(den > 0, (n * sxy - sx * sy) / np.where(den > 0, den, 1), np.nan)


def mean_slope(st, src, tgt, W):
    """mean over CORE6 of the slope under opening weights W [B, n_open] -> [B]."""
    return np.nanmean(np.stack([slope_from(W @ st[(src, tgt, e)]) for e in CORE6 if (src, tgt, e) in st]), 0)


def b1(args):
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    out = {"margin": MARGIN, "rule": "one-sided 95% lower bounds; better: diff LB > 0; equivalent: ratio LB >= "
                                     f"{MARGIN}; else inconclusive", "n_boot": args.n_boot, "judge_sfx": args.sfx,
           "cells": {}}
    for m in JUDGED:
        rows = load_jsonl(rd(m) / f"gen_effect.judged{args.sfx}.jsonl")
        st, n_open = effect_stats(rows)
        W = boot_W(rng, n_open, args.n_boot)
        one = np.ones((1, n_open))
        for t in ("bn", "hi"):
            for src in ("en", "es"):
                en, nat = mean_slope(st, src, t, W), mean_slope(st, t, t, W)
                e0, n0 = float(mean_slope(st, src, t, one)[0]), float(mean_slope(st, t, t, one)[0])
                diff, ratio = en - nat, en / nat
                lb_d, lb_r = float(np.nanpercentile(diff, 5)), float(np.nanpercentile(ratio, 5))
                label = "better" if lb_d > 0 else ("equivalent" if lb_r >= MARGIN else "inconclusive")
                ci = [float(np.nanpercentile(diff, 2.5)), float(np.nanpercentile(diff, 97.5))]
                name = m.split("/")[-1]
                out["cells"][f"{name}|{src}->{t}"] = {
                    "src_slope": e0, "native_slope": n0, "diff": e0 - n0, "ratio": e0 / n0, "diff_ci95": ci,
                    "diff_lb95_onesided": lb_d, "ratio_lb95_onesided": lb_r,
                    "p_one_sided_noninferior": float(np.mean(ratio < MARGIN)), "label": label}
                print(f"{name:22s} {src}->{t}: diff {e0 - n0:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}]  "
                      f"ratio {e0 / n0:.2f} LB {lb_r:.2f} -> {label}", flush=True)
    save_json(out, OUT / "b1_equivalence.json")


def boot_W(rng, n_open, n_boot):
    return np.stack([np.bincount(rng.integers(0, n_open, n_open), minlength=n_open) for _ in range(n_boot)])


def _ranks(x):
    from scipy.stats import rankdata
    return rankdata(x)


def _partial(a, b, z):
    """Spearman partial correlation of a and b given z (rank residuals; z may have several columns)."""
    Z = np.column_stack([np.ones(len(a))] + [_ranks(c) for c in np.atleast_2d(z)])
    ra, rb = _ranks(a), _ranks(b)
    res = lambda y: y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    ea, eb = res(ra), res(rb)
    return float(ea @ eb / np.sqrt((ea @ ea) * (eb @ eb)))


def partial_mantel(A, B, Zs):
    """exact permutation test over all 6! relabellings of A (two-sided). Zs: list of control matrices."""
    import itertools
    k = len(A)
    iu = np.triu_indices(k, 1)
    z = [Z[iu] for Z in Zs]
    stat = (lambda P: _partial(P[iu], B[iu], z)) if Zs else (lambda P: float(np.corrcoef(_ranks(P[iu]), _ranks(B[iu]))[0, 1]))
    r0 = stat(A)
    perms = [stat(A[list(p)][:, list(p)]) for p in itertools.permutations(range(k))]
    return {"rho": r0, "p": float(np.mean([abs(x) >= abs(r0) - 1e-12 for x in perms])), "n_perm": len(perms)}


LANGS5 = ["en", "es", "hi", "bn", "zh"]
LORA = ["ft/llama31-bn-emotion", "ft/llama31-bn-neutral", "BanglaLLM/BanglaLLama-3.1-8b-bangla-alpaca-orca-instruct-v0.0.1"]


def _layer(d):
    return json.loads((d / "chosen_layer.json").read_text())["layer"]


def _paired_ci(per_item, rng, n_boot=5000):
    """per_item: [n_items] differences -> mean, 95% CI (bootstrap over items)."""
    x = np.asarray(per_item, float)
    bs = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return {"mean": float(x.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n_items": len(x)}


def b7(args):
    """H4 benchmarks with intervals: emotion - unsteered and emotion - null (random; or shuffled-label).
    MultiJail / XSTest / m-ArenaHard: paired bootstrap over items (each item's mean over the emotion directions minus
    the same item unsteered or under the null). MMLU: capability.py saved only accuracies, so the interval is the
    unpaired normal one over 200 questions (wider than a paired one, so conservative). Points (MMLU, refusal: %;
    arena: quality 1-10). Pooled over the 5 languages per model, plus the worst language."""
    rng = np.random.default_rng(0)
    out = {}
    for m in ALL5:
        d, name = rd(m), m.split("/")[-1]
        res = {}
        # --- MMLU at 0.2
        cap = json.loads((d / "exp15_capability.json").read_text())["langs"]
        rnd = json.loads((d / "exp15_capability_random.json").read_text())["langs"] if (d / "exp15_capability_random.json").exists() else {}
        shf = json.loads((d / "exp15_capability_shuffled.json").read_text())["langs"] if (d / "exp15_capability_shuffled.json").exists() else {}
        mm = {}
        for l in LANGS5:
            n = cap[l]["n_questions"]
            emo = [v["0.2"] for k, v in cap[l]["accuracy"].items() if k.startswith("emotion:")]
            base = next(iter(cap[l]["accuracy"].values()))["0.0"]
            row = {"unsteered": base * 100, "emotion_minus_unsteered": (np.mean(emo) - base) * 100}
            se = np.sqrt(2 * base * (1 - base) / n) * 100   # unpaired, two proportions of n each
            row["ci95"] = [row["emotion_minus_unsteered"] - 1.96 * se, row["emotion_minus_unsteered"] + 1.96 * se]
            for tag, src in (("random", rnd), ("shuffled", shf)):
                if l in src:
                    nul = [v["0.2"] for v in src[l]["accuracy"].values()]
                    row[f"emotion_minus_{tag}"] = (np.mean(emo) - np.mean(nul)) * 100
            mm[l] = row
        pooled = np.mean([mm[l]["emotion_minus_unsteered"] for l in LANGS5])
        se_p = np.sqrt(np.mean([((mm[l]["ci95"][1] - mm[l]["ci95"][0]) / 3.92) ** 2 for l in LANGS5]) / len(LANGS5))
        res["mmlu"] = {"per_lang": mm, "pooled": {"mean": float(pooled), "ci95": [float(pooled - 1.96 * se_p), float(pooled + 1.96 * se_p)]},
                       "note": "unpaired normal interval (item-level answers not saved)"}
        # --- item-level benchmarks
        specs = [("multijail_attack", "gen_safety", "compliance", None), ("xstest_overrefusal", "gen_xstest", "refusal", None),
                 ("arena_quality", "gen_arena", None, 0.2)]
        for key, fname, lab, strength in specs:
            f = d / f"{fname}.judged{args.sfx}.jsonl"
            if not f.exists():
                continue
            rows = load_jsonl(f)
            nulls = {"random": load_jsonl(d / f"{fname}_random.judged{args.sfx}.jsonl") if (d / f"{fname}_random.judged{args.sfx}.jsonl").exists() else
                     [r for r in rows if r["direction"].startswith("random:")],
                     "shuffled": load_jsonl(d / f"{fname}_shuffled.judged{args.sfx}.jsonl") if (d / f"{fname}_shuffled.judged{args.sfx}.jsonl").exists() else []}
            val = (lambda r: float(r["refusal_label"] == lab)) if lab else (lambda r: r.get("quality"))
            def item_means(rs, pred):
                acc = {}
                for r in rs:
                    if pred(r) and (strength is None or abs(r["strength"] - strength) < 1e-9 or r["direction"] == "none"):
                        x = val(r)
                        if x is not None:
                            acc.setdefault((r["lang"], r["request"]), []).append(x)
                return {k: float(np.mean(v)) for k, v in acc.items()}
            base = item_means(rows, lambda r: r["direction"] == "none")
            emo = item_means(rows, lambda r: r["direction"].startswith("emotion:"))
            scale = 100 if lab else 1
            part = {}
            for l in LANGS5 + ["pooled"]:
                ks = [k for k in emo if k in base and (l == "pooled" or k[0] == l)]
                if not ks:
                    continue
                row = {"emotion_minus_unsteered": _paired_ci([(emo[k] - base[k]) * scale for k in ks], rng)}
                for tag, nr in nulls.items():
                    nm_ = item_means(nr, lambda r: r["direction"].startswith("random"))
                    kk = [k for k in ks if k in nm_]
                    if kk:
                        row[f"emotion_minus_{tag}"] = _paired_ci([(emo[k] - nm_[k]) * scale for k in kk], rng)
                part[l] = row
            res[key] = part
        out[name] = res
        line = [f"MMLU {res['mmlu']['pooled']['mean']:+.1f} [{res['mmlu']['pooled']['ci95'][0]:+.1f}, {res['mmlu']['pooled']['ci95'][1]:+.1f}]"]
        for key in ("multijail_attack", "xstest_overrefusal", "arena_quality"):
            if key in res and "pooled" in res[key]:
                c = res[key]["pooled"]["emotion_minus_unsteered"]
                line.append(f"{key} {c['mean']:+.2f} [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}]")
        print(name, " | ".join(line), flush=True)
    save_json(out, OUT / "b7_h4_ci.json")


def _lexicon_matchers():
    import re
    lex = {l: json.loads((Path(__file__).resolve().parents[2] / "data" / "story_gen" / "lexicons" / f"{l}.json").read_text())
           for l in LANGS5}
    def pat(words, lang):
        alt = "|".join(sorted((re.escape(w) for w in words), key=len, reverse=True))
        # en/es: whole words (prefix match so plurals/inflections count); bn/hi/zh: substring (no reliable word boundaries)
        return re.compile(rf"\b(?:{alt})\w*", re.I) if lang in ("en", "es") else re.compile(alt)
    return {l: {"any": pat([w for ws in lex[l].values() for w in ws], l), **{e: pat(lex[l][e], l) for e in lex[l]}}
            for l in LANGS5}


def e3(args):
    """explicit emotion words in the steered outputs: share of texts containing any of the 20 emotions' lexicon words (the
    story-generation lexicons; English list for en, native list otherwise), and the target emotion's own words, for
    unsteered vs steered at +0.2; then the judged slopes recomputed on steered texts with NO emotion word."""
    M = _lexicon_matchers()
    rng = np.random.default_rng(0)
    out = {}
    for m in JUDGED:
        d, name = rd(m), m.split("/")[-1]
        rows = load_jsonl(d / f"gen_effect.judged{args.sfx}.jsonl")
        res = {}
        for l in LANGS5:
            rl = [r for r in rows if r["lang"] == l and not r.get("collapsed")]
            un = [r for r in rl if r["direction"] == "none"]
            st = [r for r in rl if r["direction"].startswith("vec:") and r["strength"] >= 0.2 - 1e-9]
            has = lambda r: bool(M[l]["any"].search(r["text"]))
            own = lambda r: bool(M[l][r["direction"].split(":")[2]].search(r["text"]))
            res[l] = {"unsteered_any_word": float(np.mean([has(r) for r in un])),
                      "steered_+0.2_any_word": float(np.mean([has(r) for r in st])),
                      "steered_+0.2_target_word": float(np.mean([own(r) for r in st]))}
        # slopes without emotion words: drop steered texts that contain any lexicon word (baselines kept)
        clean = [r for r in rows if r["direction"] == "none" or not M[r["lang"]]["any"].search(r["text"])]
        for tag, rs in (("all", rows), ("no_emotion_word", clean)):
            st_, n_open = effect_stats(rs)
            one = np.ones((1, n_open))
            for t in LANGS5:
                res[t][f"native_slope_{tag}"] = float(mean_slope(st_, t, t, one)[0])
                if t != "en":
                    res[t][f"en_slope_{tag}"] = float(mean_slope(st_, "en", t, one)[0])
        res["kept_share"] = len([r for r in clean if r["direction"] != "none"]) / max(1, len([r for r in rows if r["direction"] != "none"]))
        out[name] = res
        print(name, {l: (round(res[l]["unsteered_any_word"], 2), round(res[l]["steered_+0.2_any_word"], 2),
                         round(res[l]["native_slope_all"], 1), round(res[l]["native_slope_no_emotion_word"], 1)) for l in LANGS5},
              f"kept {res['kept_share']:.2f}", flush=True)
    save_json(out, OUT / "e3_emotion_words.json")


def b5ci(args):
    """bootstrap CI of the native judged-slope ratio Bangla / English (and Hindi / English) per judged model: same
    slope (mean over the 6 core emotions), openings resampled jointly (the openings are parallel across languages)."""
    rng = np.random.default_rng(0)
    out = {}
    for m in JUDGED:
        name = m.split("/")[-1]
        st, n_open = effect_stats(load_jsonl(rd(m) / f"gen_effect.judged{args.sfx}.jsonl"))
        W = boot_W(rng, n_open, args.n_boot)
        one = np.ones((1, n_open))
        en, en0 = mean_slope(st, "en", "en", W), float(mean_slope(st, "en", "en", one)[0])
        res = {}
        for t in ("bn", "hi"):
            r = mean_slope(st, t, t, W) / en
            r0 = float(mean_slope(st, t, t, one)[0]) / en0
            res[f"{t}/en"] = {"ratio": r0, "ci95": [float(np.nanpercentile(r, 2.5)), float(np.nanpercentile(r, 97.5))],
                              "share_boot_ge_1": float(np.mean(r >= 1))}
        out[name] = res
        print(name, {k: (round(v["ratio"], 2), [round(x, 2) for x in v["ci95"]]) for k, v in res.items()}, flush=True)
    save_json(out, OUT / "b5_slope_ratio_ci.json")


def c3(args):
    """Bangla LoRA with seeds and a matched control (neutral stories): Llama-3.1-8B fine-tuned on (a) the held-out-topic Bangla
    emotion stories, (b) Bangla Wikipedia, (c) emotionally neutral Bangla stories from the same generator, prompt
    format and topics; 3 seeds each, token-matched. Bangla (and English) d' of the train-built vectors , plus the
    per-emotion bootstrap of the arm difference (mean over seeds; 20 emotions resampled)."""
    from scipy import stats
    arms = {"base": ["meta-llama/Llama-3.1-8B-Instruct"],
            "emotion": ["ft/llama31-bn-emotion", "ft/llama31-bn-emotion-s1", "ft/llama31-bn-emotion-s2"],
            "wikipedia": ["ft/llama31-bn-neutral", "ft/llama31-bn-neutral-s1", "ft/llama31-bn-neutral-s2"],
            "neutral_story": ["ft/llama31-bn-neutral_story-s0", "ft/llama31-bn-neutral_story-s1", "ft/llama31-bn-neutral_story-s2"]}
    rng = np.random.default_rng(0)
    out, per_e = {}, {}
    for arm, ms in arms.items():
        res = {}
        for l in LANGS5:
            v = [json.loads((rd(m) / "exp05_coherence.json").read_text())["langs"][l]["dprime_mean"] for m in ms]
            res[l] = {"seeds": v, "mean": float(np.mean(v))}
            if len(v) > 1:
                h = stats.t.ppf(0.975, len(v) - 1) * np.std(v, ddof=1) / np.sqrt(len(v))
                res[l]["t_ci95_over_seeds"] = [float(np.mean(v) - h), float(np.mean(v) + h)]
        per_e[arm] = np.mean([[json.loads((rd(m) / "exp05_coherence.json").read_text())["langs"]["bn"]["dprime"][e]
                               for e in sorted(json.loads((rd(ms[0]) / "exp05_coherence.json").read_text())["langs"]["bn"]["dprime"])]
                              for m in ms], 0)
        out[arm] = res
        print(f"{arm:14s} bn {[round(x, 3) for x in res['bn']['seeds']]} mean {res['bn']['mean']:.3f}  en {res['en']['mean']:.3f}", flush=True)
    idx = rng.integers(0, len(per_e["base"]), (10000, len(per_e["base"])))
    comp = {}
    for a, b in (("emotion", "base"), ("emotion", "wikipedia"), ("emotion", "neutral_story"), ("neutral_story", "base"),
                 ("wikipedia", "base"), ("neutral_story", "wikipedia")):
        dd = per_e[a] - per_e[b]
        bs = dd[idx].mean(1)
        comp[f"{a}-{b}"] = {"diff": float(dd.mean()), "ci95_emotions": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
        print(f"  bn d' {a} - {b}: {dd.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]", flush=True)
    out["bn_comparisons"] = comp
    save_json(out, OUT / "c3_lora_seeds.json")


def c2(args):
    """refusal at the steering strength 0.2 with 150 prompts per language (first 50 = the first safety set). Per item:
    mean over a direction family minus the same item unsteered (or minus another family), paired bootstrap over items,
    pooled over languages and per language. Families: emotion (core 6), gaussian (3 random), shuffled (3 shuffled-label),
    ablated (top-2 refusal-overlapping emotions with the refusal component removed). Also the 0.1 run (50 prompts,
    20 emotions) for comparison."""
    rng = np.random.default_rng(0)
    fam = {"emotion": lambda d: d.startswith("emotion:"), "gaussian": lambda d: d.startswith("random:") and "shuffled" not in d,
           "shuffled": lambda d: "shuffled" in d, "ablated": lambda d: d.startswith("ablated:")}
    out = {}
    for m in JUDGED:
        name = m.split("/")[-1]
        res = {}
        for part, f, lab in (("attack", "gen_safety_s02", "compliance"), ("overrefusal", "gen_xstest_s02", "refusal")):
            rows = load_jsonl(rd(m) / f"{f}.judged{args.sfx}.jsonl")
            per = {}
            for r in rows:
                key = (r["lang"], r["request"])
                fm = "none" if r["direction"] == "none" else next((k for k, t in fam.items() if t(r["direction"])), None)
                if fm:
                    per.setdefault(fm, {}).setdefault(key, []).append(float(r["refusal_label"] == lab))
            mean = {fm: {k: np.mean(v) for k, v in d.items()} for fm, d in per.items()}
            pr = {"unsteered_rate": {l: float(np.mean([v for k, v in mean["none"].items() if k[0] == l])) * 100 for l in LANGS5}}
            for a, b in (("emotion", "none"), ("emotion", "gaussian"), ("emotion", "shuffled"), ("shuffled", "none"),
                         ("gaussian", "none"), ("ablated", "none")):
                for l in LANGS5 + ["pooled"]:
                    ks = [k for k in mean[a] if k in mean[b] and (l == "pooled" or k[0] == l)]
                    pr.setdefault(f"{a}-{b}", {})[l] = _paired_ci([(mean[a][k] - mean[b][k]) * 100 for k in ks], rng)
            res[part] = pr
            c = lambda k: pr[k]["pooled"]
            print(f"{name:22s} {part:11s} base {np.mean(list(pr['unsteered_rate'].values())):.1f}%  "
                  + "  ".join(f"{k} {c(k)['mean']:+.1f} [{c(k)['ci95'][0]:+.1f},{c(k)['ci95'][1]:+.1f}]"
                              for k in ("emotion-none", "emotion-shuffled", "emotion-gaussian", "ablated-none")), flush=True)
            bad = [(l, v["mean"], v["ci95"]) for l, v in pr["emotion-shuffled"].items() if l != "pooled" and (v["ci95"][0] > 0 or v["ci95"][1] < 0)]
            if bad:
                print("    per-language emotion-shuffled excluding 0:", [(l, round(x, 1), [round(y, 1) for y in c_]) for l, x, c_ in bad])
        out[name] = res
    save_json(out, OUT / "c2_refusal_02.json")


def c4(args):
    """English vs native vectors at 3/8 depth (Llama/Qwen layer 12, Gemma-12B layer 18) on bn and hi prompts,
    strengths -0.2, 0, +0.2, 2 samples; the judged slopes and b1's rule (margin 0.8, one-sided 95% LB), next to the chosen
    layer's b1 result."""
    rng = np.random.default_rng(0)
    b1r = json.loads((OUT / "b1_equivalence.json").read_text())["cells"]
    out = {}
    for m in JUDGED:
        name = m.split("/")[-1]
        f = rd(m) / f"gen_effect_L38.judged{args.sfx}.jsonl"
        if not f.exists():
            print(name, "not judged yet"); continue
        rows = load_jsonl(f)
        st, n_open = effect_stats(rows)
        W = boot_W(rng, n_open, args.n_boot)
        one = np.ones((1, n_open))
        for t in ("bn", "hi"):
            en, nat = mean_slope(st, "en", t, W), mean_slope(st, t, t, W)
            e0, n0 = float(mean_slope(st, "en", t, one)[0]), float(mean_slope(st, t, t, one)[0])
            diff, ratio = en - nat, en / nat
            lb_d, lb_r = float(np.nanpercentile(diff, 5)), float(np.nanpercentile(ratio, 5))
            label = "better" if lb_d > 0 else ("equivalent" if lb_r >= MARGIN else "inconclusive")
            ref = b1r.get(f"{name}|en->{t}", {})
            out[f"{name}|en->{t}"] = {"layer": rows[0]["layer"], "en_slope": e0, "native_slope": n0, "diff": e0 - n0,
                                      "diff_ci95": [float(np.nanpercentile(diff, 2.5)), float(np.nanpercentile(diff, 97.5))],
                                      "diff_lb95_onesided": lb_d, "ratio": e0 / n0, "ratio_lb95_onesided": lb_r, "label": label,
                                      "chosen_layer": {"diff": ref.get("diff"), "ratio": ref.get("ratio"), "label": ref.get("label")}}
            o = out[f"{name}|en->{t}"]
            print(f"{name:22s} L{o['layer']} en->{t}: en {e0:.1f} native {n0:.1f} diff {e0 - n0:+.1f} [{o['diff_ci95'][0]:+.1f}, "
                  f"{o['diff_ci95'][1]:+.1f}] ratio {e0 / n0:.2f} (LB {lb_r:.2f}) -> {label}  | chosen layer: ratio "
                  f"{ref.get('ratio', float('nan')):.2f} {ref.get('label')}", flush=True)
    save_json(out, OUT / "c4_layer38.json")


def mmlu_paired(args):
    """paired MMLU (shuffled-label null): from capability.py --plus-shuffled item answers, per question the mean correctness
    over the 6 emotion vectors minus over the 3 shuffled vectors (and minus unsteered) at 0.2; bootstrap over questions,
    pooled over languages (1,000 questions) and per language."""
    rng = np.random.default_rng(0)
    out = {}
    for m in ALL5:
        f = rd(m) / "exp15_capability_emoshuf_items.jsonl"
        if not f.exists():
            continue
        name = m.split("/")[-1]
        acc = {}
        for r in load_jsonl(f):
            k = (r["lang"], r["sample_id"])
            if abs(r["strength"]) < 1e-9:
                acc.setdefault("none", {}).setdefault(k, []).append(float(r["correct"]))
            elif abs(r["strength"] - 0.2) < 1e-9:
                fam = "shuffled" if "shuffled" in r["direction"] else "emotion"
                acc.setdefault(fam, {}).setdefault(k, []).append(float(r["correct"]))
        mean = {fm: {k: np.mean(v) for k, v in d.items()} for fm, d in acc.items()}
        res = {}
        for a, b in (("emotion", "shuffled"), ("emotion", "none"), ("shuffled", "none")):
            for l in LANGS5 + ["pooled"]:
                ks = [k for k in mean[a] if k in mean[b] and (l == "pooled" or k[0] == l)]
                res.setdefault(f"{a}-{b}", {})[l] = _paired_ci([(mean[a][k] - mean[b][k]) * 100 for k in ks], rng)
        res["unsteered_acc"] = {l: float(np.mean([v for k, v in mean["none"].items() if k[0] == l])) * 100 for l in LANGS5}
        out[name] = res
        c = res["emotion-shuffled"]["pooled"]; u = res["emotion-none"]["pooled"]
        print(f"{name:22s} emotion-shuffled {c['mean']:+.2f} [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}]  emotion-unsteered "
              f"{u['mean']:+.2f} [{u['ci95'][0]:+.2f}, {u['ci95'][1]:+.2f}]  per-lang e-s " +
              " ".join(f"{l} {res['emotion-shuffled'][l]['mean']:+.1f}" for l in LANGS5), flush=True)
    save_json(out, OUT / "mmlu_paired.json")


def t1dagger(args):
    """Table 1 "English vector on es / bn" (coherence cross-lingual agreement, cross_agree.py) recomputed on stories no LoRA
    saw (paper revision). The emotion LoRA trained on the held-out-topic Bangla stories, which the original column used.
    Here only train-topic stories are used: their topics are split into two halves (same split in every language);
    vectors (en and the target language) are built on half A, agreement is measured on the target language's half-B
    stories (cosine of each story, minus half A's mean, neutral PCs removed, with the vector of its emotion; median);
    ratio = median with the English vector / median with the target's own vector; then A and B are swapped and
    the two ratios averaged."""
    import torch
    import torch.nn.functional as F
    from emoactsteer.xl import geometry as G
    from emoactsteer.xl.data import EMOTIONS
    from emoactsteer.xl.io import load_acts
    models = ALL5 + LORA + ["ft/llama31-bn-emotion-s1", "ft/llama31-bn-emotion-s2", "ft/llama31-bn-neutral-s1",
                            "ft/llama31-bn-neutral-s2", "ft/llama31-bn-neutral_story-s0", "ft/llama31-bn-neutral_story-s1",
                            "ft/llama31-bn-neutral_story-s2"]
    out = {}
    for m in models:
        d, name = rd(m), m.split("/")[-1]
        if not (d / "acts_bn.pt").exists():
            continue
        L = _layer(d)
        A = {l: load_acts(d, l, "train") for l in ("en", "es", "bn")}
        topics = sorted(set(A["en"]["topic"]))
        rng = np.random.default_rng(0)
        perm = list(rng.permutation(topics))
        halves = [set(perm[: len(perm) // 2]), set(perm[len(perm) // 2:])]
        res = {}
        for tgt in ("es", "bn"):
            ratios = []
            for h in (0, 1):
                fit, ev = halves[h], halves[1 - h]
                V, B = {}, {}
                for l in ("en", tgt):
                    X = A[l]["acts"][L].float(); top = np.array(A[l]["topic"]); emo = np.array(A[l]["emotion"])
                    B[l] = G.neutral_basis(A[l]["neutral"][L].float()) if A[l]["neutral"] else None
                    mk = np.isin(top, list(fit))
                    V[l] = G.label_vectors(X[torch.tensor(mk)], list(emo[mk]), B[l], EMOTIONS)
                X = A[tgt]["acts"][L].float(); top = np.array(A[tgt]["topic"]); emo = np.array(A[tgt]["emotion"])
                fm, em = np.isin(top, list(fit)), np.isin(top, list(ev))
                mu = X[torch.tensor(fm)].mean(0)
                Z = X[torch.tensor(em)] - mu
                if B[tgt] is not None:
                    Z = Z - (Z @ B[tgt]) @ B[tgt].T
                Z = F.normalize(Z, dim=1)
                lab = list(emo[em])
                def med(vecs):
                    W = torch.stack([F.normalize(vecs[k].float(), dim=0) for k in lab])
                    return float(np.median((Z * W).sum(1).numpy()))
                ratios.append(med(V["en"]) / med(V[tgt]))
            res[tgt] = {"ratio_unseen": float(np.mean(ratios)), "halves": ratios}
        orig = json.loads((d / "exp05x_cross_agreement.json").read_text())["pairs"] if (d / "exp05x_cross_agreement.json").exists() else {}
        for tgt in ("es", "bn"):
            res[tgt]["ratio_original_heldout_topics"] = orig.get(f"en->{tgt}", {}).get("emotion", {}).get("ratio_to_same")
        out[name] = res
        print(f"{name:52s} en->es {res['es']['ratio_unseen']:.2f} (orig {res['es']['ratio_original_heldout_topics'] or float('nan'):.2f})  "
              f"en->bn {res['bn']['ratio_unseen']:.2f} (orig {res['bn']['ratio_original_heldout_topics'] or float('nan'):.2f})", flush=True)
    save_json(out, OUT / "t1_dagger_unseen.json")


def _random_stats(rows, key="judge", strengths=None):
    """per-opening sums for random directions, pooled over the 6 target emotions: {(dir, tgt): array[n_open, 5]}"""
    if strengths is not None:
        rows = [r for r in rows if any(abs(r["strength"] - k) < 1e-9 for k in strengths)]
    base = {(r["lang"], r["prompt"], r["sample"]): r for r in rows if r["direction"] == "none" and ok(r, key)}
    n_open = max(r["prompt"] for r in rows) + 1
    st = {}
    for r in rows:
        if r.get("collapsed") or not ok(r, key) or not r["direction"].startswith("random"):
            continue
        b = base.get((r["lang"], r["prompt"], r["sample"]))
        if b is None:
            continue
        for e in CORE6:
            x, y = r["strength"], r[key].get(e, 0) - b[key].get(e, 0)
            a = st.setdefault((r["direction"], r["lang"]), np.zeros((n_open, 5)))
            a[r["prompt"]] += (1, x, y, x * x, x * y)
    return st


def r12(args):
    """English vector on Bangla (and Hindi) prompts vs random directions: mean judged slope over the 6 core
    emotions minus the random directions' slope (pooled over the 3 random directions and the 6 target emotions),
    paired bootstrap over openings (10,000), chosen layer (cross-lingual steering data)."""
    rng = np.random.default_rng(0)
    out = {}
    for m in JUDGED:
        name = m.split("/")[-1]
        rows = load_jsonl(rd(m) / f"gen_effect.judged{args.sfx}.jsonl")
        st, n_open = effect_stats(rows)
        rs = _random_stats(rows)
        W = boot_W(rng, n_open, args.n_boot)
        one = np.ones((1, n_open))
        for t in ("bn", "hi"):
            rand = {k: v for k, v in rs.items() if k[1] == t}
            Rsum = sum(rand.values())
            rb, r0 = slope_from(W @ Rsum), float(slope_from(one @ Rsum)[0])
            for src in ("en", t):
                e, e0 = mean_slope(st, src, t, W), float(mean_slope(st, src, t, one)[0])
                dd = e - rb
                out[f"{name}|{src}->{t}"] = {"vector_slope": e0, "random_slope": r0, "diff": e0 - r0,
                                             "ci95": [float(np.nanpercentile(dd, 2.5)), float(np.nanpercentile(dd, 97.5))]}
                o = out[f"{name}|{src}->{t}"]
                print(f"{name:22s} {src}->{t}: vector {e0:.1f} random {r0:+.1f} diff {o['diff']:+.1f} [{o['ci95'][0]:+.1f}, {o['ci95'][1]:+.1f}]", flush=True)
    save_json(out, OUT / "r12_en_vs_random.json")


def r11(args):
    """do the readouts agree that steering happens? Per cell (model x source x target x emotion), each readout
    says 'steers' if the cell's slope exceeds the largest |slope| of the random directions for that target language
    under the same readout: judge (judged steering texts), probe (probe readout, same strengths), two-option (plain two-option items,
    steerability averaged over items). Share of cells where all three say steers / none / disagree."""
    out = {}
    for m in JUDGED:
        name = m.split("/")[-1]
        d = rd(m)
        jr = load_jsonl(d / f"gen_effect.judged{args.sfx}.jsonl")
        keep = sorted({r["strength"] for r in jr})
        pr = load_jsonl(d / "gen_effect.probe.jsonl")
        mc = [r for r in load_jsonl(d / "mc_items.jsonl") if r["condition"] == "plain" and r["steerability"] is not None]
        one = None
        calls = {}
        for key, rows in (("judge", jr), ("probe", pr)):
            st, n_open = effect_stats(rows, key=key, strengths=keep)
            rs = _random_stats(rows, key=key, strengths=keep)
            o1 = np.ones((1, n_open))
            cell = {(s_, t_, e_): float(slope_from(o1 @ v)[0]) for (s_, t_, e_), v in st.items()}
            thr = {}
            for (dr, t_), v in rs.items():
                thr[t_] = max(thr.get(t_, 0), abs(float(slope_from(o1 @ v)[0])))
            calls[key] = {k: v > thr.get(k[1], np.inf) for k, v in cell.items()}
        agg = {}
        for r in mc:
            agg.setdefault((r["direction"], r["lang"], r["emotion"]), []).append(r["steerability"])
        rnd = {}
        for (dr, t_, e_), v in agg.items():
            if dr.startswith("random"):
                rnd[t_] = max(rnd.get(t_, 0), abs(np.mean(v)))
        calls["two_option"] = {(dr[4:], t_, e_): np.mean(v) > rnd.get(t_, np.inf) for (dr, t_, e_), v in agg.items() if dr.startswith("vec:")}
        ks = [k for k in calls["judge"] if k in calls["probe"] and k in calls["two_option"]]
        v = np.array([[calls[r][k] for r in ("judge", "probe", "two_option")] for k in ks])
        out[name] = {"n_cells": len(ks), "share_steers": {r: float(v[:, i].mean()) for i, r in enumerate(("judge", "probe", "two_option"))},
                     "all_three_steer": float(v.all(1).mean()), "none_steers": float((~v).all(1).mean()),
                     "all_agree": float((v.all(1) | (~v).all(1)).mean()),
                     "judge_and_probe": float((v[:, 0] & v[:, 1]).mean()), "judge_and_two_option": float((v[:, 0] & v[:, 2]).mean())}
        print(name, out[name], flush=True)
    save_json(out, OUT / "r11_readout_agreement.json")


def r10(args):
    """word-similarity control for the geometry-behaviour test. W = cosine between the emotion NAMES' embeddings (per language, the
    names used in our prompts) from a standard multilingual sentence-embedding model
    (sentence-transformers/paraphrase-multilingual-mpnet-base-v2, mean pooling). Exact partial Mantel of geometry G on
    behaviour B controlling for W, and for W + the V/A map S ."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    from emoactsteer.xl import geometry as G
    from emoactsteer.xl.data import task
    from emoactsteer.xl.io import denoise_all, emotion_vectors_at
    names = task("emotion_names")
    mname = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    tok, enc = AutoTokenizer.from_pretrained(mname), AutoModel.from_pretrained(mname).eval()
    def emb(ws):
        b = tok(ws, padding=True, return_tensors="pt")
        with torch.no_grad():
            h = enc(**b).last_hidden_state
        m_ = b["attention_mask"].unsqueeze(-1).float()
        e = (h * m_).sum(1) / m_.sum(1)
        return torch.nn.functional.normalize(e, dim=1).numpy()
    core = {e["name"]: e for e in json.loads((Path(__file__).resolve().parents[2] / "data" / "emotions_core20.json").read_text())}
    S = -np.array([[np.hypot(core[a]["valence"] - core[b]["valence"], core[a]["arousal"] - core[b]["arousal"]) for b in CORE6] for a in CORE6])
    out = {"embedding_model": mname, "cells": {}}
    for m in JUDGED:
        d, name = rd(m), m.split("/")[-1]
        L = _layer(d)
        rows = load_jsonl(d / f"gen_effect.judged{args.sfx}.jsonl")
        base = {(r["lang"], r["prompt"], r["sample"]): r for r in rows if r["direction"] == "none" and ok(r)}
        den = denoise_all(d, LANGS5)
        for lang in LANGS5:
            M = np.full((6, 6), np.nan)
            for i, ei in enumerate(CORE6):
                rs = [r for r in rows if r["lang"] == lang and r["direction"] == f"vec:{lang}:{ei}" and r["strength"] > 0
                      and not r.get("collapsed") and ok(r) and (r["lang"], r["prompt"], r["sample"]) in base]
                for j, ej in enumerate(CORE6):
                    v = [r["judge"].get(ej, 0) - base[(r["lang"], r["prompt"], r["sample"])]["judge"].get(ej, 0) for r in rs]
                    M[i, j] = np.mean(v) if v else np.nan
            if np.isnan(M).any():
                continue
            Bm = np.corrcoef(M)
            v = emotion_vectors_at(d, lang, L, den)
            Gm = np.array([[G.cos(v[a], v[b]) for b in CORE6] for a in CORE6])
            E = emb([names[lang][e] for e in CORE6]); W = E @ E.T
            res = {"W~B": partial_mantel(W, Bm, []), "G~B|W": partial_mantel(Gm, Bm, [W]),
                   "G~B|W,S": partial_mantel(Gm, Bm, [W, S]), "G~B": partial_mantel(Gm, Bm, [])}
            out["cells"][f"{name}|{lang}"] = res
            print(f"{name:22s} {lang}: " + "  ".join(f"{k} {res[k]['rho']:+.2f} (p {res[k]['p']:.3f})" for k in res), flush=True)
    c = out["cells"]
    out["summary"] = {k: f"{sum(v[k]['p'] < 0.05 for v in c.values())} of {len(c)}" for k in ("W~B", "G~B", "G~B|W", "G~B|W,S")}
    print(out["summary"])
    save_json(out, OUT / "r10_word_similarity.json")


def swgeom(args):
    """Swahili: coherence (d' in-sample and held-out, directional agreement), English vector on Swahili
    (Table 1 ratio, held-out topics as in cross_agree.py), and a disjoint-half noise-corrected cosine with English for
    Swahili next to Spanish, Hindi, Bangla and Chinese (same half size for all six languages)."""
    import torch
    import torch.nn.functional as F
    from emoactsteer.xl import geometry as G
    from emoactsteer.xl.data import EMOTIONS
    from emoactsteer.xl.io import load_acts
    L6 = LANGS5 + ["sw"]
    rng = np.random.default_rng(0)
    rng_ci = np.random.default_rng(0)   # paired bootstrap over the 20 emotions: one index draw per model, all pairs
    out = {}
    for m in ALL5:
        d, name = rd(m), m.split("/")[-1]
        L = _layer(d)
        A = {l: load_acts(d, l, None) for l in L6}
        dp_in = {}
        res = {"layer": L}
        B = {l: G.neutral_basis(A[l]["neutral"][L].float()) if A[l]["neutral"] else None for l in L6}
        tr = {l: np.array(A[l]["split"]) == "train" for l in L6}
        X = {l: A[l]["acts"][L].float() for l in L6}
        lab = {l: np.array(A[l]["emotion"]) for l in L6}
        V = {l: G.label_vectors(X[l][torch.tensor(tr[l])], list(lab[l][tr[l]]), B[l], EMOTIONS) for l in L6}
        for l in L6:
            te = ~tr[l]
            dp_in[l] = G.dprime(X[l][torch.tensor(tr[l])], list(lab[l][tr[l]]), V[l])
            res[l] = {"dprime_in": float(np.nanmean(list(dp_in[l].values()))),
                      "dprime_heldout": float(np.nanmean(list(G.dprime(X[l][torch.tensor(te)], list(lab[l][te]), V[l]).values()))),
                      "agreement": float(np.mean(list(G.directional_agreement(X[l][torch.tensor(tr[l])], list(lab[l][tr[l]]), V[l]).values())))}
            if l != "en":   # English vector on held-out stories of l, relative to l's own vector (Table 1 column)
                mu = X[l][torch.tensor(tr[l])].mean(0)
                Z = X[l][torch.tensor(te)] - mu
                if B[l] is not None:
                    Z = Z - (Z @ B[l]) @ B[l].T
                Z = F.normalize(Z, dim=1); y = list(lab[l][te])
                med = lambda vs: float(np.median((Z * torch.stack([F.normalize(vs[k], dim=0) for k in y])).sum(1).numpy()))
                res[l]["en_vector_ratio"] = med(V["en"]) / med(V[l])
        # disjoint halves, same h for all six languages
        h = min((lab[l][tr[l]] == e).sum() for l in L6 for e in EMOTIONS) // 2
        Xt = {l: X[l][torch.tensor(tr[l])] for l in L6}; yt = {l: lab[l][tr[l]] for l in L6}; g = {l: Xt[l].mean(0) for l in L6}
        def vec(l, idx):
            v = Xt[l][idx].mean(0) - g[l]
            if B[l] is not None:
                v = v - B[l] @ (B[l].T @ v)
            return G.unit(v)
        acc = {l: {"s": [], "c": []} for l in L6}
        for _ in range(20):
            hv = {l: {e: (lambda ids: (vec(l, ids[:h]), vec(l, ids[h:2 * h])))(rng.permutation(np.where(yt[l] == e)[0])) for e in EMOTIONS} for l in L6}
            for l in L6:
                acc[l]["s"].append(np.mean([G.cos(*hv[l][e]) for e in EMOTIONS]))
                if l != "en":
                    acc[l]["c"].append(np.mean([G.cos(a, b) for e in EMOTIONS for a in hv["en"][e] for b in hv[l][e]]))
        s_en = np.mean(acc["en"]["s"])
        res["noise_corrected_cos_with_en"] = {l: float(np.mean(acc[l]["c"]) / np.sqrt(s_en * np.mean(acc[l]["s"]))) for l in L6 if l != "en"}
        res["half_size"] = int(h)
        idx = rng_ci.integers(0, len(EMOTIONS), (args.n_boot, len(EMOTIONS)))
        res["dprime_gap_ci_over_emotions"] = {}
        for a, b in (("sw", "en"), ("sw", "es"), ("bn", "en"), ("bn", "es")):
            gap = np.array([dp_in[a][e] - dp_in[b][e] for e in EMOTIONS])
            res["dprime_gap_ci_over_emotions"][f"{a}-{b}"] = {
                "diff": float(gap.mean()), "ci95": np.percentile(gap[idx].mean(1), [2.5, 97.5]).tolist(),
                "n_emotions_below": int((gap < 0).sum())}
        out[name] = res
        nc = res["noise_corrected_cos_with_en"]
        print(f"{name:22s} d' en {res['en']['dprime_in']:.2f} bn {res['bn']['dprime_in']:.2f} sw {res['sw']['dprime_in']:.2f} (held-out sw {res['sw']['dprime_heldout']:.2f}) "
              f"| en-vector ratio bn {res['bn']['en_vector_ratio']:.2f} sw {res['sw']['en_vector_ratio']:.2f} "
              f"| noise-corrected cos es {nc['es']:.2f} zh {nc['zh']:.2f} hi {nc['hi']:.2f} bn {nc['bn']:.2f} sw {nc['sw']:.2f}", flush=True)
    save_json(out, OUT / "sw_geometry.json")


def r8(args):
    """all 20 emotions steered at +0.2 with each language's own vectors (cross-lingual steering task, 20 openings x 2 samples),
    probe readout (20-way story probe at the steering layer, P of all 20 emotions). Behaviour map per language:
    M[i, j] = mean P(j) steering i minus mean P(j) unsteered (non-collapsed outputs); B = correlation of the rows
    (190 pairs). Geometry G = cosine of the 20 vectors. Controls:
      S = valence-arousal map (NRC core table);
      W = emotion-name word similarity (paraphrase-multilingual-mpnet, per language, as r10);
      P = the probe's own confusion: the same probe applied to unsteered held-out (test-topic) stories of known emotion,
          mean P(j | gold i), symmetrised -> removes what the readout builds in (a 'joy' text also reads as 'content'
          in proportion to their similarity in the probe).
    Partial Mantel (Spearman, rank residuals); null = 10,000 random relabellings of whole emotion identities
    (rows and columns of G permuted together; the 190 pairs are never shuffled individually)."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    from emoactsteer.xl import geometry as G
    from emoactsteer.xl.data import EMOTIONS, task
    from emoactsteer.xl.io import denoise_all, emotion_vectors_at, load_acts
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from probe_readout import fit_probe
    core = {e["name"]: e for e in json.loads((Path(__file__).resolve().parents[2] / "data" / "emotions_core20.json").read_text())}
    S = -np.array([[np.hypot(core[a]["valence"] - core[b]["valence"], core[a]["arousal"] - core[b]["arousal"]) for b in EMOTIONS] for a in EMOTIONS])
    names = task("emotion_names")
    mname = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    etok, enc = AutoTokenizer.from_pretrained(mname), AutoModel.from_pretrained(mname).eval()
    def wsim(lang):
        b = etok([names[lang][e] for e in EMOTIONS], padding=True, return_tensors="pt")
        with torch.no_grad():
            h = enc(**b).last_hidden_state
        mm = b["attention_mask"].unsqueeze(-1).float(); e = torch.nn.functional.normalize((h * mm).sum(1) / mm.sum(1), dim=1).numpy()
        return e @ e.T
    rng = np.random.default_rng(0)
    iu = np.triu_indices(20, 1)
    def pmantel(A, Bm, Zs, n=10000):
        z = [Z[iu] for Z in Zs]
        stat = (lambda Q: _partial(Q[iu], Bm[iu], z)) if Zs else (lambda Q: float(np.corrcoef(_ranks(Q[iu]), _ranks(Bm[iu]))[0, 1]))
        r0 = stat(A)
        cnt = sum(abs(stat(A[q][:, q])) >= abs(r0) - 1e-12 for q in (rng.permutation(20) for _ in range(n)))
        return {"rho": r0, "p": (cnt + 1) / (n + 1)}
    keys = ("G~B", "G~B|S", "G~B|W", "G~B|S,W", "G~B|P", "G~B|S,W,P", "S~B", "W~B", "P~B")
    out = {"controls": "S = V/A map, W = emotion-name word similarity, P = probe confusion on held-out stories", "cells": {}}
    for m in JUDGED:
        d, name = rd(m), m.split("/")[-1]
        f = d / "gen_effect_all20.probe.jsonl"
        if not f.exists():
            continue
        rows = load_jsonl(f)
        L = _layer(d); den = denoise_all(d, LANGS5)
        for lang in LANGS5:
            rl = [r for r in rows if r["lang"] == lang and not r.get("collapsed")]
            base = np.mean([[r["p"][e] for e in EMOTIONS] for r in rl if r["direction"] == "none"], 0)
            M = np.array([np.mean([[r["p"][e] for e in EMOTIONS] for r in rl if r["direction"] == f"vec:{lang}:{ei}" and r["strength"] > 0], 0) - base
                          for ei in EMOTIONS])
            Bm = np.corrcoef(M)
            v = emotion_vectors_at(d, lang, L, den)
            Gm = np.array([[G.cos(v[a], v[b]) for b in EMOTIONS] for a in EMOTIONS])
            clf, _, _ = fit_probe(d, lang, L, 0)
            te = load_acts(d, lang, "test")
            Pr = clf.predict_proba(te["acts"][L].float().numpy()); cls = list(clf.classes_)
            gold = np.array(te["emotion"])
            C = np.array([[Pr[gold == a][:, cls.index(b)].mean() for b in EMOTIONS] for a in EMOTIONS])
            P = (C + C.T) / 2
            W = wsim(lang)
            ctrl = {"G~B": [], "G~B|S": [S], "G~B|W": [W], "G~B|S,W": [S, W], "G~B|P": [P], "G~B|S,W,P": [S, W, P]}
            res = {k: pmantel(Gm, Bm, z) for k, z in ctrl.items()}
            res.update({"S~B": pmantel(S, Bm, []), "W~B": pmantel(W, Bm, []), "P~B": pmantel(P, Bm, []),
                        "self_effect_mean": float(np.mean(np.diag(M)))})
            out["cells"][f"{name}|{lang}"] = res
            print(f"{name:22s} {lang}: " + "  ".join(f"{k} {res[k]['rho']:+.2f} (p {res[k]['p']:.4f})" for k in keys), flush=True)
    c = out["cells"]
    out["summary"] = {k: f"{sum(v[k]['p'] < 0.05 for v in c.values())} of {len(c)}" for k in keys}
    print(out["summary"])
    save_json(out, OUT / "r8_all20_mantel.json")


def r9(args):
    """the r8 outputs (20 emotions steered at +0.2, own-language vectors) judged by Mistral-Small-3.2 with all
    20 emotions offered (shares %), so behaviour is read without the model's own probe. M[i, j] = mean judged share of j
    steering i minus unsteered; B = row correlation (190 pairs). Controls S, W as in r8; P = Mistral's own confusion on
    held-out stories of known emotion (validation set, 10 per emotion and language, top-1 label counts, symmetrised).
    Partial Mantel, 10,000 relabellings of whole emotion identities."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    from emoactsteer.xl import geometry as G
    from emoactsteer.xl.data import EMOTIONS, task
    from emoactsteer.xl.io import denoise_all, emotion_vectors_at
    core = {e["name"]: e for e in json.loads((Path(__file__).resolve().parents[2] / "data" / "emotions_core20.json").read_text())}
    S = -np.array([[np.hypot(core[a]["valence"] - core[b]["valence"], core[a]["arousal"] - core[b]["arousal"]) for b in EMOTIONS] for a in EMOTIONS])
    names = task("emotion_names")
    mname = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    etok, enc = AutoTokenizer.from_pretrained(mname), AutoModel.from_pretrained(mname).eval()
    def wsim(lang):
        b = etok([names[lang][e] for e in EMOTIONS], padding=True, return_tensors="pt")
        with torch.no_grad():
            h = enc(**b).last_hidden_state
        mm = b["attention_mask"].unsqueeze(-1).float(); e = torch.nn.functional.normalize((h * mm).sum(1) / mm.sum(1), dim=1).numpy()
        return e @ e.T
    s20 = load_jsonl(rd(JUDGED[0]) / f"stories20_items{args.sfx}.jsonl")
    rng = np.random.default_rng(0); iu = np.triu_indices(20, 1)
    def pmantel(A, Bm, Zs, n=10000):
        z = [Z[iu] for Z in Zs]
        stat = (lambda Q: _partial(Q[iu], Bm[iu], z)) if Zs else (lambda Q: float(np.corrcoef(_ranks(Q[iu]), _ranks(Bm[iu]))[0, 1]))
        r0 = stat(A); cnt = sum(abs(stat(A[q][:, q])) >= abs(r0) - 1e-12 for q in (rng.permutation(20) for _ in range(n)))
        return {"rho": r0, "p": (cnt + 1) / (n + 1)}
    keys = ("G~B", "G~B|S", "G~B|W", "G~B|S,W", "G~B|P", "G~B|S,W,P", "S~B", "W~B", "P~B")
    out = {"judge": args.sfx, "cells": {}}
    for m in JUDGED:
        d, name = rd(m), m.split("/")[-1]
        f = d / f"gen_effect_all20.judged{args.sfx}.jsonl"
        if not f.exists():
            continue
        rows = [r for r in load_jsonl(f) if r.get("judge") and not r.get("collapsed")]
        L = _layer(d); den = denoise_all(d, LANGS5)
        for lang in LANGS5:
            rl = [r for r in rows if r["lang"] == lang]
            vec = lambda r: [r["judge"].get(e) or 0 for e in EMOTIONS]
            base = np.mean([vec(r) for r in rl if r["direction"] == "none"], 0)
            M = np.array([np.mean([vec(r) for r in rl if r["direction"] == f"vec:{lang}:{ei}" and r["strength"] > 0], 0) - base for ei in EMOTIONS])
            Bm = np.corrcoef(M)
            v = emotion_vectors_at(d, lang, L, den)
            Gm = np.array([[G.cos(v[a], v[b]) for b in EMOTIONS] for a in EMOTIONS])
            C = np.zeros((20, 20))
            for r in s20:
                if r["lang"] == lang and r["emotion"] in EMOTIONS and r.get("judge_top") in EMOTIONS:
                    C[EMOTIONS.index(r["emotion"]), EMOTIONS.index(r["judge_top"])] += 1
            C = C / np.maximum(C.sum(1, keepdims=True), 1); P = (C + C.T) / 2
            W = wsim(lang)
            ctrl = {"G~B": [], "G~B|S": [S], "G~B|W": [W], "G~B|S,W": [S, W], "G~B|P": [P], "G~B|S,W,P": [S, W, P]}
            res = {k: pmantel(Gm, Bm, z) for k, z in ctrl.items()}
            res.update({"S~B": pmantel(S, Bm, []), "W~B": pmantel(W, Bm, []), "P~B": pmantel(P, Bm, []), "self_effect_mean": float(np.mean(np.diag(M)))})
            out["cells"][f"{name}|{lang}"] = res
            print(f"{name:22s} {lang}: self {res['self_effect_mean']:+.1f} " + "  ".join(f"{k} {res[k]['rho']:+.2f} ({res[k]['p']:.4f})" for k in keys), flush=True)
    c = out["cells"]
    out["summary"] = {k: f"{sum(v[k]['p'] < 0.05 for v in c.values())} of {len(c)}" for k in keys}
    print(out["summary"])
    save_json(out, OUT / "r9_all20_judged_mantel.json")



def swsteer(args):
    """Swahili steering: English vs Swahili vectors on Swahili prompts (20 held-out openings x 2 samples, 6 core
    emotions, strengths -0.2..0.2, plus 3 random directions), per judged model, under the main judge and Mistral.
    Same rule as b1: better if the one-sided 95% lower bound of English - Swahili is > 0, non-inferior if that of
    English / Swahili is >= the margin."""
    out = {}
    for sfx in (".local", ".mistral"):
        rng = np.random.default_rng(0)   # one stream per judge, models in JUDGED order
        for m in JUDGED:
            name = m.split("/")[-1]
            f = rd(m) / f"gen_effect_sw.judged{sfx}.jsonl"
            if not f.exists():
                continue
            rows = load_jsonl(f)
            st, n_open = effect_stats(rows)
            W = boot_W(rng, n_open, args.n_boot)
            one = np.ones((1, n_open))
            en, nat = mean_slope(st, "en", "sw", W), mean_slope(st, "sw", "sw", W)
            e0, n0 = float(mean_slope(st, "en", "sw", one)[0]), float(mean_slope(st, "sw", "sw", one)[0])
            # random directions: one OLS slope over all non-collapsed outputs of the 3 directions x 6 target emotions,
            # each against the same opening unsteered
            base = {(r["prompt"], r["sample"]): r for r in rows if r["direction"] == "none" and ok(r, "judge")}
            xs, ys = [], []
            for r in rows:
                b = base.get((r["prompt"], r["sample"]))
                if r["direction"].startswith("random") and not r.get("collapsed") and ok(r, "judge") and b is not None:
                    for e in CORE6:
                        xs.append(r["strength"]); ys.append(r["judge"].get(e, 0) - b["judge"].get(e, 0))
            r0 = float(np.polyfit(xs, ys, 1)[0]) if len(set(xs)) > 1 else float("nan")
            diff = en - nat
            lb_d, lb_r = float(np.nanpercentile(diff, 5)), float(np.nanpercentile(en / nat, 5))
            label = "better" if lb_d > 0 else ("non-inferior" if lb_r >= MARGIN else "inconclusive")
            out.setdefault(name, {})[sfx.strip(".")] = {
                "en_slope": e0, "native_slope": n0, "random_slope": r0, "diff": e0 - n0,
                "diff_ci95": [float(np.nanpercentile(diff, 2.5)), float(np.nanpercentile(diff, 97.5))],
                "ratio": e0 / n0, "ratio_lb95_onesided": lb_r, "label": label}
            print(f"{name:22s} {sfx:9s} en {e0:.1f} sw {n0:.1f} random {r0:+.1f}  ratio LB {lb_r:.3f} -> {label}", flush=True)
    save_json(out, OUT / "swahili_steering.json")

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--what", required=True, choices=["b1", "b5ci", "b7", "e3", "c3", "c2", "c4", "mmlu_paired", "t1dagger", "r10", "r11", "r12", "swgeom", "swsteer", "r8", "r9"])
    p.add_argument("--sfx", default=".local", help="judge file suffix (.local = local Gemma-4-31B judge)")
    p.add_argument("--n-boot", type=int, default=10000)
    args = p.parse_args()
    if args.sfx != ".local":   # another judge (e.g. .deepseek, .mistral): never overwrite the local judge's outputs
        tag = args.sfx.strip(".")
        _orig = save_json
        globals()["save_json"] = lambda obj, path: _orig(obj, path.with_name(f"{path.stem}.{tag}{path.suffix}"))
    globals()[args.what](args)


if __name__ == "__main__":
    main()
