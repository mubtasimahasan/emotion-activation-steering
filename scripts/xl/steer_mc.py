"""
Forward-only steering readout (a secondary "propensity" measure; generated text is the primary readout).

The model reads a neutral story opening and a two-option question ("How does the
character feel? A) <target> B) <opposite>"), answer letters randomised. We add
an emotion vector at one layer and read logit(target letter) - logit(other
letter). Per item, steerability = slope of that gap over steering strengths.

Covers:
  layer choice  --choose-layer: try ~1/2, 2/3, 3/4 depth on dev openings, keep the best  -> chosen_layer.json
  transfer      does cross-lingual alignment predict how well steering transfers? (relative steerability, src -> tgt)
  variance      what drives steerability: emotion, language, or model? (per-item rows; analysis.py decomposes)
  start point   does the starting point decide whether steering works? (baseline projection; opposite instruction)
Controls: zero strength (in the grid), norm-matched random directions.

Output: mc_items.jsonl (one row per item x direction), mc_summary.json
Usage:  python scripts/xl/steer_mc.py --model <id> [--smoke] [--choose-layer]
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from emoactsteer.xl import geometry as G
from emoactsteer.xl.core import chat_prompt, choice_logits, load_lm, read_acts, scaled, steering
from emoactsteer.xl.data import CORE6, OPPOSITE, openings, task
from emoactsteer.xl.io import (base_parser, denoise_all, emotion_vectors_at, langs_of, norms, out_dir,
                                 random_unit, save_json, save_jsonl, steer_layer, strengths)


def build_items(lang, emotions, openings, conditions=("plain", "opposite"), seed=0):
    """(prompt-text, meta) pairs; target letter randomised per item."""
    rng = random.Random(seed)
    names = task("emotion_names")[lang]
    q = task("mc_question")[lang]
    instr = task("opposite_instruction")[lang]
    items = []
    for oi, opening in enumerate(openings):
        for e in emotions:
            other = OPPOSITE[e]
            target_first = rng.random() < 0.5
            a, b = (names[e], names[other]) if target_first else (names[other], names[e])
            for cond in conditions:
                text = opening if cond == "plain" else instr.format(emotion=names[other]) + " " + opening
                items.append({"lang": lang, "emotion": e, "opposite": other, "opening": oi, "condition": cond,
                              "target_letter": "A" if target_first else "B", "user": q.format(opening=text, a=a, b=b)})
    return items


def propensity(lm, prompts, letters, vec, batch_size):
    with steering(lm, vec):
        logits = choice_logits(lm, prompts, ("A", "B"), batch_size=batch_size)
    gap = logits[:, 0] - logits[:, 1]
    sign = torch.tensor([1.0 if t == "A" else -1.0 for t in letters])
    return (gap * sign).tolist()


def run_grid(lm, items, directions, layer, norm, grid, batch_size):
    """For each direction name -> unit vector, the propensity of every item at every strength."""
    prompts = [chat_prompt(lm, it["user"]) for it in items]
    letters = [it["target_letter"] for it in items]
    base = propensity(lm, prompts, letters, {}, batch_size)
    out = {}
    for name, (emotion_of_item, vec_fn) in directions.items():
        curves = np.zeros((len(items), len(grid)))
        for si, s in enumerate(grid):
            if s == 0:
                curves[:, si] = base
                continue
            # items are steered with the vector of their own target emotion
            for e in sorted({it["emotion"] for it in items}):
                idx = [i for i, it in enumerate(items) if it["emotion"] == e]
                v = vec_fn(e)
                if v is None:
                    curves[idx, si] = np.nan
                    continue
                vals = propensity(lm, [prompts[i] for i in idx], [letters[i] for i in idx],
                                  {layer: scaled(v, s, norm)}, batch_size)
                curves[idx, si] = vals
        out[name] = curves
    return base, out


def main():
    p = base_parser(__doc__)
    p.add_argument("--source-langs", default=None, help="vector languages (default: same as --langs)")
    p.add_argument("--emotions", default=",".join(CORE6))
    p.add_argument("--strengths", default=None, help="default -0.1,-0.05,0,0.05,0.1 (smoke: -0.1,0,0.1)")
    p.add_argument("--n-openings", type=int, default=None)
    p.add_argument("--random-seeds", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--choose-layer", action="store_true", help="dev-set layer choice, writes chosen_layer.json")
    p.add_argument("--layer-check", action="store_true",
                   help="check only (chosen layer unchanged): 3/8, 1/2, 2/3, 3/4 depth on en and bn dev -> layer_check.json")
    p.add_argument("--check-langs", default="en,bn", help="--layer-check: languages (each with its own vectors and dev items)")
    p.add_argument("--vectors-from", default=None,
                   help="also steer with this model's vectors (e.g. a fine-tune of --model), as 'from:<lang>'")
    p.add_argument("--out-suffix", default="", help="suffix for mc_items/mc_summary, e.g. _transplant_emotion")
    args = p.parse_args()
    smoke = args.smoke
    grid = strengths(args.strengths or ("-0.1,0,0.1" if smoke else "-0.1,-0.05,0,0.05,0.1"))
    emotions = [e for e in args.emotions.split(",") if e]
    langs = langs_of(args)
    src_langs = [l for l in (args.source_langs or args.langs).split(",") if l]
    d = out_dir(args.model, smoke)
    lm = load_lm(args.model, args.device, args.use_4bit, use_8bit=args.use_8bit)
    nm = norms(d)
    denoise = denoise_all(d, sorted(set(langs + src_langs)))

    if args.choose_layer:
        # dev openings = the first half; test experiments use the rest
        saved = json.loads((d / "model_info.json").read_text())["layers"]
        cands = sorted({min(saved, key=lambda x: abs(x - lm.n_layers * f)) for f in (1 / 2, 2 / 3, 3 / 4)})
        dev = openings("en", "dev")
        items = build_items("en", emotions, dev, conditions=("plain",), seed=args.seed)
        scores = {}
        for L in cands:
            vecs = emotion_vectors_at(d, "en", L, denoise)
            _, curves = run_grid(lm, items, {"en": (None, lambda e: vecs.get(e))}, L, nm[L], grid, args.batch_size)
            scores[L] = float(np.nanmean([G.slope(grid, c) for c in curves["en"]]))
        best = max(scores, key=scores.get)
        save_json({"layer": best, "candidates": scores, "dev_openings": len(dev), "readout": "mc propensity slope"},
                  d / "chosen_layer.json")
        return

    if args.layer_check:
        saved = json.loads((d / "model_info.json").read_text())["layers"]
        cands = sorted({min(saved, key=lambda x: abs(x - lm.n_layers * f)) for f in (3 / 8, 1 / 2, 2 / 3, 3 / 4)})
        out = {"candidates": cands, "chosen": steer_layer(d, lm.n_layers, None), "readout": "mc propensity slope",
               "langs": {}}
        for lang in args.check_langs.split(","):
            items = build_items(lang, emotions, openings(lang, "dev"), conditions=("plain",), seed=args.seed)
            out["langs"][lang] = {}
            for L in cands:
                vecs = emotion_vectors_at(d, lang, L, denoise)
                _, curves = run_grid(lm, items, {lang: (None, lambda e, v=vecs: v.get(e))}, L, nm[L], grid,
                                     args.batch_size)
                out["langs"][lang][L] = float(np.nanmean([G.slope(grid, c) for c in curves[lang]]))
            print(f"[layer-check] {lang}: {out['langs'][lang]}", flush=True)
        save_json(out, d / ("layer_check.json" if args.check_langs == "en,bn" else f"layer_check_{args.check_langs.replace(',', '_')}.json"))
        return

    L = steer_layer(d, lm.n_layers, args.layer)
    vecs = {s: emotion_vectors_at(d, s, L, denoise) for s in src_langs}
    foreign = {}
    if args.vectors_from:  # same layer in the other model; its own denoising
        fd = out_dir(args.vectors_from, smoke)
        fden = denoise_all(fd, src_langs)
        foreign = {s: emotion_vectors_at(fd, s, L, fden) for s in src_langs}
        print("[mc] transplant cos(own, from) per lang:", {s: float(np.mean([
            float(G.unit(vecs[s][e]) @ G.unit(foreign[s][e])) for e in emotions if e in vecs[s] and e in foreign[s]]))
            for s in src_langs}, flush=True)
    rows = []
    for tgt in langs:
        ops = openings(tgt, "test")  # held-out topic premises (dev premises were used for layer choice)
        if args.n_openings:
            ops = ops[: args.n_openings]
        items = build_items(tgt, emotions, ops, seed=args.seed)
        # starting point: projection of the unsteered pre-answer state on the target's native vector
        last = read_acts(lm, [chat_prompt(lm, it["user"]) for it in items], [L], mode="last",
                         batch_size=args.batch_size, add_special_tokens=False)[L]
        dirs = {f"vec:{s}": (None, (lambda s: lambda e: vecs[s].get(e))(s)) for s in src_langs}
        dirs.update({f"from:{s}": (None, (lambda s: lambda e: foreign[s].get(e))(s)) for s in foreign})
        for r in range(args.random_seeds):
            dirs[f"random:{r}"] = (None, (lambda r: lambda e: random_unit(lm.d_model, r))(r))
        base, curves = run_grid(lm, items, dirs, L, nm[L], grid, args.batch_size)
        for name, cv in curves.items():
            for i, it in enumerate(items):
                native = vecs.get(tgt, {}).get(it["emotion"]) if tgt in vecs else None
                rows.append({**{k: v for k, v in it.items() if k != "user"}, "direction": name,
                             "steerability": G.slope(grid, cv[i]), "curve": cv[i].tolist(),
                             "baseline": base[i],
                             "start_projection": float(last[i] @ native) if native is not None else None})
        print(f"[mc] {tgt}: {len(items)} items x {len(dirs)} directions")
    save_jsonl(rows, d / f"mc_items{args.out_suffix}.jsonl")

    # ---- summary ----------------------------------------------------------------
    summ = {"layer": L, "grid": grid, "denoise": denoise, "cells": {}, "relative_steerability": {}, "start_point": {}}
    def sel(**kw):
        return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]
    for tgt in langs:
        for name in sorted({r["direction"] for r in rows}):
            for cond in ("plain", "opposite"):
                rs = [r["steerability"] for r in sel(lang=tgt, direction=name, condition=cond)]
                if rs:
                    summ["cells"][f"{name}->{tgt}|{cond}"] = {
                        "mean": float(np.nanmean(rs)), "ci": G.bootstrap_ci(rs),
                        "anti_steerable": float(np.mean([x < 0 for x in rs])), "n": len(rs)}
        own = summ["cells"].get(f"vec:{tgt}->{tgt}|plain")
        tp = summ["cells"].get(f"from:{tgt}->{tgt}|plain")
        if own and tp and abs(own["mean"]) > 1e-9:
            summ.setdefault("transplant_relative", {})[tgt] = tp["mean"] / own["mean"]
        for s in src_langs:
            cell = summ["cells"].get(f"vec:{s}->{tgt}|plain")
            if own and cell and abs(own["mean"]) > 1e-9:
                summ["relative_steerability"][f"{s}->{tgt}"] = cell["mean"] / own["mean"]
        # does the unsteered starting projection predict steerability (native vector, plain)?
        rs = sel(lang=tgt, direction=f"vec:{tgt}", condition="plain")
        xs = [r["start_projection"] for r in rs if r["start_projection"] is not None]
        ys = [r["steerability"] for r in rs if r["start_projection"] is not None]
        g4 = {c: float(np.nanmean([r["start_projection"] for r in sel(lang=tgt, direction=f"vec:{tgt}", condition=c)
                                   if r["start_projection"] is not None] or [np.nan])) for c in ("plain", "opposite")}
        summ["start_point"][tgt] = {
            "corr_start_vs_steerability": float(np.corrcoef(xs, ys)[0, 1]) if len(xs) > 2 and np.std(xs) > 0 else None,
            "mean_start_projection": g4}
    if foreign:
        summ["vectors_from"] = args.vectors_from
        summ["transplant_cos"] = {s: {e: float(G.unit(vecs[s][e]) @ G.unit(foreign[s][e])) for e in emotions
                                      if e in vecs[s] and e in foreign[s]} for s in foreign}
    save_json(summ, d / f"mc_summary{args.out_suffix}.json")


if __name__ == "__main__":
    main()
