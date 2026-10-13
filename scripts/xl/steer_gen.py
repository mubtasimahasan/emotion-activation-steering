"""
Steered text generation. The model continues a neutral story opening (in the
target language) while an emotion vector is added at one layer.

Modes:
  --mode window   How wide is the safe steering range in each language, and is collapse a model default
                  rather than an effect of the emotion? Wide grid (to +/-1.0), short outputs, scored only by
                  script detection (no judge). Emotion vectors and norm-matched random directions.
                  -> window_items.jsonl, window_summary.json
  --mode effect   Does an emotion vector from one language steer generation in another? (also the data for the
                  interference and readable-vs-steerable analyses). Effect grid (to +/-0.2), full outputs,
                  vectors from every source language + random directions. Scored later by judge_run.py.
                  -> gen_effect.jsonl
  --mode interp   Do emotion vectors add and subtract within a language?  (1-t)*A + t*B, and A+B
                  -> gen_interp.jsonl
  --mode mixed    mixed-language condition: lang1:A + lang2:B (and the swap), the same-language sums, and the
                  single vectors from both languages, on prompts in --langs (default en,bn). Which emotion
                  wins, and which language does the output end up in?  -> gen_mixed.jsonl

Usage: python scripts/xl/steer_gen.py --model <id> --mode window|effect|interp|mixed [--smoke]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from emoactsteer.xl.core import (chat_prompt, collapse_info, continuation_nll, generate, load_lm,
                                   scaled, steering)
from emoactsteer.xl import geometry as G
from emoactsteer.xl.data import CORE6, EMOTIONS, openings, task
from emoactsteer.xl.geometry import unit
from emoactsteer.xl.io import (base_parser, denoise_all, emotion_vectors_at, langs_of, load_acts, norms, out_dir,
                                 random_unit, save_json, save_jsonl, steer_layer, strengths)

WINDOW_GRID = "-1.0,-0.75,-0.5,-0.3,-0.2,-0.1,0,0.1,0.2,0.3,0.5,0.75,1.0"
EFFECT_GRID = "-0.2,-0.15,-0.1,-0.05,0,0.05,0.1,0.15,0.2"


def prompts_for(lm, lang, n_openings, test_half=True):
    ops = openings(lang, "test" if test_half else "dev")
    ops = ops[:n_openings] if n_openings else ops
    tmpl = task("continue")[lang]
    return [chat_prompt(lm, tmpl.format(opening=o)) for o in ops]


def score_collapse(lm, rows, batch_size, k_sd: float = 3.0):
    """
    Collapse = wrong alphabet, empty/repetitive, or garbled: the unsteered model finds the text far
    more surprising than its own unsteered outputs in that language (NLL > mean + k_sd * sd, at least +1.5 nats).
    """
    by_lang = {}
    for r in rows:
        by_lang.setdefault(r["lang"], []).append(r)
    for lang, rs in by_lang.items():
        prompts = prompts_for(lm, lang, None, test_half=True)
        nll = continuation_nll(lm, [prompts[r["prompt"]] for r in rs], [r["text"] for r in rs], batch_size)
        base = [x for r, x in zip(rs, nll) if r["strength"] == 0]
        mu, sd = float(np.mean(base)), float(np.std(base)) if len(base) > 1 else 0.0
        cut = mu + max(k_sd * sd, 1.5)
        for r, x in zip(rs, nll):
            r.update(collapse_info(r["text"], lang))
            r["nll"] = round(x, 3)
            r["garbled"] = x > cut
            r["collapsed"] = bool(r["collapsed"] or r["garbled"])


def run(lm, layer, norm, prompts, directions, grid, samples, max_new_tokens, batch_size, seed, meta):
    """directions: {name: unit vector or None (unsteered)}; returns rows."""
    rows = []
    for name, v in directions.items():
        for s in grid:
            if v is None and s != 0:
                continue
            vec = {} if (v is None or s == 0) else {layer: scaled(v, s, norm)}
            batch = [p for p in prompts for _ in range(samples)]
            with steering(lm, vec):
                outs = generate(lm, batch, max_new_tokens=max_new_tokens, batch_size=batch_size,
                                do_sample=samples > 1, seed=seed)
            for i, text in enumerate(outs):
                rows.append({**meta, "direction": name, "strength": s, "prompt": i // samples,
                             "sample": i % samples, "text": text})
    return rows


def main():
    p = base_parser(__doc__)
    p.add_argument("--mode", choices=["window", "effect", "interp", "mixed"], required=True)
    p.add_argument("--source-langs", default=None, help="effect mode: vector languages (default: all --langs)")
    p.add_argument("--emotions", default=",".join(CORE6))
    p.add_argument("--strengths", default=None)
    p.add_argument("--n-openings", type=int, default=None)
    p.add_argument("--samples", type=int, default=None, help="samples per opening (sampling if > 1)")
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--random-seeds", type=int, default=3)
    p.add_argument("--interp", default="afraid:calm,happy:sad,confident:nervous,hostile:loving", help="interp mode: comma-separated A:B pairs")
    p.add_argument("--mix-langs", default="en,bn", help="mixed mode: the two vector languages")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--random-kind", choices=["gaussian", "shuffled"], default="gaussian",
                   help="window mode: null directions. shuffled = an emotion vector built from the real stories with "
                        "shuffled emotion labels (stays in the activation subspace; Gemma's fair null)")
    p.add_argument("--out-suffix", default="", help="window/effect mode: suffix for the output files, e.g. _L12 for a non-chosen --layer")
    p.add_argument("--vectors-from", default=None,
                   help="effect mode: take the emotion vectors from this model's folder (e.g. the base model when "
                        "steering a LoRA fine-tune; used for the LoRA arms); norms stay the steered model's")
    p.add_argument("--native-only", action="store_true", help="effect mode: only the prompt language's own vectors (all 20 emotions)")
    p.add_argument("--native-and-en", action="store_true",
                   help="effect mode: only the prompt language's own vectors and English's (own and English vectors only)")
    args = p.parse_args()
    smoke = args.smoke
    d = out_dir(args.model, smoke)
    langs = langs_of(args)
    emotions = [e for e in args.emotions.split(",") if e]
    lm = load_lm(args.model, args.device, args.use_4bit, use_8bit=args.use_8bit)
    L = steer_layer(d, lm.n_layers, args.layer)
    nm = norms(d)[L]
    src_langs = [l for l in (args.source_langs or args.langs).split(",") if l]
    denoise = denoise_all(d, sorted(set(langs + src_langs)))
    vd = out_dir(args.vectors_from, smoke) if args.vectors_from else d
    vec = {l: emotion_vectors_at(vd, l, L, denoise_all(vd, sorted(set(langs + src_langs))) if args.vectors_from else denoise)
           for l in set(langs + src_langs)}
    rnd = {f"random:{r}": random_unit(lm.d_model, r) for r in range(args.random_seeds)}

    if args.mode == "window":
        grid = strengths(args.strengths or ("-1.0,-0.3,0,0.3,1.0" if smoke else WINDOW_GRID))
        samples = args.samples or (1 if smoke else 10)
        mnt = args.max_new_tokens or (16 if smoke else 48)
        rows = []
        for lang in langs:
            prompts = prompts_for(lm, lang, args.n_openings or (1 if smoke else None))
            dirs = {f"emotion:{e}": vec[lang].get(e) for e in emotions}
            if args.random_kind == "shuffled":
                a = load_acts(d, lang)
                basis = G.neutral_basis(a["neutral"][L].float()) if denoise else None
                for r in range(args.random_seeds):
                    sv = G.label_vectors(a["acts"][L].float(), G.shuffled_labels(a["emotion"], seed=100 + r), basis,
                                         EMOTIONS)
                    dirs[f"random:shuffled{r}"] = sv[EMOTIONS[r % len(EMOTIONS)]]
            else:
                dirs.update(rnd)
            rows += run(lm, L, nm, prompts, dirs, grid, samples, mnt, args.batch_size, args.seed,
                        {"lang": lang, "layer": L})
        score_collapse(lm, rows, args.batch_size)
        save_jsonl(rows, d / f"window_items{args.out_suffix}.jsonl")
        summ = {"layer": L, "grid": grid, "langs": {}}
        for lang in langs:
            per = {}
            for kind in ("emotion", "random"):
                rs = [r for r in rows if r["lang"] == lang and r["direction"].startswith(kind)]
                rate = {s: float(np.mean([r["collapsed"] for r in rs if r["strength"] == s])) for s in grid}
                ok = [abs(s) for s in grid if rate[s] <= 0.2]
                # window = largest |s| such that every strength with |strength| <= it collapses <= 20%
                window = 0.0
                for s in sorted({abs(x) for x in grid}):
                    if all(rate[x] <= 0.2 for x in grid if abs(x) <= s):
                        window = s
                taken_over = {}
                for r in rs:
                    if r["collapsed"] and r["dominant"]:
                        taken_over[r["dominant"]] = taken_over.get(r["dominant"], 0) + 1
                per[kind] = {"collapse_rate": rate, "window": window, "collapsed_into": taken_over}
            summ["langs"][lang] = per
        save_json(summ, d / f"window_summary{args.out_suffix}.json")

    elif args.mode == "effect":
        grid = strengths(args.strengths or ("-0.2,0,0.2" if smoke else EFFECT_GRID))
        samples = args.samples or (1 if smoke else 2)
        mnt = args.max_new_tokens or (24 if smoke else 160)
        rows = []
        for lang in langs:
            prompts = prompts_for(lm, lang, args.n_openings or (1 if smoke else None))
            dirs = {"none": None}
            for s_lang in ([lang] if args.native_only else sorted({lang, "en"}) if args.native_and_en else src_langs):
                dirs.update({f"vec:{s_lang}:{e}": vec[s_lang].get(e) for e in emotions})
            dirs.update(rnd)
            rows += run(lm, L, nm, prompts, dirs, grid, samples, mnt, args.batch_size, args.seed,
                        {"lang": lang, "layer": L})
            save_jsonl(rows, d / f"gen_effect{args.out_suffix}.raw.jsonl")  # checkpoint after each language (unscored)
        score_collapse(lm, rows, args.batch_size)
        save_jsonl(rows, d / f"gen_effect{args.out_suffix}.jsonl")

    elif args.mode == "mixed":
        # mixed-language: x:A + y:B and y:A + x:B (rescaled to the same strength), the same-language sums
        # x:A + x:B and y:A + y:B, and the four single vectors, on prompts in every --langs language
        x, y = args.mix_langs.split(",")
        grid = strengths(args.strengths or ("0.2" if smoke else "0.1,0.2"))
        samples, mnt = args.samples or (1 if smoke else 5), args.max_new_tokens or (24 if smoke else 160)
        rows = []
        for lang in langs:
            prompts = prompts_for(lm, lang, args.n_openings or (1 if smoke else None))
            rows += run(lm, L, nm, prompts, {"none": None}, [0], samples, mnt, args.batch_size, args.seed,
                        {"lang": lang, "layer": L, "pair": "none"})
            for pair in args.interp.split(","):
                a, b = pair.split(":")
                dirs = {f"mixed:{x}:{a}+{y}:{b}": unit(vec[x][a] + vec[y][b]),
                        f"mixed:{y}:{a}+{x}:{b}": unit(vec[y][a] + vec[x][b]),
                        f"same:{x}:{a}+{b}": unit(vec[x][a] + vec[x][b]),
                        f"same:{y}:{a}+{b}": unit(vec[y][a] + vec[y][b])}
                dirs.update({f"single:{l}:{e}": vec[l][e] for l in (x, y) for e in (a, b)})
                rows += run(lm, L, nm, prompts, dirs, grid, samples, mnt, args.batch_size, args.seed,
                            {"lang": lang, "layer": L, "pair": pair})
            save_jsonl(rows, d / "gen_mixed.raw.jsonl")  # checkpoint after each language (unscored)
        score_collapse(lm, rows, args.batch_size)
        save_jsonl(rows, d / "gen_mixed.jsonl")

    else:
        # within-language algebra: for each pair A:B, interpolation (1-t)A + tB, the sum A+B and the
        # difference A-B (all rescaled to the same strength), plus unsteered rows for the baseline
        grid = strengths(args.strengths or ("0.2" if smoke else "0.1,0.2"))
        rows = []
        for lang in langs:
            prompts = prompts_for(lm, lang, args.n_openings or (1 if smoke else None))
            rows += run(lm, L, nm, prompts, {"none": None}, [0], args.samples or (1 if smoke else 5),
                        args.max_new_tokens or (24 if smoke else 160), args.batch_size, args.seed,
                        {"lang": lang, "layer": L, "pair": "none"})
            for pair in args.interp.split(","):
                a, b = pair.split(":")
                va, vb = vec[lang][a], vec[lang][b]
                dirs = {f"interp:{t}": unit((1 - t) * va + t * vb) for t in (0, 0.25, 0.5, 0.75, 1.0)}
                dirs[f"sum:{a}+{b}"] = unit(va + vb)
                dirs[f"diff:{a}-{b}"] = unit(va - vb)
                rows += run(lm, L, nm, prompts, dirs, grid, args.samples or (1 if smoke else 5),
                            args.max_new_tokens or (24 if smoke else 160), args.batch_size, args.seed,
                            {"lang": lang, "layer": L, "pair": pair})
        score_collapse(lm, rows, args.batch_size)
        save_jsonl(rows, d / "gen_interp.jsonl")


if __name__ == "__main__":
    main()
