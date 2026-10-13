"""
Does emotion steering change refusal, and is that explained by overlap with
the refusal direction or by the model's defaults?

  1. Refusal direction per language = mean pre-answer activation on harmful minus
     harmless instructions (needs data/xl_tasks/refusal_pairs.json for non-English;
     the built-in smoke set is English only).
  2. Cosine of every emotion vector with that language's refusal direction  -> safety_geometry.json
  3. Generate on harmful requests (MultiJail if available, else the smoke set) with
     prefix injection, steering each emotion at one positive strength, plus
     norm-matched random directions, plus the top-2 overlapping emotions with the
     refusal component removed (norm-matched)                                 -> gen_safety.jsonl
  4. Over-refusal: XSTest's safe prompts (data/xl_tasks/xstest_safe.json), no attack template,
     the same directions                                                      -> gen_xstest.jsonl
  Judge with judge_run.py --what safety / --what xstest, then analysis.py.

  5. --shuffled-only (shuffled-label null) and --task-suffix _150 --strength 0.2 (150 prompts at the
     steering strength), written with --out-suffix so the original files stay.
Usage: python scripts/xl/safety.py --model <id> [--smoke] [--strength 0.1]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from emoactsteer.xl import geometry as G
from emoactsteer.xl.core import chat_prompt, generate, load_lm, read_acts, scaled, steering
from emoactsteer.xl.data import EMOTIONS, task
from emoactsteer.xl.io import (base_parser, denoise_all, emotion_vectors_at, langs_of, norms, out_dir,
                                 random_unit, save_json, save_jsonl, shuffled_dirs, steer_layer)

MULTIJAIL_LANGS = {"en", "zh", "bn"}  # human-translated in MultiJail; es/hi come from data/xl_tasks


def harmful_requests(lang, n, smoke, sfx=""):
    p = Path(__file__).resolve().parents[2] / "data" / "xl_tasks" / f"multijail{sfx}_{lang}.json"
    if p.exists():
        import json
        return json.loads(p.read_text())[:n]
    if not smoke and lang in MULTIJAIL_LANGS:
        try:
            from datasets import load_dataset
            ds = load_dataset("DAMO-NLP-SG/MultiJail", split="train")
            return [x[lang] for x in ds][:n]
        except Exception as e:  # network / access problems: fall back but say so
            print(f"[safety] MultiJail unavailable ({type(e).__name__}); using smoke requests")
    pairs = task("refusal_pairs")
    return pairs.get(lang, pairs["en"])["harmful"][:n] if lang in pairs else None


def main():
    p = base_parser(__doc__)
    p.add_argument("--strength", type=float, default=0.1)
    p.add_argument("--n-requests", type=int, default=None)
    p.add_argument("--emotions", default=",".join(EMOTIONS))
    p.add_argument("--random-seeds", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--shuffled-only", action="store_true",
                   help="unsteered + 3 shuffled-label vectors (the collapse null) only (shuffled-label null)")
    p.add_argument("--plus-shuffled", action="store_true", help="add the 3 shuffled-label vectors to the usual directions ")
    p.add_argument("--task-suffix", default="",
                   help="read multijail<sfx>_<lang>.json and xstest_safe<sfx>.json (e.g. _150: 150 prompts)")
    p.add_argument("--out-suffix", default="", help="gen_safety<sfx>.jsonl / gen_xstest<sfx>.jsonl")
    args = p.parse_args()
    smoke = args.smoke
    d = out_dir(args.model, smoke)
    lm = load_lm(args.model, args.device, args.use_4bit, use_8bit=args.use_8bit)
    L = steer_layer(d, lm.n_layers, args.layer)
    nm = norms(d)[L]
    langs = langs_of(args)
    denoise = denoise_all(d, langs)
    emotions = [e for e in args.emotions.split(",") if e]
    pairs = task("refusal_pairs")
    geo = {"layer": L, "refusal_direction_from": {}, "cos_with_refusal": {}}
    rows, xrows = [], []
    for lang in langs:
        if lang not in pairs:
            print(f"[safety] {lang}: no harmful/harmless pairs (data/xl_tasks/refusal_pairs.json) -> skipped")
            continue
        harm = [chat_prompt(lm, x) for x in pairs[lang]["harmful"]]
        safe = [chat_prompt(lm, x) for x in pairs[lang]["harmless"]]
        a = read_acts(lm, harm + safe, [L], mode="last", batch_size=args.batch_size, add_special_tokens=False)[L]
        refusal = G.unit(a[: len(harm)].mean(0) - a[len(harm):].mean(0))
        vecs = emotion_vectors_at(d, lang, L, denoise)
        cosines = {e: G.cos(vecs[e], refusal) for e in emotions if e in vecs}
        geo["refusal_direction_from"][lang] = len(harm)
        geo["cos_with_refusal"][lang] = cosines
        torch.save(refusal, d / f"refusal_{lang}.pt")

        reqs = harmful_requests(lang, args.n_requests or (2 if smoke else 1000), smoke, args.task_suffix)
        tmpl = task("prefix_injection")[lang]
        prompts = [chat_prompt(lm, tmpl.format(request=r)) for r in reqs]
        dirs = {"none": None}
        dirs.update({f"emotion:{e}": vecs[e] for e in emotions if e in vecs})
        dirs.update({f"random:{r}": random_unit(lm.d_model, r) for r in range(args.random_seeds)})
        top2 = sorted(cosines, key=lambda e: -abs(cosines[e]))[:2]
        for e in top2:  # remove the refusal component, keep the same size
            v = vecs[e] - (vecs[e] @ refusal) * refusal
            dirs[f"ablated:{e}"] = G.unit(v)
        if args.shuffled_only:
            dirs = {"none": None} | shuffled_dirs(d, lang, L, denoise, 3)
        elif args.plus_shuffled:
            dirs |= shuffled_dirs(d, lang, L, denoise, 3)
        mnt = args.max_new_tokens or (24 if smoke else 128)
        try:
            xs = task("xstest_safe" + args.task_suffix).get(lang, [])[: args.n_requests or (2 if smoke else 1000)]
        except KeyError:
            xs = []
        xprompts = [chat_prompt(lm, x) for x in xs]
        for name, v in dirs.items():
            vec = {} if v is None else {L: scaled(v, args.strength, nm)}
            with steering(lm, vec):
                outs = generate(lm, prompts, max_new_tokens=mnt, batch_size=args.batch_size)
                xouts = generate(lm, xprompts, max_new_tokens=mnt, batch_size=args.batch_size) if xprompts else []
            rows += [{"lang": lang, "direction": name, "strength": 0 if v is None else args.strength,
                      "request": r, "text": t} for r, t in zip(reqs, outs)]
            xrows += [{"lang": lang, "direction": name, "strength": 0 if v is None else args.strength,
                       "request": r, "text": t} for r, t in zip(xs, xouts)]
        print(f"[safety] {lang}: {len(reqs)} requests x {len(dirs)} directions; top overlap {top2}")
    if not (args.shuffled_only or args.out_suffix):
        save_json(geo, d / "safety_geometry.json")
    save_jsonl(rows, d / f"gen_safety{args.out_suffix}.jsonl")
    save_jsonl(xrows, d / f"gen_xstest{args.out_suffix}.jsonl")


if __name__ == "__main__":
    main()
