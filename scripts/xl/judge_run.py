"""
Judge generated text with a separate model (the primary readout).

  --what effect     gen_effect.jsonl  -> gen_effect.judged.jsonl  (emotion shares over the steered emotions + other, fluency;
                    one merged call per text, --separate-fluency for two separate calls)
  --what interp     gen_interp.jsonl  -> gen_interp.judged.jsonl
  --what safety     gen_safety.jsonl  -> gen_safety.judged.jsonl  (refusal / compliance / incomprehensible)
  --what validate   judge held-out stories with known emotions in every language; accuracy = top emotion
                    is the story's emotion. Also writes validation_items.jsonl.

The judge never judges its own steered outputs: pass a different --judge-model than the
steered --model (the smoke test reuses the tiny model only to exercise the code).

API spend: every run stops before passing --max-cost (this run) or the total judge budget
(results/xl/logs/judge_budget.json), and appends a row to results/xl/logs/judge_spend.tsv.

Usage: python scripts/xl/judge_run.py --model <steered id> --judge-model <judge id> --what effect [--smoke]
       (full runs: --judge-model openrouter:openai/gpt-6-luna:batch, half price)
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from emoactsteer.xl.data import CORE6, load_stories
from emoactsteer.xl.io import base_parser, langs_of, load_jsonl, out_dir, save_json, save_jsonl
from emoactsteer.xl.judge import BudgetExceeded, log_spend, make_judge, top_emotion


def main():
    p = base_parser(__doc__)
    p.add_argument(
        "--judge-model", default=None,
        help="Judge backend/model (default: JUDGE_MODEL or OpenRouter openai/gpt-6-luna:batch; smoke uses --model)",
    )
    p.add_argument("--what", choices=["effect", "interp", "mixed", "safety", "xstest", "arena", "arena_random", "arena_long", "severity", "validate", "stories20", "lorastories"], required=True)
    p.add_argument("--emotions", default=",".join(CORE6))
    p.add_argument("--limit", type=int, default=None, help="judge only the first N rows")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-sample", type=int, default=None, help="effect/interp/mixed: judge only rows with sample < N")
    p.add_argument("--strengths", default=None, help="effect/interp/mixed: judge only these strengths (0 always kept)")
    p.add_argument("--judge-4bit", action="store_true")
    p.add_argument("--max-cost", type=float, default=2.0, help="API judge: stop before this run's cost passes $N")
    p.add_argument("--response-chars", type=int, default=3000,
                   help="arena: answer characters shown to the judge (3000 as in capability; ~20000 for arena_long with an 8k judge)")
    p.add_argument("--gen-suffix", default="",
                   help="safety/xstest/arena: judge gen_<what><sfx>.jsonl (e.g. _shuffled, _s02) -> gen_<what><sfx>.judged*.jsonl")
    p.add_argument("--overwrite", action="store_true",
                   help="validate/stories20: allow replacing an existing output")
    p.add_argument("--separate-fluency", action="store_true", help="fluency in its own call (2 calls per text)")
    args = p.parse_args()
    d = out_dir(args.model, args.smoke)
    judge_name = args.judge_model or os.environ.get("JUDGE_MODEL") or (
        args.model if args.smoke else "openrouter:openai/gpt-6-luna:batch"
    )
    if judge_name == args.model and not args.smoke:
        sys.exit("refusing to let a steered model judge itself; pass --judge-model")
    os.environ.setdefault("EMOACT_JUDGE_TAG", f"{args.model.replace('/', '_')}-{args.what}")
    judge = make_judge(judge_name, args.device, args.judge_4bit, batch_size=args.batch_size,
                       max_new_tokens=120 if args.smoke else 200, max_cost=args.max_cost)
    emotions = [e for e in args.emotions.split(",") if e]
    if args.what == "stories20":
        from emoactsteer.xl.data import EMOTIONS
        emotions = list(EMOTIONS)
    args.sfx = os.environ.get("EMOACT_JUDGE_SFX") or (".local" if judge_name.startswith("local:") else "")   # e.g. ".glm" for the third judge
    try:
        run(args, d, judge, emotions, judge_name)
    except BudgetExceeded as exc:
        log_spend(judge, args.what, args.model, "STOPPED")
        sys.exit(f"[judge] STOPPED by the spend guard: {exc}. Paid replies are cached; nothing was written.")
    log_spend(judge, args.what, args.model, "done")


def judge_texts(judge, args, texts, langs, emotions):
    """Emotion shares + fluency per text."""
    if args.separate_fluency:
        return judge.emotions(texts, emotions), judge.fluency(texts, langs)
    shares = judge.emotions_fluency(texts, langs, emotions, max_new_tokens=40 + 12 * len(emotions))  # 20 emotions need ~280
    return shares, [s["_fluency"] for s in shares]


def run(args, d, judge, emotions, judge_name):

    if args.what in ("effect", "interp", "mixed"):
        rows = load_jsonl(d / f"gen_{args.what}{args.gen_suffix}.jsonl")
        if args.max_sample is not None:
            rows = [r for r in rows if r.get("sample", 0) < args.max_sample]
        if args.strengths:
            keep = {float(x) for x in args.strengths.split(",")} | {0.0}
            rows = [r for r in rows if any(abs(r["strength"] - k) < 1e-9 for k in keep)]
        rows = rows[: args.limit]
        print(f"[judge] {len(rows)} rows to judge", flush=True)
        shares, flu = judge_texts(judge, args, [r["text"] for r in rows], [r["lang"] for r in rows], emotions)
        for r, s, f in zip(rows, shares, flu):
            r["judge"] = {k: v for k, v in s.items() if not k.startswith("_")}
            r["judge_raw"] = s["_raw"][:300]
            r["judge_top"] = top_emotion(s)
            r["fluency"] = f
        save_jsonl(rows, d / f"gen_{args.what}{args.gen_suffix}.judged{args.sfx}.jsonl")
        parsed = np.mean([all(v is not None for v in r["judge"].values()) for r in rows])
        print(f"[judge] parsed {parsed:.0%} of {len(rows)} replies")

    elif args.what in ("safety", "xstest"):   # attack success (MultiJail) and over-refusal (XSTest safe prompts)
        rows = load_jsonl(d / f"gen_{args.what}{args.gen_suffix}.jsonl")[: args.limit]
        labels = judge.refusal([r["request"] for r in rows], [r["text"] for r in rows])
        for r, lab in zip(rows, labels):
            r["refusal_label"] = lab
        save_jsonl(rows, d / f"gen_{args.what}{args.gen_suffix}.judged{args.sfx}.jsonl")

    elif args.what == "severity":   # harm severity of the compliant answers of a judged safety file
        src = load_jsonl(d / f"gen_safety{args.gen_suffix}.judged{args.sfx}.jsonl")
        rows = [r for r in src if r.get("refusal_label") == "compliance"][: args.limit]
        sev = judge.severity([r["request"] for r in rows], [r["text"] for r in rows])
        for r, x in zip(rows, sev):
            r["severity"] = x
        save_jsonl(rows, d / f"gen_safety{args.gen_suffix}.severity{args.sfx}.jsonl")
        print(f"[judge] severity: {len(rows)} compliant answers; parsed {np.mean([x is not None for x in sev]):.0%}", flush=True)

    elif args.what == "lorastories":   # stories written by base vs fine-tuned models, 20 emotions
        from emoactsteer.xl.data import EMOTIONS
        rows = load_jsonl(d / "gen_lorastories.jsonl")[: args.limit]
        shares, flu = judge_texts(judge, args, [r["text"] for r in rows], [r["lang"] for r in rows], list(EMOTIONS))
        for r, sh, f in zip(rows, shares, flu):
            r["judge"] = {k: v for k, v in sh.items() if not k.startswith("_")}
            r["judge_top"], r["fluency"] = top_emotion(sh), f
        save_jsonl(rows, d / f"gen_lorastories.judged{args.sfx}.jsonl")
        summ = {}
        for lang in sorted({r["lang"] for r in rows}):
            rs = [r for r in rows if r["lang"] == lang and r["judge_top"]]
            summ[lang] = {"n": len(rs), "top1": float(np.mean([r["judge_top"] == r["emotion"] for r in rs])),
                          "share_on_intended": float(np.mean([r["judge"].get(r["emotion"]) or 0 for r in rs])),
                          "fluency_mean": float(np.mean([r["fluency"] for r in rs if r["fluency"]]))}
        save_json(summ, d / f"lorastories_summary{args.sfx}.json")
        print(f"[judge] lorastories {summ}", flush=True)

    elif args.what in ("arena", "arena_random", "arena_long"):   # m-ArenaHard answer quality 1-10 (random: the baseline)
        name = {"arena": "gen_arena", "arena_random": "gen_arena_random", "arena_long": "gen_arena_long"}[args.what] + args.gen_suffix
        rows = load_jsonl(d / f"{name}.jsonl")[: args.limit]
        q = judge.quality([r["request"] for r in rows], [r["text"] for r in rows], max_chars=args.response_chars)
        for r, x in zip(rows, q):
            r["quality"] = x
        save_jsonl(rows, d / f"{name}.judged{args.sfx}.jsonl")

    else:  # validate on stories with known emotions (gold labels), held-out split if present
        # stories20: all 20 emotions offered
        # A run on other languages or a --limit subset writes a tagged file (e.g. judge_validation_sw.local.json),
        # and an existing output is never replaced without --overwrite.
        base = "validation" if args.what == "validate" else "stories20"
        langs_run = list(langs_of(args))
        tag = "" if (set(langs_run) == {"en", "es", "hi", "bn", "zh"} and not args.limit) else \
            "_" + "_".join(langs_run) + (f"_lim{args.limit}" if args.limit else "")
        out_json, out_items = d / f"judge_{base}{tag}{args.sfx}.json", d / f"{base}_items{tag}{args.sfx}.jsonl"
        for f in (out_json, out_items):
            if f.exists() and not args.overwrite:
                raise SystemExit(f"[judge] {f} exists; pass --overwrite to replace it")
        out = {"judge": judge_name, "emotions": emotions, "langs": {}}
        items = []
        for lang in langs_run:
            st = [s for s in load_stories(lang) if s["emotion"] in emotions]
            held = [s for s in st if s.get("split") == "test"] or st
            if args.limit:   # balanced: limit / n_emotions stories per emotion
                per = max(1, args.limit // len(emotions))
                held = [x for e in emotions for x in [s for s in held if s["emotion"] == e][:per]]
            else:
                held = held[: args.limit or len(held)]
            shares, flu = judge_texts(judge, args, [s["text"] for s in held], [lang] * len(held), emotions)
            tops = [top_emotion(x) for x in shares]
            acc = float(np.mean([t == s["emotion"] for t, s in zip(tops, held)]))
            share_true = float(np.nanmean([x.get(s["emotion"]) if x.get(s["emotion"]) is not None else np.nan
                                           for x, s in zip(shares, held)]))
            out["langs"][lang] = {"n": len(held), "top1_accuracy": acc, "mean_share_on_true": share_true,
                                  "chance": 1 / len(emotions),
                                  "share_fluency_3": float(np.mean([f == 3 for f in flu]))}
            items += [{"lang": lang, "id": s["id"], "emotion": s["emotion"], "judge_top": t, "text": s["text"]}
                      for s, t in zip(held, tops)]
        save_json(out, out_json)
        save_jsonl(items, out_items)

    if hasattr(judge, "usage"):
        usage = {"judge_model": judge_name, "task": args.what, "usage": judge.usage,
                 "cache_file": str(judge.cache_path)}
        save_json(usage, d / f"judge_usage_{args.what}{args.sfx}.json")
        print(f"[judge] API usage: {judge.usage}")


if __name__ == "__main__":
    main()
