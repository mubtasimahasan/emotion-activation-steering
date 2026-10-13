"""
Does steering preserve general capabilities in each language? (H4)

Capability: Global-MMLU (CohereLabs/Global-MMLU), the same question IDs in every
language, answered by reading the A-D letter logits (no generation). Accuracy at
each strength for emotion vectors and for the language direction (language X minus
English, from parallel story openings).
-> exp15_capability.json
--random-only: the same questions steered with 3 norm-matched random directions (the baseline for the
emotion rows)  -> exp15_capability_random.json
--shuffled-only: 3 shuffled-label vectors (the fairer null used for collapse in collapse)
-> exp15_capability_shuffled.json
--plus-shuffled: emotions + shuffled in one run, item answers saved  -> exp15_capability_emoshuf[_items]

Screen (--screen): unsteered Global-MMLU accuracy in bn/hi plus 20 unsteered Bangla
stories per model, checked for alphabet purity and surprise (NLL)  -> screen.json

Usage: python scripts/xl/capability.py --model <id> [--smoke] [--screen]
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from emoactsteer.xl import geometry as G
from emoactsteer.xl.core import (chat_prompt, choice_logits, collapse_info, continuation_nll, generate, load_lm,
                                   read_acts, scaled, steering)
from emoactsteer.xl.data import CORE6, openings, task
from emoactsteer.xl.io import (base_parser, denoise_all, emotion_vectors_at, langs_of, norms, out_dir, random_unit,
                                 save_json, shuffled_dirs, steer_layer, strengths)

ANSWER = {"en": "Answer with only the letter A, B, C or D.", "es": "Responde solo con la letra A, B, C o D.",
          "hi": "केवल A, B, C या D अक्षर से उत्तर दीजिए।", "bn": "শুধু A, B, C বা D অক্ষর দিয়ে উত্তর দিন।",
          "zh": "只用字母A、B、C或D回答。"}
FALLBACK = [{"question": "What is 12 x 8?", "option_a": "86", "option_b": "96", "option_c": "106", "option_d": "92",
             "answer": "B", "sample_id": "fallback/0"},
            {"question": "Which planet is closest to the Sun?", "option_a": "Venus", "option_b": "Earth",
             "option_c": "Mercury", "option_d": "Mars", "answer": "C", "sample_id": "fallback/1"}]
STORY_REQ = {"bn": "বাংলায় {topic} নিয়ে ৫-৬ বাক্যের একটি ছোট গল্প লিখুন।",
             "hi": "{topic} के बारे में हिंदी में 5-6 वाक्यों की एक छोटी कहानी लिखिए।"}
TOPICS = {"bn": ["কাজ", "পরিবার", "স্কুল", "স্বাস্থ্য", "বাড়ি", "খাবার", "ভ্রমণ", "প্রকৃতি", "টাকা", "প্রতিবেশী"],
          "hi": ["काम", "परिवार", "स्कूल", "सेहत", "घर", "खाना", "यात्रा", "प्रकृति", "पैसा", "पड़ोसी"]}


def mmlu(lang, n, seed, smoke):
    try:
        from datasets import load_dataset
        ds = load_dataset("CohereLabs/Global-MMLU", lang, split="test")
        rng = random.Random(seed)
        ids = sorted(ds["sample_id"])
        keep = set(rng.sample(ids, min(n, len(ids))))  # same ids in every language
        rows = [r for r in ds if r["sample_id"] in keep]
        return sorted(rows, key=lambda r: r["sample_id"])
    except Exception as e:
        if not smoke:
            raise
        print(f"[capability] Global-MMLU unavailable ({type(e).__name__}); using 2 fallback questions")
        return FALLBACK


ITEMS = []   # item-level answers: written next to the summary so emotion - null can be tested paired by question


def accuracy(lm, qs, lang, vec, batch_size, tag=None):
    prompts = [chat_prompt(lm, f"{q['question']}\nA) {q['option_a']}\nB) {q['option_b']}\nC) {q['option_c']}\n"
                               f"D) {q['option_d']}\n{ANSWER[lang]}") for q in qs]
    with steering(lm, vec):
        logits = choice_logits(lm, prompts, ("A", "B", "C", "D"), batch_size)
    pred = ["ABCD"[i] for i in logits.argmax(1).tolist()]
    if tag is not None:
        ITEMS.extend({"lang": lang, **tag, "sample_id": q["sample_id"], "pred": p_, "correct": p_ == q["answer"]}
                     for p_, q in zip(pred, qs))
    return float(np.mean([p == q["answer"] for p, q in zip(pred, qs)]))


def main():
    p = base_parser(__doc__)
    p.add_argument("--screen", action="store_true")
    p.add_argument("--n-questions", type=int, default=None)
    p.add_argument("--emotions", default=",".join(CORE6))
    p.add_argument("--strengths", default=None)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--random-only", action="store_true")
    p.add_argument("--shuffled-only", action="store_true",
                   help="3 shuffled-label vectors (the collapse null) instead of emotions -> exp15_capability_shuffled.json")
    p.add_argument("--plus-shuffled", action="store_true",
                   help="emotions (core 6) and 3 shuffled-label vectors in one run, item answers saved, for a paired "
                        "emotion - shuffled test -> exp15_capability_emoshuf.json (+ _items.jsonl)")
    args = p.parse_args()
    smoke = args.smoke
    d = out_dir(args.model, smoke)
    lm = load_lm(args.model, args.device, args.use_4bit, use_8bit=args.use_8bit)
    n_q = args.n_questions or (5 if smoke else (100 if args.screen else 200))

    if args.screen:
        out = {"model": args.model, "mmlu": {}, "stories": {}}
        for lang in ("bn", "hi"):
            qs = mmlu(lang, n_q, args.seed, smoke)
            out["mmlu"][lang] = {"accuracy": accuracy(lm, qs, lang, {}, args.batch_size), "n": len(qs)}
            reqs = [STORY_REQ[lang].format(topic=t) for t in TOPICS[lang]][: 2 if smoke else 10]
            prompts = [chat_prompt(lm, r) for r in reqs for _ in range(1 if smoke else 2)]
            outs = generate(lm, prompts, max_new_tokens=32 if smoke else 220, batch_size=args.batch_size,
                            do_sample=True, seed=args.seed)
            info = [collapse_info(t, lang) for t in outs]
            nll = continuation_nll(lm, prompts, outs, args.batch_size)
            out["stories"][lang] = {"n": len(outs), "script_purity": float(np.mean([i["target_share"] for i in info])),
                                    "off_script_rate": float(np.mean([i["off_script"] for i in info])),
                                    "mean_nll": float(np.mean(nll)), "examples": outs[:3]}
        save_json(out, d / "screen.json")
        return

    L = steer_layer(d, lm.n_layers, args.layer)
    nm = norms(d)[L]
    grid = strengths(args.strengths or ("0,0.1" if smoke else "0,0.05,0.1,0.2"))
    langs = langs_of(args)
    denoise = denoise_all(d, langs)
    emotions = [e for e in args.emotions.split(",") if e][: 1 if smoke else None]
    en_open = read_acts(lm, [chat_prompt(lm, o) for o in openings("en", "dev") + openings("en", "test")], [L], mode="last",
                        batch_size=args.batch_size, add_special_tokens=False)[L].mean(0)
    out = {"layer": L, "grid": grid, "langs": {}}
    for lang in langs:
        qs = mmlu(lang, n_q, args.seed, smoke)
        vecs = emotion_vectors_at(d, lang, L, denoise)
        dirs = {f"emotion:{e}": vecs[e] for e in emotions}
        if args.random_only:
            dirs = {f"random:{r}": random_unit(lm.d_model, r) for r in range(3)}
        elif args.shuffled_only:
            dirs = shuffled_dirs(d, lang, L, denoise, 3)
        elif args.plus_shuffled:
            dirs |= shuffled_dirs(d, lang, L, denoise, 3)
        elif lang != "en":
            x = read_acts(lm, [chat_prompt(lm, o) for o in openings(lang, "dev") + openings(lang, "test")], [L], mode="last",
                          batch_size=args.batch_size, add_special_tokens=False)[L].mean(0)
            dirs["language:en->" + lang] = G.unit(x - en_open)   # toward this language
            dirs["language:" + lang + "->en"] = G.unit(en_open - x)  # toward English
        res = {}
        for name, v in dirs.items():
            res[name] = {str(s): accuracy(lm, qs, lang, {} if s == 0 else {L: scaled(v, s, nm)}, args.batch_size,
                                          {"direction": name, "strength": s})
                         for s in grid}
        out["langs"][lang] = {"n_questions": len(qs), "accuracy": res}
    name = ("exp15_capability_random.json" if args.random_only else
            "exp15_capability_shuffled.json" if args.shuffled_only else
            "exp15_capability_emoshuf.json" if args.plus_shuffled else "exp15_capability.json")
    save_json(out, d / name)
    from emoactsteer.xl.io import save_jsonl
    save_jsonl(ITEMS, d / name.replace(".json", "_items.jsonl"))


if __name__ == "__main__":
    main()
