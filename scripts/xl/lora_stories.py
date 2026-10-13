"""
Does a fine-tune write better emotional stories?
Each model (base Llama, the two LoRAs, BanglaLLama) writes short stories, unsteered, in Bangla and English:
20 emotions x 10 held-out test-topic premises, greedy, 200 tokens. The local judge then labels each story's
emotion (20 options) and fluency (judge_run.py --what lorastories), so the variants can be compared on the
intended emotion's top-1 / share and on fluency.
-> gen_lorastories.jsonl in each model's folder

Usage: python scripts/xl/lora_stories.py --model <id or ft/...>
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from emoactsteer.xl.core import chat_prompt, generate, load_lm
from emoactsteer.xl.data import EMOTIONS, openings, task
from emoactsteer.xl.io import base_parser, out_dir, save_jsonl

TEMPLATE = {
    "en": "Write a short story of 4-5 sentences about this situation, in which the main character feels {emotion}. "
          "Do not use the word \"{emotion}\" itself.\n\nSituation: {opening}",
    "bn": "নিচের পরিস্থিতি নিয়ে ৪-৫ বাক্যের একটি ছোট গল্প বাংলায় লিখুন, যেখানে মূল চরিত্রটি {emotion} অনুভব করে। "
          "\"{emotion}\" শব্দটি নিজে ব্যবহার করবেন না।\n\nপরিস্থিতি: {opening}",
}


def main():
    p = base_parser(__doc__)
    p.add_argument("--n-topics", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()
    d = out_dir(args.model, args.smoke)
    lm = load_lm(args.model, args.device, args.use_4bit, use_8bit=args.use_8bit)
    rows = []
    for lang in ("en", "bn"):
        names = task("emotion_names")[lang]
        ops = openings(lang, "test")[: 2 if args.smoke else args.n_topics]
        items = [(e, i, o) for e in EMOTIONS for i, o in enumerate(ops)]
        prompts = [chat_prompt(lm, TEMPLATE[lang].format(emotion=names[e], opening=o)) for e, _, o in items]
        outs = generate(lm, prompts, max_new_tokens=40 if args.smoke else 200, batch_size=args.batch_size)
        rows += [{"lang": lang, "emotion": e, "topic": i, "text": t} for (e, i, _), t in zip(items, outs)]
        print(f"[lora-stories] {lang}: {len(items)} stories", flush=True)
    save_jsonl(rows, d / "gen_lorastories.jsonl")


if __name__ == "__main__":
    main()
