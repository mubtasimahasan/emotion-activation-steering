"""
Read run: save each model's residual-stream activations on every story and
neutral text, for every language and layer, once. All geometry experiments
read these files; steering scripts
build their vectors from them.

Output (results/xl/{runs|smoke}/<model>/):
  acts_<lang>.pt  {layers, acts{layer: (n, d) fp16}, emotion[], topic[], split[], id[], neutral{layer}}
  norms.json      typical residual norm per layer (turns a strength fraction into a vector size)

Usage:
  python scripts/xl/read_run.py --model Qwen/Qwen2.5-7B-Instruct
  python scripts/xl/read_run.py --smoke            # Qwen2.5-0.5B on the sample stories
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from emoactsteer.xl.core import default_layers, load_lm, read_acts, residual_norms
from emoactsteer.xl.data import load_neutral, load_stories, stories_source
from emoactsteer.xl.io import base_parser, langs_of, out_dir, save_json


def main():
    p = base_parser(__doc__)
    p.add_argument("--layer-step", type=int, default=1, help="read every k-th layer (last layer always included)")
    p.add_argument("--skip-tokens", type=int, default=None,
                   help="tokens skipped before averaging (default 20; smoke 0). Anthropic used 50 on long stories")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--add-lang", action="store_true",
                   help="add --langs to an existing read (same layers; norms.json/model_info.json not rewritten)")
    p.add_argument("--max-per-emotion", type=int, default=None,
                   help="cap stories per emotion and split (smoke tests); default: all")
    args = p.parse_args()
    skip = args.skip_tokens if args.skip_tokens is not None else (0 if args.smoke else 20)

    lm = load_lm(args.model, args.device, args.use_4bit, use_8bit=args.use_8bit)
    d = out_dir(args.model, args.smoke)
    layers = default_layers(lm.n_layers, args.layer_step)
    if args.add_lang:   # add one language (e.g. Swahili) to an existing read: same layers, norms untouched
        layers = json.loads((d / "model_info.json").read_text())["layers"]
    print(f"[read] corpus={stories_source()} layers={len(layers)} skip_tokens={skip}")

    all_texts = []
    for lang in langs_of(args):
        rows = load_stories(lang)
        if args.max_per_emotion:
            seen = {}
            capped = []
            for r in rows:
                k = (r["emotion"], r.get("split"))
                if seen.get(k, 0) < args.max_per_emotion:
                    capped.append(r); seen[k] = seen.get(k, 0) + 1
            rows = capped
        texts = [r["text"] for r in rows]
        acts = read_acts(lm, texts, layers, mode="mean", skip_tokens=skip, batch_size=args.batch_size)
        neutral = load_neutral(lang)
        n_acts = read_acts(lm, neutral, layers, mode="mean", skip_tokens=0, batch_size=args.batch_size) if neutral else {}
        torch.save({"layers": layers, "skip_tokens": skip, "source": stories_source(),
                    "acts": {l: a.half() for l, a in acts.items()},
                    "neutral": {l: a.half() for l, a in n_acts.items()},
                    "emotion": [r["emotion"] for r in rows], "topic": [r.get("topic") for r in rows],
                    "split": [r["split"] for r in rows], "id": [r["id"] for r in rows],
                    "text": texts}, d / f"acts_{lang}.pt")
        print(f"[read] {lang}: {len(texts)} stories, {len(neutral)} neutral texts")
        all_texts += texts[:50] + neutral[:20]

    if args.add_lang:
        print("[read] --add-lang: norms.json and model_info.json left unchanged", flush=True)
        return
    save_json(residual_norms(lm, all_texts, list(range(lm.n_layers)), batch_size=args.batch_size), d / "norms.json")
    save_json({"model": args.model, "n_layers": lm.n_layers, "d_model": lm.d_model, "layers": layers,
               "skip_tokens": skip, "corpus": stories_source()}, d / "model_info.json")


if __name__ == "__main__":
    main()
