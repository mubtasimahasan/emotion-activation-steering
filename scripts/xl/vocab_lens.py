"""
Which words does each emotion vector decode to, per layer and language?

Projects each language's emotion vectors through the model's final norm and
output embedding (logit lens) and records the top tokens and which alphabet they
are in. Tests whether the shared middle-layer space "speaks" the model's dominant
language (e.g. a Bangla 'sad' vector decoding to English or Chinese words).
-> A5_vocab_lens.json

Usage: python scripts/xl/vocab_lens.py --model <id> [--smoke] [--top 10]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from emoactsteer.xl.core import load_lm, script_shares
from emoactsteer.xl.data import CORE6
from emoactsteer.xl.io import base_parser, denoise_all, emotion_vectors_at, langs_of, out_dir, save_json


def main():
    p = base_parser(__doc__)
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--emotions", default=",".join(CORE6))
    p.add_argument("--layer-stride", type=int, default=4)
    args = p.parse_args()
    d = out_dir(args.model, args.smoke)
    lm = load_lm(args.model, args.device, args.use_4bit, use_8bit=args.use_8bit)
    langs = langs_of(args)
    denoise = denoise_all(d, langs)
    W = lm.model.get_output_embeddings().weight.float()
    norm = getattr(getattr(lm.model, "model", lm.model), "norm", None)
    layers = list(range(0, lm.n_layers, args.layer_stride)) + [lm.n_layers - 1]
    emotions = [e for e in args.emotions.split(",") if e]
    out = {"layers": layers, "langs": {}}
    with torch.no_grad():
        for lang in langs:
            per = {}
            for L in layers:
                vecs = emotion_vectors_at(d, lang, L, denoise)
                for e in emotions:
                    v = vecs[e].to(W.device)
                    h = norm(v.to(next(norm.parameters()).dtype)).float() if norm is not None else v
                    ids = (W @ h).topk(args.top).indices.tolist()
                    toks = [lm.tok.decode([i]) for i in ids]
                    scripts = script_shares("".join(toks))
                    per.setdefault(e, {})[L] = {"tokens": toks, "scripts": {k: round(x, 2) for k, x in scripts.items()}}
            out["langs"][lang] = per
    save_json(out, d / "A5_vocab_lens.json")


if __name__ == "__main__":
    main()
