"""
Does the token position used for extraction change the vector?

Emotion vectors from the same stories read three ways:
  mean     average over the story's tokens (the default for everything else)
  last     the story's last token
  pre      the token where the assistant would start answering, after "Read this story" + story
Compare them (cosine per emotion and language), then steer with each on the
two-option readout at the same strength.
-> A1_positions.json

Usage: python scripts/xl/positions.py --model <id> [--smoke] [--langs en,bn]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from emoactsteer.xl import geometry as G
from emoactsteer.xl.core import chat_prompt, load_lm, read_acts, scaled
from emoactsteer.xl.data import CORE6, EMOTIONS, openings, task
from emoactsteer.xl.io import base_parser, langs_of, load_acts, norms, out_dir, save_json, steer_layer, strengths
from scripts.xl.steer_mc import build_items, propensity

READ_PROMPT = {"en": "Read this story.", "es": "Lee esta historia.", "hi": "यह कहानी पढ़िए।",
               "bn": "এই গল্পটি পড়ুন।", "zh": "请阅读这个故事。"}


def main():
    p = base_parser(__doc__)
    p.add_argument("--emotions", default=",".join(CORE6))
    p.add_argument("--strengths", default=None)
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()
    smoke = args.smoke
    d = out_dir(args.model, smoke)
    lm = load_lm(args.model, args.device, args.use_4bit, use_8bit=args.use_8bit)
    L = steer_layer(d, lm.n_layers, args.layer)
    nm = norms(d)[L]
    grid = strengths(args.strengths or ("0.1" if smoke else "0.05,0.1"))
    emotions = [e for e in args.emotions.split(",") if e]
    out = {"layer": L, "langs": {}}
    for lang in langs_of(args):
        a = load_acts(d, lang)
        texts, lab = a["text"], a["emotion"]
        reads = {"mean": a["acts"][L].float(),
                 "last": read_acts(lm, texts, [L], mode="last", batch_size=args.batch_size)[L],
                 "pre": read_acts(lm, [chat_prompt(lm, READ_PROMPT[lang] + "\n\n" + t) for t in texts], [L],
                                  mode="last", batch_size=args.batch_size, add_special_tokens=False)[L]}
        vecs = {k: G.label_vectors(v, lab, None, EMOTIONS) for k, v in reads.items()}
        sims = {f"{x}~{y}": {e: G.cos(vecs[x][e], vecs[y][e]) for e in emotions}
                for x, y in (("mean", "last"), ("mean", "pre"), ("last", "pre"))}
        ops = openings(lang, "test")[: 1 if smoke else None]
        items = build_items(lang, emotions[:2] if smoke else emotions, ops, conditions=("plain",), seed=args.seed)
        prompts = [chat_prompt(lm, it["user"]) for it in items]
        letters = [it["target_letter"] for it in items]
        base = np.array(propensity(lm, prompts, letters, {}, args.batch_size))
        steer = {}
        for k, vs in vecs.items():
            gains = []
            for e in sorted({it["emotion"] for it in items}):
                idx = [i for i, it in enumerate(items) if it["emotion"] == e]
                for s in grid:
                    ys = propensity(lm, [prompts[i] for i in idx], [letters[i] for i in idx],
                                    {L: scaled(vs[e], s, nm)}, args.batch_size)
                    gains += list(np.array(ys) - base[idx])
            steer[k] = {"mean_gain": float(np.mean(gains)), "anti_steerable": float(np.mean(np.array(gains) < 0))}
        out["langs"][lang] = {"cosine_between_positions": {k: float(np.mean(list(v.values()))) for k, v in sims.items()},
                              "per_emotion": sims, "steering": steer}
    save_json(out, d / "A1_positions.json")


if __name__ == "__main__":
    main()
