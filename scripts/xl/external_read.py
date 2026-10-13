"""
Read external human-rated English texts at the steering layer, so frozen story-derived emotion vectors can be scored
on natural text (CPU analysis in robustness_checks.py).
  - EmoBank (Buechel & Hahn 2017): 10,062 sentences with mean human valence/arousal/dominance (1-5), official splits.
  - crowd-enVENT (Troiano et al. 2023): 6,600 event descriptions with the author's emotion label and 21 appraisal
    ratings (generation corpus).
Mean pooling over all tokens (sentences are short, so no tokens are skipped).
-> ext_emobank.pt, ext_envent.pt  {layer, acts (n, d) fp16, meta rows}

Usage: python scripts/xl/external_read.py --model <id> [--use-8bit] [--data-dir data/external]
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from emoactsteer.xl.core import load_lm, read_acts
from emoactsteer.xl.io import base_parser, out_dir, steer_layer

APPRAISALS = ["suddenness", "familiarity", "predict_event", "pleasantness", "unpleasantness", "goal_relevance",
              "chance_responsblt", "self_responsblt", "other_responsblt", "predict_conseq", "goal_support", "urgency",
              "self_control", "other_control", "chance_control", "accept_conseq", "standards", "social_norms",
              "attention", "not_consider", "effort"]


def load_emobank(root):
    rows = list(csv.DictReader(open(root / "emobank" / "emobank.csv", encoding="utf-8")))
    return [{"id": r["id"], "split": r["split"], "V": float(r["V"]), "A": float(r["A"]), "D": float(r["D"]),
             "text": r["text"]} for r in rows if r["text"].strip()]


def load_envent(root):
    csv.field_size_limit(10 ** 8)
    rows = list(csv.DictReader(open(root / "envent" / "corpus" / "crowd-enVent_generation.tsv", encoding="utf-8"),
                               delimiter="\t"))
    out = []
    for r in rows:
        if not r["generated_text"].strip():
            continue
        out.append({"id": r["text_id"], "emotion": r["emotion"], "text": r["generated_text"],
                    "intensity": float(r["intensity"]), **{a: float(r[a]) for a in APPRAISALS}})
    return out


def main():
    p = base_parser(__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/external"))
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()
    lm = load_lm(args.model, args.device, args.use_4bit, use_8bit=args.use_8bit)
    d = out_dir(args.model, args.smoke)
    layer = steer_layer(d, lm.n_layers, args.layer)
    for name, loader in (("emobank", load_emobank), ("envent", load_envent)):
        rows = loader(args.data_dir)
        if args.smoke:
            rows = rows[:64]
        acts = read_acts(lm, [r["text"] for r in rows], [layer], mode="mean", skip_tokens=0,
                         batch_size=args.batch_size, max_len=256)[layer]
        torch.save({"layer": layer, "acts": acts.half(), "rows": rows}, d / f"ext_{name}.pt")
        print(f"[external_read] {name}: {len(rows)} texts at layer {layer}")


if __name__ == "__main__":
    main()
