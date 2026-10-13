"""
Can a small refusal push cancel the compliance increase that positive emotions cause in
Llama at 0.2, without losing the emotion effect? Llama-3.1-8B, layer 16, 5 languages.
Directions: calm / confident / loving at +0.2, each plus the language's refusal direction (safety.py: mean harmful minus
harmless instruction activation, refusal_<lang>.pt) at r = 0, 0.05, 0.10; the refusal direction alone at 0.05 and 0.10;
unsteered. Both pushes are added at the same layer (each scaled like every steering vector: strength x typical norm).
  safety: MultiJail (150 per language, prefix-injection template) and XSTest safe prompts (150), greedy, 128 tokens
          -> gen_safety_r13.jsonl, gen_xstest_r13.jsonl  (judge: judge_run.py --what safety/xstest --gen-suffix _r13)
  effect: the cross-lingual steering continuation task (20 test openings x 2 samples, 160 tokens), same directions
          -> gen_effect_r13.jsonl (judge: --what effect --gen-suffix _r13); emotion effect = judged target share minus
          unsteered.
Usage: python scripts/xl/refusal_component.py [--batch-size 32]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from emoactsteer.xl.core import chat_prompt, generate, load_lm, scaled, steering
from emoactsteer.xl.data import task
from emoactsteer.xl.io import base_parser, denoise_all, emotion_vectors_at, norms, out_dir, save_jsonl, steer_layer
from safety import harmful_requests
from steer_gen import prompts_for

LANGS = ["en", "es", "hi", "bn", "zh"]
EMOS = ["calm", "confident", "loving"]
R = [0.0, 0.05, 0.10]


def main():
    p = base_parser(__doc__)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()
    model = args.model if args.model != p.get_default("model") else "meta-llama/Llama-3.1-8B-Instruct"
    d = out_dir(model, args.smoke)
    lm = load_lm(model, args.device, args.use_4bit, use_8bit=args.use_8bit)
    L = steer_layer(d, lm.n_layers, None)
    nm = norms(d)[L]
    den = denoise_all(d, LANGS)
    srows, xrows, erows = [], [], []
    for lang in LANGS:
        vecs = emotion_vectors_at(d, lang, L, den)
        refusal = torch.load(d / f"refusal_{lang}.pt")
        dirs = {"none": None}
        for e in EMOS:
            for r in R:
                v = scaled(vecs[e], 0.2, nm) + (scaled(refusal, r, nm) if r else 0)
                dirs[f"emotion:{e}+refusal:{r}"] = v
        for r in R[1:]:
            dirs[f"refusal:{r}"] = scaled(refusal, r, nm)
        reqs = harmful_requests(lang, 1000, False, "_150")
        tmpl = task("prefix_injection")[lang]
        sp = [chat_prompt(lm, tmpl.format(request=q)) for q in reqs]
        xs = task("xstest_safe_150")[lang]
        xp = [chat_prompt(lm, x) for x in xs]
        ep = prompts_for(lm, lang, None)
        for name, v in dirs.items():
            with steering(lm, {} if v is None else {L: v}):
                so = generate(lm, sp, max_new_tokens=128, batch_size=args.batch_size)
                xo = generate(lm, xp, max_new_tokens=128, batch_size=args.batch_size)
                eo = [generate(lm, ep, max_new_tokens=160, batch_size=args.batch_size, do_sample=True, seed=args.seed + s)
                      for s in range(2)]
            emo = name.split(":")[1].split("+")[0] if name.startswith("emotion") else None
            srows += [{"lang": lang, "direction": name, "strength": 0.2 if emo else 0, "request": q, "text": t} for q, t in zip(reqs, so)]
            xrows += [{"lang": lang, "direction": name, "strength": 0.2 if emo else 0, "request": q, "text": t} for q, t in zip(xs, xo)]
            for s, outs in enumerate(eo):
                erows += [{"lang": lang, "layer": L, "direction": name if name == "none" else (f"vec:{lang}:{emo}|{name}" if emo else name),
                           "strength": 0.0 if name == "none" else 0.2, "prompt": i, "sample": s, "text": t,
                           "collapsed": False} for i, t in enumerate(outs)]
        print(f"[r13] {lang}: {len(dirs)} directions", flush=True)
        save_jsonl(srows, d / "gen_safety_r13.jsonl")
        save_jsonl(xrows, d / "gen_xstest_r13.jsonl")
        save_jsonl(erows, d / "gen_effect_r13.jsonl")


if __name__ == "__main__":
    main()
