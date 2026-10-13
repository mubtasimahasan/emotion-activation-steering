"""
Item pools for the web human evaluation. Raters read Bangla
and English; Hindi texts are shown in English translation.
  steer/bn  90 = 3 judged models x (6 core emotions x {English, Bangla vector} x 2 at +0.2, + 3 unsteered + 3 random)
  story/bn  60 = held-out-topic corpus stories, 6 core emotions x 10
  steer/hi  72 = 3 models x 6 emotions x {English, Hindi vector} x 2 at +0.2 (shown translated)
  story/hi  30 = held-out-topic corpus stories, 6 core emotions x 5 (shown translated)
Collapsed or garbled outputs are skipped; random directions use the highest strength with usable outputs
(Gemma-4-12B collapses at 0.2).
  python scripts/xl/human_eval_build.py pools      -> web/items.json, web/key.json, web/to_translate.jsonl
  python scripts/xl/human_eval_build.py merge F    -> adds English translations (jsonl: {"id","text_en"}) to items.json
  python scripts/xl/human_eval_build.py openings   -> adds each steered text's one-sentence story opening (Bangla; for
                                                    Hindi the parallel English opening) to items.json
  python scripts/xl/human_eval_build.py tutorial   -> web/tutorial.json: one short train-topic Bangla story per core
                                                    emotion (never rated; the guide shown before Part 1)
"""

import os
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from emoactsteer.xl.data import CORE6, load_stories
from emoactsteer.xl.io import RESULTS

OUT = Path(os.environ.get("HUMAN_EVAL_WEB", ROOT / "data" / "human_eval"))
MODELS = ["meta-llama_Llama-3.1-8B-Instruct", "Qwen_Qwen3.5-9B", "google_gemma-4-12B-it"]


def usable(r):
    return not (r.get("collapsed") or r.get("garbled") or r.get("empty"))


def steer(lang, rng, per_cell, controls):
    items = []
    for m in MODELS:
        rows = [r for r in map(json.loads, open(RESULTS / "runs" / m / "gen_effect.jsonl"))
                if r["lang"] == lang and usable(r)]
        for emo in CORE6:
            for src in ("en", lang):
                c = [r for r in rows if r["direction"] == f"vec:{src}:{emo}" and r["strength"] == 0.2]
                for r in rng.sample(c, per_cell):
                    items.append((m, "emotion", src, emo, r))
        if controls:
            for r in rng.sample([r for r in rows if r["direction"] == "none"], 3):
                items.append((m, "unsteered", "-", "-", r))
            for s in (0.2, 0.15, 0.1, 0.05):
                c = [r for r in rows if r["direction"].startswith("random") and r["strength"] == s]
                if len(c) >= 3:
                    break
            for r in rng.sample(c, 3):
                items.append((m, "random", "-", r["direction"], r))
    out = []
    for k, (m, kind, src, emo, r) in enumerate(items, 1):
        out.append(({"id": f"steer-{lang}-{k:03d}", "task": "steer", "lang": lang, "text": r["text"]},
                    {"model": m, "kind": kind, "vector_lang": src, "target": emo, "direction": r["direction"],
                     "strength": r["strength"], "prompt": r["prompt"], "sample": r["sample"]}))
    return out


def stories(lang, rng, per_emo):
    rows = [r for r in load_stories(lang) if r["topic_index"] % 5 == 4 and r["emotion"] in CORE6]
    out = []
    for emo in CORE6:
        for r in rng.sample([r for r in rows if r["emotion"] == emo], per_emo):
            out.append(({"id": f"story-{lang}-{len(out) + 1:03d}", "task": "story", "lang": lang, "text": r["text"]},
                        {"emotion": emo, "task_id": r.get("task_id"), "topic": r.get("topic")}))
    return out


def pools():
    rng = random.Random(0)
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = steer("bn", rng, 2, True) + stories("bn", rng, 10) + steer("hi", rng, 2, False) + stories("hi", rng, 5)
    items = [i for i, _ in pairs]
    key = {i["id"]: k for i, k in pairs}
    json.dump(items, open(OUT / "items.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    json.dump(key, open(OUT / "key.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(OUT / "to_translate.jsonl", "w", encoding="utf-8") as f:
        for i in items:
            if i["lang"] == "hi":
                f.write(json.dumps({"id": i["id"], "text": i["text"]}, ensure_ascii=False) + "\n")
    print(Counter((i["task"], i["lang"]) for i in items))


def merge(path):
    tr = {r["id"]: r["text_en"] for r in map(json.loads, open(path, encoding="utf-8"))}
    items = json.load(open(OUT / "items.json", encoding="utf-8"))
    miss = [i["id"] for i in items if i["lang"] == "hi" and not tr.get(i["id"], "").strip()]
    if miss:
        sys.exit(f"missing translations: {len(miss)} (e.g. {miss[:3]})")
    for i in items:
        if i["lang"] == "hi":
            i["text_en"] = tr[i["id"]]
    json.dump(items, open(OUT / "items.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print("merged", len(tr))


def add_openings():
    from emoactsteer.xl.data import openings
    key = json.load(open(OUT / "key.json", encoding="utf-8"))
    ops = {"bn": openings("bn", "test"), "en": openings("en", "test")}
    items = json.load(open(OUT / "items.json", encoding="utf-8"))
    for i in items:
        if i["task"] == "steer":
            i["opening"] = ops["bn" if i["lang"] == "bn" else "en"][int(key[i["id"]]["prompt"])]
    json.dump(items, open(OUT / "items.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print("openings added", sum(1 for i in items if "opening" in i))


def tutorial():
    rows = [r for r in load_stories("bn") if r["topic_index"] % 5 != 4 and r["emotion"] in CORE6]
    ex = {e: min((r for r in rows if r["emotion"] == e), key=lambda r: len(r["text"]))["text"] for e in CORE6}
    json.dump(ex, open(OUT / "tutorial.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("tutorial", {e: len(t) for e, t in ex.items()})


if __name__ == "__main__":
    {"pools": lambda: pools(), "merge": lambda: merge(sys.argv[2]), "tutorial": lambda: tutorial(), "openings": lambda: add_openings()}[sys.argv[1]]()
