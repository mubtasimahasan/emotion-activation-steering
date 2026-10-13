"""
Pilot for a second low-resource language, Swahili vs Yoruba.
Per language: 2 emotions (happy, afraid) x 20 stories from GPT-6 Luna with the paper prompt (the story-generation
prompt, 3 stories per request, on held-out topics), plus a language instruction; English forbidden-word line only
(no Swahili/Yoruba emotion lexicon yet). Reports:
  (a) language ID with GlotLID (cis-lmu/glotlid, fastText): share of stories identified as swh_Latn / yor_Latn;
      for Yoruba also the share of words carrying tone diacritics (acute/grave, after NFD) and under-dot letters;
  (b) tokenizer fertility (tokens per whitespace word) in Llama-3.1-8B, Qwen3.5-9B, Gemma-4-12B on the pilot stories
      and on FLORES-200 devtest (swh_Latn, yor_Latn; eng_Latn and ben_Beng for reference);
  (c) coverage: MultiJail languages and Global-MMLU configs.
  gen  -> data/story_gen/pilot_lowres.jsonl (cost added to the budget's sync_spend)
  eval -> results/xl/revision/pilot_lowres.json

Usage: python scripts/xl/pilot_lowres.py gen|eval
"""

import json
import os
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "data" / "story_gen" / "pilot_lowres.jsonl"
LANGS = {"sw": ("Swahili", "Kiswahili", "swh_Latn"), "yo": ("Yoruba", "Yorùbá, with correct tone marks and under-dots", "yor_Latn")}
EMOS = ["happy", "afraid"]
FLORES = Path(os.environ.get("FLORES_DIR", "data/flores200_dataset")) / "devtest"


def tasks():
    tmpl = (ROOT / "main_paper_prompt.txt").read_text(encoding="utf-8").strip()
    topics = [l.strip() for l in (ROOT / "topics.txt").read_text(encoding="utf-8").splitlines() if l.strip()][:100]
    test = [t for i, t in enumerate(topics) if i % 5 == 4][:7]
    out = []
    for lang, (name, native, _) in LANGS.items():
        instr = (f"Write naturally and idiomatically in {name} ({native}). Write each story itself in {name}; keep the "
                 "JSON keys, emotion label, topic value, and structure exactly as requested.")
        for e in EMOS:
            for k, t in enumerate(test):
                p = tmpl.replace("{n_stories}", "3").replace("{topic}", t).replace("{emotion}", e).replace("{language}", lang)
                out.append({"task_id": f"pilot-{lang}-{e}-{k}", "emotion": e, "topic": t, "language": lang,
                            "n_stories": 3, "prompt": instr + "\n\n" + p})
    return out


def gen():
    from generate_stories_openrouter import request_stories
    key = os.environ["OPENROUTER_API_KEY"]
    ts = tasks()
    def one(t):
        try:
            stories, body = request_stories(t, api_key=key, endpoint="https://openrouter.ai/api/v1/chat/completions",
                                            model="openai/gpt-6-luna", timeout=180, retries=5)
            return [{"task_id": t["task_id"], "language": t["language"], "emotion": t["emotion"], "topic": t["topic"],
                     "story_index": s["story_index"], "text": s["text"].strip(), "generation_id": body.get("id"),
                     "usage": body.get("usage")} for s in stories]
        except Exception as e:
            print("failed", t["task_id"], str(e)[:200], flush=True)
            return []
    with ThreadPoolExecutor(8) as ex:
        rows = [r for rs in ex.map(one, ts) for r in rs]
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    seen, cost = set(), 0.0
    for r in rows:
        if r["generation_id"] not in seen:
            seen.add(r["generation_id"]); cost += float((r.get("usage") or {}).get("cost") or 0)
    from emoactsteer.xl.judge import BUDGET_FILE, load_budget
    b = load_budget(); b["sync_spend"] = float(b.get("sync_spend", 0)) + cost; b["pilot_lowres_cost"] = cost
    BUDGET_FILE.write_text(json.dumps(b, indent=1))
    print(f"[pilot] {len(rows)} stories from {len(seen)} requests, ${cost:.4f}", flush=True)


def tone_stats(texts):
    words = [w for t in texts for w in t.split() if any(c.isalpha() for c in w)]
    nfd = [unicodedata.normalize("NFD", w) for w in words]
    tone = sum(("̀" in w or "́" in w) for w in nfd)
    dot = sum("̣" in w for w in nfd)
    return {"words": len(words), "share_tone_marked": tone / max(1, len(words)), "share_underdot": dot / max(1, len(words))}


def evaluate():
    import fasttext
    import numpy as np
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    from emoactsteer.xl.io import RESULTS, save_json
    rows = [json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for lang in LANGS for e in EMOS for r in [x for x in rows if x["language"] == lang and x["emotion"] == e][:20]]
    _lid = fasttext.load_model(hf_hub_download("cis-lmu/glotlid", "model.bin"))
    top1 = lambda t: _lid.f.predict(t.replace("\n", " ") + "\n", 1, 0.0, "strict")[0][1].replace("__label__", "")  # numpy-2-safe
    out = {"n_stories": {}, "langid": {}, "fertility": {}, "coverage": {}}
    flores = {c: (FLORES / f"{c}.devtest").read_text(encoding="utf-8").splitlines() for c in ("swh_Latn", "yor_Latn", "eng_Latn", "ben_Beng")}
    for lang, (_, _, code) in LANGS.items():
        texts = [r["text"] for r in rows if r["language"] == lang]
        out["n_stories"][lang] = len(texts)
        preds = [top1(t) for t in texts]
        out["langid"][lang] = {"target": code, "share_target": float(np.mean([p == code for p in preds])),
                               "other_labels": {p: preds.count(p) for p in set(preds) if p != code}}
        if lang == "yo":
            out["langid"][lang]["pilot_tone"] = tone_stats(texts)
            out["langid"][lang]["flores_tone"] = tone_stats(flores["yor_Latn"])
        out["langid"][lang]["flores_share_target"] = float(np.mean(
            [top1(t) == code for t in flores[code][:200]]))
    for m in ("meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen3.5-9B", "google/gemma-4-12B-it"):
        tok = AutoTokenizer.from_pretrained(m)
        fert = lambda ts: sum(len(tok(t, add_special_tokens=False).input_ids) for t in ts) / sum(len(t.split()) for t in ts)
        out["fertility"][m.split("/")[-1]] = {
            **{f"pilot_{lang}": fert([r["text"] for r in rows if r["language"] == lang]) for lang in LANGS},
            **{f"flores_{c}": fert(flores[c]) for c in flores}}
    try:
        from datasets import get_dataset_config_names
        cfg = get_dataset_config_names("CohereLabs/Global-MMLU")
        out["coverage"]["global_mmlu"] = {"sw": "sw" in cfg, "yo": "yo" in cfg, "n_configs": len(cfg)}
    except Exception as e:
        out["coverage"]["global_mmlu"] = f"lookup failed: {e}"
    try:
        from datasets import load_dataset
        mj = load_dataset("DAMO-NLP-SG/MultiJail", split="train")
        out["coverage"]["multijail_columns"] = mj.column_names
        out["coverage"]["multijail"] = {"sw": "sw" in mj.column_names, "yo": "yo" in mj.column_names}
    except Exception as e:
        out["coverage"]["multijail"] = f"lookup failed: {e}"
    save_json(out, RESULTS / "revision" / "pilot_lowres.json")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    {"gen": gen, "eval": evaluate}[sys.argv[1]]()
