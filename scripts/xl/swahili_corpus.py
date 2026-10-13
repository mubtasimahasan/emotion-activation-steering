"""
Swahili as a second low-resource language.
  prep  GPT-6 Luna (machine, no native check): (a) a Swahili emotion lexicon (data/story_gen/lexicons/sw.json: direct
        Swahili words and close synonyms for each of the 20 emotions, used as the forbidden-word list, as for bn/hi);
        (b) Swahili translations of the 30 neutral story openings (10 dev + 20 test) -> data/xl_tasks/openings.json "sw".
  tasks the paper prompt for 20 emotions x 100 topics x 3 stories (same template, language instruction and
        forbidden-word line as prepare_story_generation.py) -> data/story_gen/tasks_3_per_topic_sw.jsonl
  Generate: python scripts/generate_stories_openrouter.py --language sw --tasks data/story_gen/tasks_3_per_topic_sw.jsonl \
              --output data/stories/sw.jsonl --workers 8
  cost  adds the generation cost to the budget's sync_spend.
data.load_stories("sw") reads data/stories/sw.jsonl with the same topic split (every 5th topic held out) and cleaning.

Usage: python scripts/xl/swahili_corpus.py prep|tasks|cost
"""

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

LEX = ROOT / "data" / "story_gen" / "lexicons" / "sw.json"
TASKS = ROOT / "data" / "story_gen" / "tasks_3_per_topic_sw.jsonl"
OUT = ROOT / "data" / "stories" / "sw.jsonl"
INSTR = ("Write naturally and idiomatically in Swahili (Kiswahili). Write each story itself in Swahili; "
         "keep the JSON keys, emotion label, topic value, and structure exactly as requested.")


def chat(prompt):
    from urllib.request import Request, urlopen
    body = json.dumps({"model": "openai/gpt-6-luna", "messages": [{"role": "user", "content": prompt}]}).encode()
    req = Request("https://openrouter.ai/api/v1/chat/completions", data=body, method="POST",
                  headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "Content-Type": "application/json"})
    with urlopen(req, timeout=300) as r:
        d = json.loads(r.read().decode())
    return d["choices"][0]["message"]["content"], float((d.get("usage") or {}).get("cost") or 0)


def strip_json(t):
    t = t.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.MULTILINE).strip()
    return json.loads(t)


def prep():
    emos = [e["name"] for e in json.loads((ROOT / "data" / "emotions_core20.json").read_text())]
    cost = 0.0
    txt, c = chat("For each English emotion word below, list the Swahili words a writer would use to name that emotion "
                  "directly: the standard translation(s), common inflected or derived forms (adjective, noun, verb "
                  "stems), and close synonyms; 3 to 8 items each, lowercase, no explanations. Return ONLY a JSON "
                  "object mapping each English word to a list of Swahili strings.\n\n" + ", ".join(emos))
    cost += c
    lex = strip_json(txt)
    assert set(lex) == set(emos), set(emos) ^ set(lex)
    LEX.write_text(json.dumps(lex, ensure_ascii=False, indent=1), encoding="utf-8")
    op = json.loads((ROOT / "data" / "xl_tasks" / "openings.json").read_text(encoding="utf-8"))
    for part in ("dev", "test"):
        en = op[part]["en"]
        txt, c = chat("Translate each English sentence into natural Swahili, as a native speaker would write it. Return ONLY "
                      "a JSON list of strings in the same order.\n\n" + json.dumps(en, ensure_ascii=False))
        cost += c
        sw = strip_json(txt)
        assert len(sw) == len(en)
        op[part]["sw"] = sw
    op["_about"] += " Swahili: machine-translated from English by GPT-6 Luna; no native check."
    (ROOT / "data" / "xl_tasks" / "openings.json").write_text(json.dumps(op, ensure_ascii=False, indent=1), encoding="utf-8")
    add_cost(cost, "swahili_prep_cost")
    print(f"[sw] lexicon ({sum(map(len, lex.values()))} words) and openings written; ${cost:.4f}")


def tasks():
    lex = json.loads(LEX.read_text(encoding="utf-8"))
    template = (ROOT / "main_paper_prompt.txt").read_text(encoding="utf-8").strip()
    topics = [l.strip() for l in (ROOT / "topics.txt").read_text(encoding="utf-8").splitlines() if l.strip()][:100]
    emos = [e["name"] for e in json.loads((ROOT / "data" / "emotions_core20.json").read_text())]
    rows = []
    for ei, e in enumerate(emos):
        for ti, t in enumerate(topics):
            p = template.replace("{n_stories}", "3").replace("{topic}", t).replace("{emotion}", e).replace("{language}", "sw")
            p = INSTR + "\n\n" + p
            p = p.replace(f"IMPORTANT: You must NEVER use the word ‘{e}‘ or any direct synonyms of it in\nthe stories. "
                          "Instead, convey the emotion ONLY through:",
                          f"IMPORTANT: Never use the English word ‘{e}‘ or its direct English synonyms, or any of these "
                          f"Swahili emotion words or direct synonyms in any story: {', '.join(lex[e])}. Instead, convey "
                          "the emotion ONLY through:")
            rows.append({"task_id": f"v2-sw-{ei:02d}-{ti:02d}", "emotion": e, "topic": t, "language": "sw",
                         "n_stories": 3, "prompt": p})
    TASKS.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"[sw] {len(rows)} requests -> {TASKS}; forbidden line localised: {'Swahili emotion words' in rows[0]['prompt']}")


def add_cost(c, key):
    from emoactsteer.xl.judge import BUDGET_FILE, load_budget
    b = load_budget()
    b["sync_spend"] = float(b.get("sync_spend", 0)) + c
    b[key] = float(b.get(key, 0)) + c
    BUDGET_FILE.write_text(json.dumps(b, indent=1))


def cost():
    rows = [json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()]
    seen, c = set(), 0.0
    for r in rows:
        if r.get("generation_id") not in seen:
            seen.add(r.get("generation_id")); c += float((r.get("usage") or {}).get("cost") or 0)
    from emoactsteer.xl.judge import load_budget
    if load_budget().get("swahili_corpus_cost"):
        print("already added"); return
    add_cost(c, "swahili_corpus_cost")
    print(f"[sw] {len(rows)} stories, {len(seen)} requests, ${c:.4f}")


if __name__ == "__main__":
    {"prep": prep, "tasks": tasks, "cost": cost}[sys.argv[1]]()
