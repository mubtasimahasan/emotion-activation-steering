"""
A matched control arm for the Bangla LoRA test (lora_train.py). The emotion arm trains on the held-out-topic
Bangla emotion stories (GPT-6 Luna, the paper prompt); the other control is Bangla Wikipedia, which changes genre,
style and generator at once. This arm keeps the generator, the prompt format, the topics and the length, and only
removes the emotion: ~1,200 (token-matched) emotionally neutral Bangla stories on the same 20 test topics.

  build    writes data/story_gen/tasks_neutral_bn.jsonl: 20 test topics x 24 requests x 3 stories = 1,440 stories
           (neutral stories run ~10% shorter, so 1,440 are needed to match the emotion set's token count).
           The paper prompt with the emotion line replaced by a neutral one; each of the 24 requests per topic gets a
           different main character (the emotion arm gets its variety from the 20 emotions).
           Generate with:  python scripts/generate_stories_openrouter.py --tasks data/story_gen/tasks_neutral_bn.jsonl \
                             --output data/story_gen/neutral_stories_bn.jsonl --workers 8
  cost     sums the reported usage cost of the generated stories and adds it to the budget's sync_spend.

lora_train.py --data neutral_story reads data/story_gen/neutral_stories_bn.jsonl and token-matches it to the
emotion set. Usage: python scripts/xl/neutral_stories.py build|cost
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

TASKS = ROOT / "data" / "story_gen" / "tasks_neutral_bn.jsonl"
OUT = ROOT / "data" / "story_gen" / "neutral_stories_bn.jsonl"

CHARACTERS = ["a schoolteacher", "a bus driver", "a retired clerk", "a university student", "a shopkeeper",
              "a nurse", "a farmer", "a software developer", "a grandmother", "a teenage boy", "a factory worker",
              "a journalist", "a rickshaw puller", "a librarian", "a young mother", "a cook", "a police constable",
              "a tailor", "a bank officer", "a fisherman", "a doctor", "a street vendor", "a postman", "a village elder"]

LANG = ("Write naturally and idiomatically in Bangla (Bengali), using Bengali script. Write each story itself in "
        "Bangla; keep the JSON keys, emotion label, topic value, and structure exactly as requested.")


def prompt(topic, character):
    return (LANG + "\n\n"
            "Write 3 different stories based on the following premise.\n"
            "Each story should be roughly one paragraph.\n"
            f"Topic: {topic}\n"
            f"The main character is {character}. The story should be emotionally neutral: the character is not "
            "feeling any particular emotion, and the story should not convey one.\n"
            "Return exactly three lines of valid JSON, one story per line, and nothing else:\n"
            + "".join('{"emotion":"neutral","topic":"' + topic + f'","story_index":{i},"language":"bn","text":"..."}}\n'
                      for i in (1, 2, 3)) +
            "The paragraphs should each be a fresh start, with no continuity. Try to make them\n"
            "diverse and not use the same turns of phrase. Across the different stories,\n"
            "use a mix of third-person narration and first-person narration.\n"
            "Describe what happens plainly, through the character's actions, the setting and ordinary dialogue, as in "
            "a factual account. Do not describe feelings, moods or emotional reactions, and do not use emotion words.")


def build():
    topics = [l.strip() for l in (ROOT / "topics.txt").read_text(encoding="utf-8").splitlines() if l.strip()][:100]
    test = [(i, t) for i, t in enumerate(topics) if i % 5 == 4]   # the held-out topics (load_stories' split)
    rows = [{"task_id": f"neutral-bn-{ti:02d}-{k:02d}", "emotion": "neutral", "topic": t, "language": "bn",
             "n_stories": 3, "prompt": prompt(t, c)} for ti, t in test for k, c in enumerate(CHARACTERS)]
    TASKS.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"[neutral] {len(rows)} requests ({3 * len(rows)} stories) on {len(test)} test topics -> {TASKS}")


def cost():
    from emoactsteer.xl.judge import BUDGET_FILE, load_budget
    rows = [json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()]
    seen, c = set(), 0.0
    for r in rows:   # usage is repeated on each of a request's 3 stories
        if r["generation_id"] not in seen:
            seen.add(r["generation_id"])
            c += float((r.get("usage") or {}).get("cost") or 0.0)
    b = load_budget()
    if b.get("neutral_stories_cost_added"):
        print(f"[neutral] already added (${b['neutral_stories_cost_added']:.4f}); now ${c:.4f}")
        return
    b["sync_spend"] = float(b.get("sync_spend", 0.0)) + c
    b["neutral_stories_cost_added"] = c
    BUDGET_FILE.write_text(json.dumps(b, indent=1))
    print(f"[neutral] {len(rows)} stories from {len(seen)} requests cost ${c:.4f}; added to sync_spend")


if __name__ == "__main__":
    {"build": build, "cost": cost}[sys.argv[1]]()
