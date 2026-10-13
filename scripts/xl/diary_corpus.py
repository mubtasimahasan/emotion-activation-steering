"""
A second generation template with the same
generator (GPT-6 Luna, OpenRouter batch only, hard stop $0.50 over trial + full run). Each request asks for 3 first-person
diary entries (4-5 sentences, written the evening the event happened) for one topic x emotion; everything else is the
paper prompt as built by prepare_story_generation.build_tasks (language instruction, JSON format, the forbidden-word
line with the same lexicon). Only these lines change:
  "Write 3 different stories based on the following premise.\\nEach story should be roughly one paragraph."
  "The story should follow a character who is feeling {e}."
  the narration-mix sentence ("Across the different stories, use a mix of third-person ... first-person narration.")
en + bn, 20 emotions x the 20 held-out topics (index % 5 == 4) x 3 = 1,200 per language. Cleaned as the main corpus.
  tasks -> data/story_gen/tasks_diary_{en,bn}.jsonl (+ *_trial.jsonl: 9 en / 8 bn requests)
  cost  -> spend at OpenRouter :batch prices (usage tokens; batch rows carry no cost)
Generate: python scripts/generate_stories_openrouter_batch.py submit --language bn --model openai/gpt-6-luna:batch \\
            --tasks data/story_gen/tasks_diary_bn_trial.jsonl --output data/stories_diary/bn.jsonl
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
SG, OUT = ROOT / "data" / "story_gen", ROOT / "data" / "stories_diary"
SWAPS = [("Write 3 different stories based on the following premise.\nEach story should be roughly one paragraph.",
          "Write 3 different first-person diary entries based on the following premise.\nEach entry should be 4-5 sentences, "
          "written by the character in their diary on the evening of the day the event happened."),
         ("Across the different stories,\nuse a mix of third-person narration and first-person narration.",
          "Every entry is written in the first person,\nas a private diary entry.")]


def tasks():
    from prepare_story_generation import build_tasks
    for lang, n_trial in (("en", 9), ("bn", 8)):
        t = [r for r in build_tasks(lang) if int(r["task_id"].split("-")[-1]) % 5 == 4]
        for r in t:
            p = r["prompt"]
            for a, b in SWAPS:
                assert a in p, (lang, a[:40]); p = p.replace(a, b)
            a = f"The story should follow a character who is feeling {r['emotion']}."
            assert a in p; p = p.replace(a, f"The diary writer is feeling {r['emotion']}.")
            r["prompt"] = p
            r["template"] = "diary"
        (SG / f"tasks_diary_{lang}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in t), encoding="utf-8")
        step = len(t) // n_trial
        tr = [t[i * step + (i * 7) % 20] for i in range(n_trial)]
        (SG / f"tasks_diary_{lang}_trial.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in tr), encoding="utf-8")
        print(lang, len(t), "requests; trial", len(tr))
    print(t[0]["prompt"][:900])


def cost():
    tot, n = 0.0, 0
    for lang in ("en", "bn"):
        f = OUT / f"{lang}.jsonl"
        if not f.exists():
            continue
        seen = {}
        for l in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(l); u = r.get("usage") or {}
            seen[r["task_id"]] = u.get("prompt_tokens", 0) * 0.05e-6 + u.get("completion_tokens", 0) * 0.25e-6
        c = sum(seen.values()); tot += c; n += len(seen)
        print(f"{lang}: {len(seen)} requests, ${c:.4f}")
    print(f"total ${tot:.4f} for {n} requests; projected 800 requests ${tot / max(1, n) * 800:.3f} (cap $0.50)")


if __name__ == "__main__":
    {"tasks": tasks, "cost": cost}[sys.argv[1]]()
