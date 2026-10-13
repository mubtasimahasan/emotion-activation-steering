"""
Second story generator. Claude Haiku 5.5 (OpenRouter batch only, $1 hard stop)
writes en + bn stories with the paper prompt (prepare_story_generation.build_tasks, unchanged) for the 20 emotions x the
20 held-out topics (topic index % 5 == 4) x 3 stories = 1,200 per language.
  tasks  -> data/story_gen/tasks_haiku_{en,bn}.jsonl (400 requests each) and *_trial.jsonl (a spread of 9 en / 8 bn
            requests over emotions and topics, ~50 stories)
  cost   sums the usage cost of collected rows and projects the full run from the trial
Generate (batch, never sync):
  python scripts/generate_stories_openrouter_batch.py submit --language bn --model anthropic/claude-haiku-5.5:batch \
      --tasks data/story_gen/tasks_haiku_bn_trial.jsonl --output data/stories_haiku/bn.jsonl
Stories are cleaned exactly as the main corpus (emoactsteer.xl.data._clean) when loaded.
Usage: python scripts/xl/haiku_corpus.py tasks|cost
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
SG, OUT = ROOT / "data" / "story_gen", ROOT / "data" / "stories_haiku"
N_REQ_FULL = 800


def tasks():
    from prepare_story_generation import build_tasks
    for lang, n_trial in (("en", 9), ("bn", 8)):
        t = [r for r in build_tasks(lang) if int(r["task_id"].split("-")[-1]) % 5 == 4]
        assert len(t) == 400, len(t)
        (SG / f"tasks_haiku_{lang}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in t), encoding="utf-8")
        step = len(t) // n_trial
        tr = [t[i * step + (i * 7) % 20] for i in range(n_trial)]   # spread over emotions and topics
        (SG / f"tasks_haiku_{lang}_trial.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in tr), encoding="utf-8")
        print(lang, len(t), "requests; trial", [r["task_id"] for r in tr])


def cost():
    tot, nreq = 0.0, 0
    for lang in ("en", "bn"):
        f = OUT / f"{lang}.jsonl"
        if not f.exists():
            continue
        seen = {}
        for l in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            u = r.get("usage") or {}   # batch usage has no cost field: OpenRouter's :batch prices
            seen[r["task_id"]] = u.get("prompt_tokens", 0) * 0.05e-6 + u.get("completion_tokens", 0) * 0.25e-6
        c = sum(seen.values()); tot += c; nreq += len(seen)
        print(f"{lang}: {len(seen)} requests, ${c:.4f} (${c / max(1, len(seen)):.5f} per request)")
    print(f"total ${tot:.4f} for {nreq} requests; projected full run ({N_REQ_FULL} requests): ${tot / max(1, nreq) * N_REQ_FULL:.3f}")


if __name__ == "__main__":
    {"tasks": tasks, "cost": cost}[sys.argv[1]]()
