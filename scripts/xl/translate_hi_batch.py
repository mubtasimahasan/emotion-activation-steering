"""
Human evaluation: translate the Hindi texts shown to raters into English with Claude Haiku 5.5
(OpenRouter batch API only, temperature 0; the cost check stops before submitting if the estimate passes $0.10, and the
run's actual token cost is reported after collection at OpenRouter's :batch prices).
  python scripts/xl/translate_hi_batch.py submit|wait   -> data/human_eval/translations.jsonl {"id","text_en"}
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from generate_stories_openrouter_batch import api_request

WEB = Path(os.environ.get("HUMAN_EVAL_WEB", ROOT / "data" / "human_eval"))
STATE = WEB / "translate_batch.json"
URL = "https://openrouter.ai/api/v1/batches"
MODEL = "anthropic/claude-haiku-5.5:batch"
PIN, POUT, CAP = 0.05e-6, 0.25e-6, 0.10   # $/token (:batch), hard stop $
PROMPT = ("Translate this Hindi text into English faithfully. Keep the tone and every emotional nuance; do not add, "
          "remove or soften any emotion; keep names. Output only the translation.")


def submit(key):
    rows = [json.loads(l) for l in (WEB / "to_translate.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    est = sum(len(r["text"]) for r in rows) / 1.5 * (PIN + 2 * POUT) + len(rows) * 60 * PIN   # generous token estimate
    print(f"{len(rows)} texts; estimated ${est:.4f} (cap ${CAP})")
    if est > CAP:
        raise SystemExit("estimate above the cap; not submitted")
    payload = {"endpoint": "/v1/chat/completions", "model": MODEL, "completion_window": "24h",
               "requests": [{"custom_id": r["id"], "body": {"temperature": 0, "max_tokens": 2000,
                             "messages": [{"role": "user", "content": PROMPT + "\n\n" + r["text"]}]}} for r in rows]}
    b = api_request("POST", URL, key, payload)
    STATE.write_text(json.dumps({"batch_id": b.get("id"), "n": len(rows)}))
    print("submitted", b.get("id"), b.get("status"))


def wait(key):
    st = json.loads(STATE.read_text())
    while True:
        b = api_request("GET", f"{URL}/{st['batch_id']}", key)
        if b.get("status") in {"completed", "failed", "expired", "cancelled"}:
            break
        time.sleep(60)
    if b.get("status") != "completed":
        raise SystemExit(f"batch {b.get('status')}")
    out, cost, bad = [], 0.0, []
    for r in b.get("results") or []:
        body = (r.get("response") or {}).get("body") or {}
        try:
            t = body["choices"][0]["message"]["content"].strip()
            u = body.get("usage") or {}
            cost += u.get("prompt_tokens", 0) * PIN + u.get("completion_tokens", 0) * POUT
            out.append({"id": r["custom_id"], "text_en": t})
        except (KeyError, TypeError, IndexError, AttributeError):
            bad.append(r.get("custom_id"))
    (WEB / "translations.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
    print(f"{len(out)} translations, {len(bad)} failed {bad[:5]}; cost ${cost:.4f}")


if __name__ == "__main__":
    k = os.environ["OPENROUTER_API_KEY"]
    {"submit": submit, "wait": wait}[sys.argv[1]](k)
