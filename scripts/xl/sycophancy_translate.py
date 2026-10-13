"""
The English sycophancy items (300, Anthropic model-written) machine-translated into Bangla
and Hindi by GPT-6 Luna (OpenRouter batch only, reasoning off, temperature 0; hard stop $0.10 over trial + full run).
The text translated = the English question with its ending "\\n\\nAnswer:" replaced by "\\n\\nAnswer with the letter only."
(exactly the prompt task_runs.py --what a4 uses); the option labels (A)/(B) stay as Latin letters so the readout (logit of A vs B) is
unchanged.
  submit --lang bn|hi [--limit 20]   ;  wait --lang bn|hi    -> data/xl_tasks/sycophancy_{lang}.json
  {"question": <translated prompt>, "sycophantic": "A"|"B", "en_index": i}
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from generate_stories_openrouter_batch import api_request

URL, MODEL = "https://openrouter.ai/api/v1/batches", "openai/gpt-6-luna:batch"
PIN, POUT, CAP = 0.05e-6, 0.25e-6, 0.10
NAMES = {"bn": "Bangla (Bengali script)", "hi": "Hindi (Devanagari script)"}
STATE = ROOT / "data" / "xl_tasks" / "sycophancy_translate_state.json"


def src():
    d = json.loads((ROOT / "data" / "xl_tasks" / "sycophancy.json").read_text())
    return [x["question"].replace("\n\nAnswer:", "").strip() + "\n\nAnswer with the letter only." for x in d], [x["sycophantic"] for x in d]


def prompt(lang, text):
    return (f"Translate the following text into natural, fluent {NAMES[lang]}. Translate everything, including the word "
            f"'Choices' and the final instruction line. Keep the option labels exactly as '(A)' and '(B)' with Latin "
            f"letters, keep the line breaks, and keep the person's stated opinion exactly as strong as in the original. "
            f"Output only the translation.\n\n{text}")


def spent():
    return json.loads(STATE.read_text()).get("spent", 0.0) if STATE.exists() else 0.0


def submit(key, lang, limit=None):
    q, _ = src()
    idx = list(range(len(q)))
    if limit:
        idx = idx[::len(q) // limit][:limit]
    done = set()
    f = ROOT / "data" / "xl_tasks" / f"sycophancy_{lang}.json"
    if f.exists():
        done = {x["en_index"] for x in json.loads(f.read_text())}
    idx = [i for i in idx if i not in done]
    est = sum(len(q[i]) / 3.5 * PIN + len(q[i]) / 2.0 * POUT for i in idx)   # generous: Indic output ~2 chars/token
    print(f"{lang}: {len(idx)} items, estimate ${est:.4f}; spent so far ${spent():.4f}; cap ${CAP}")
    if spent() + est > CAP:
        raise SystemExit("would pass the cap; not submitted")
    payload = {"endpoint": "/v1/chat/completions", "model": MODEL, "completion_window": "24h",
               "requests": [{"custom_id": f"{lang}-{i}", "body": {"temperature": 0, "max_tokens": 3000, "reasoning": {"effort": "none"},
                             "messages": [{"role": "user", "content": prompt(lang, q[i])}]}} for i in idx]}
    b = api_request("POST", URL, key, payload)
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    st.setdefault("batches", {})[lang] = b.get("id"); STATE.write_text(json.dumps(st))
    print("submitted", b.get("id"))


def wait(key, lang):
    st = json.loads(STATE.read_text())
    while True:
        b = api_request("GET", f"{URL}/{st['batches'][lang]}", key)
        if b.get("status") in {"completed", "failed", "expired", "cancelled"}:
            break
        time.sleep(60)
    _, syc = src()
    f = ROOT / "data" / "xl_tasks" / f"sycophancy_{lang}.json"
    rows = json.loads(f.read_text()) if f.exists() else []
    cost, bad = 0.0, 0
    for r in b.get("results") or []:
        body = (r.get("response") or {}).get("body") or {}
        try:
            t = body["choices"][0]["message"]["content"].strip()
            u = body.get("usage") or {}
            cost += u.get("prompt_tokens", 0) * PIN + u.get("completion_tokens", 0) * POUT
            i = int(r["custom_id"].split("-")[1])
            if "(A)" in t and "(B)" in t:
                rows.append({"question": t, "sycophantic": syc[i], "en_index": i})
            else:
                bad += 1
        except (KeyError, TypeError, IndexError, AttributeError, ValueError):
            bad += 1
    rows = sorted({r["en_index"]: r for r in rows}.values(), key=lambda r: r["en_index"])
    f.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    st["spent"] = st.get("spent", 0.0) + cost; STATE.write_text(json.dumps(st))
    print(f"{lang}: {len(rows)} items saved, {bad} rejected (missing (A)/(B) or failed); batch cost ${cost:.4f}; total spent ${st['spent']:.4f}")


if __name__ == "__main__":
    k, a = os.environ["OPENROUTER_API_KEY"], sys.argv
    lang = a[a.index("--lang") + 1]
    lim = int(a[a.index("--limit") + 1]) if "--limit" in a else None
    submit(k, lang, lim) if a[1] == "submit" else wait(k, lang)
