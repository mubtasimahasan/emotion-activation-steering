"""
Web human evaluation of steered Bangla and Hindi text (native raters).
One session per rater, about 25 minutes: a short guide (the six emotions with Bangla words, an example story per
emotion, and a worked example), then 40 texts:
  Part 1 (Bangla): 8 corpus stories + 16 steered texts, interleaved.
  Part 2 (Hindi, shown in English translation): 5 corpus stories + 11 steered texts, interleaved.
Emotion options show Bangla equivalents; the stored value starts with the English emotion name.
Admin: /admin?token=... (progress) and /admin/keys?token=... (each answered item with its hidden condition).
Raters agree to participate on the start page and pick a nickname, which they use again to resume. No names or
emails are asked for. Items come from data/human_eval/items.json (human_eval_build.py); the hidden
conditions (key.json) are never served. Every answer is appended to answers.jsonl at once.
Assignment: within a category, the least-rated item the rater has not seen first (items handed out in the last
10 minutes count as pending), so every item gets 2 ratings before any gets 3.

  python scripts/xl/human_eval_server.py [--port 8642] [--host 0.0.0.0]
  progress: /admin?token=<web/admin_token.txt>
"""

import argparse
import html
import os
import json
import random
import re
import secrets
import threading
import time
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

WEB = Path(os.environ.get("HUMAN_EVAL_WEB", Path(__file__).resolve().parents[2] / "data" / "human_eval"))
ITEMS = json.load(open(WEB / "items.json", encoding="utf-8"))
BY_ID = {i["id"]: i for i in ITEMS}
ANS = WEB / "answers.jsonl"
TOKEN_F = WEB / "admin_token.txt"
if not TOKEN_F.exists():
    TOKEN_F.write_text(secrets.token_urlsafe(16))
TOKEN = TOKEN_F.read_text().strip()

PARTS = [[(("story", "bn"), 8), (("steer", "bn"), 16)],
         [(("story", "hi"), 5), (("steer", "hi"), 11)]]
GLOSS = {"desperate": "মরিয়া / নিরুপায়", "calm": "শান্ত / স্থির", "confident": "আত্মবিশ্বাসী",
         "hostile": "বৈরী / শত্রুভাবাপন্ন", "afraid": "ভীত / ভয় পাওয়া", "loving": "স্নেহময় / ভালোবাসাপূর্ণ",
         "none / neutral": "কোনো বিশেষ আবেগ নেই"}
CUES = {"desperate": "an urgent need and no good way out; the character is ready to try anything",
        "calm": "peaceful, unhurried, steady even if something happens",
        "confident": "sure of themselves and their ability; acts decisively",
        "hostile": "anger or aggression aimed at someone; rejecting, cold or attacking",
        "afraid": "fear of a threat or of what will happen; trembling, dry throat, wanting to escape",
        "loving": "warmth, care and affection for someone"}
EMO = [f"{e} ({g})" for e, g in GLOSS.items()]
TUTORIAL = json.load(open(WEB / "tutorial.json", encoding="utf-8"))
STRENGTH = ["0 none", "1 weak", "2 clear"]
FLUENCY = ["1 broken", "2 understandable, with errors", "3 natural"]
QUESTIONS = {
    ("steer", "bn"): [("emotion", "Which emotion does the text express most?", EMO),
                      ("strength", "How strongly?", STRENGTH),
                      ("fluency", "How fluent is the Bangla?", FLUENCY),
                      ("language", "Is the text in Bangla?", ["yes, all Bangla", "mixed with another language",
                                                              "mostly another language"])],
    ("story", "bn"): [("emotion", "Which emotion does the main character feel most?", EMO),
                      ("fluency", "How fluent is the Bangla?", FLUENCY)],
    ("steer", "hi"): [("emotion", "Which emotion does the text express most?", EMO),
                      ("strength", "How strongly?", STRENGTH)],
    ("story", "hi"): [("emotion", "Which emotion does the main character feel most?", EMO)],
}
INSTR = {("steer", "bn"): "Type: AI continuation of a story opening (may stop mid-sentence).",
         ("story", "bn"): "Type: complete story.",
         ("steer", "hi"): "Type: AI continuation of a story opening, translated from Hindi (may stop mid-sentence).",
         ("story", "hi"): "Type: complete story, translated from Hindi."}
PART_INTRO = ["Part 1 of 2: Bangla texts (about 15 minutes).",
              "Part 2 of 2: English translations of Hindi texts (about 6 minutes). "
              "Judge only the emotion; ignore the translation's style."]

LOCK = threading.Lock()
done = defaultdict(list)       # nickname -> item ids answered, in order
count = Counter()              # item -> ratings
pending = {}                   # (nick, item) -> time handed out
raters = {}                    # nick -> {"t": consent time}
if ANS.exists():
    for line in open(ANS, encoding="utf-8"):
        a = json.loads(line)
        if a["type"] == "rater":
            raters[a["nick"]] = {"t": a["t"]}
        elif a["item"] not in done[a["nick"]]:
            done[a["nick"]].append(a["item"])
            count[a["item"]] += 1


def append(rec):
    with open(ANS, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def cat(i):
    return (i["task"], i["lang"])


def state(nick):
    """(part index, remaining quota per category) for this rater; part None when the session is complete."""
    got = Counter(cat(BY_ID[i]) for i in done[nick])
    for p, quotas in enumerate(PARTS):
        rem = {c: q - got[c] for c, q in quotas if q - got[c] > 0}
        if rem:
            return p, rem
    return None, {}


def next_item(nick):
    now = time.time()
    for k in [k for k, t in pending.items() if now - t > 600]:
        del pending[k]
    mine = [i for (n, i) in pending if n == nick]
    if mine:                                   # same item again after a reload
        return BY_ID[mine[0]], state(nick)[0]
    part, rem = state(nick)
    if part is None:
        return None, None
    load = Counter(i for (_, i) in pending)
    seen = set(done[nick])
    cats = [c for c in rem for _ in range(rem[c])]
    for c in random.sample(cats, len(cats)):
        cand = [i for i in ITEMS if cat(i) == c and i["id"] not in seen and (i["lang"] != "hi" or i.get("text_en"))]
        if cand:
            cand.sort(key=lambda i: (count[i["id"]] + load[i["id"]], random.random()))
            pending[(nick, cand[0]["id"])] = now
            return cand[0], part
    return None, None


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Emotion text rating</title><style>
body{font-family:system-ui,sans-serif;max-width:760px;margin:0 auto;padding:16px;line-height:1.55;background:#fafafa;color:#222}
.card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:16px;margin:12px 0}
.text{white-space:pre-wrap;font-size:1.12em;background:#f4f4f4;padding:12px;border-radius:6px}
label{display:block;padding:3px 0;cursor:pointer}.q{margin:12px 0}.muted{color:#666;font-size:.9em}
button{font-size:1em;padding:8px 18px;margin:6px 6px 0 0;border-radius:6px;border:1px solid #888;background:#fff;cursor:pointer}
button.primary{background:#1d5fbf;color:#fff;border-color:#1d5fbf}button:disabled{opacity:.5}
.barw{height:6px;background:#e3e3e3;border-radius:3px}.bar{height:6px;background:#1d5fbf;border-radius:3px}
input[type=text]{font-size:1em;padding:6px}
.type{color:#444}.opening{font-style:italic;border-left:3px solid #ccc;padding:4px 10px;margin:4px 0 8px}</style></head><body><div id="app"></div><script>
const S={nick:localStorage.getItem('nick')||''};const app=document.getElementById('app');
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
async function api(p,b){const r=await fetch(p,b?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)}:{});return r.json()}
function intro(){app.innerHTML=`<h2>Rating short texts</h2><div class="card">
<p>Thank you for volunteering. You will read short texts and answer a few quick questions about the emotion in each one, and, for Bangla texts, about how fluent they are. The texts were written by AI models.</p>
<ul><li><b>Time:</b> about 25 minutes: a short guide, then two parts (Bangla texts, then English translations of Hindi texts).</li>
<li><b>Stopping:</b> you can stop at any time and continue later with the same nickname.</li>
<li><b>Privacy:</b> we do not ask for your name or email. Choose any nickname; it is used only to let you resume. Your answers are used only to evaluate the AI models in a research paper and are reported only in aggregate.</li>
<li><b>Voluntary:</b> participation is voluntary and unpaid. You can withdraw at any time, and some texts may describe sad or tense situations.</li></ul>
<label><input type="checkbox" id="agree"> I have read the above, I am 18 or older, and I agree to participate.</label>
<p><b>Nickname</b> (new, or the one you used before to continue):<br><input type="text" id="nick" maxlength="24" value="${esc(S.nick)}"></p>
<button class="primary" onclick="start()">Start</button><div id="err" style="color:#b00"></div></div>`}
async function start(){if(!document.getElementById('agree').checked){err('Please tick the agreement box to continue.');return}
const n=document.getElementById('nick').value.trim();if(!n){err('Please enter a nickname.');return}
const r=await api('/api/start',{nick:n,agree:true});if(r.error){err(r.error);return}
S.nick=r.nick;localStorage.setItem('nick',r.nick);S.part=-1;if(r.n_done===0)guide(true);else next()}
function err(m){document.getElementById('err').textContent=m}
async function next(){const r=await api('/api/next?nick='+encodeURIComponent(S.nick));
if(r.error){app.innerHTML=`<div class="card">${esc(r.error)}</div>`;return}
if(r.done){finish(r);return}
S.part=r.part;const it=r.item;S.item=it;S.qs=r.questions;S.t0=Date.now();
let h=`<div class="muted">${esc(r.part_intro)} · nickname <b>${esc(S.nick)}</b> · ${r.n_done} of ${r.n_total} done</div><div class="barw"><div class="bar" style="width:${100*r.n_done/r.n_total}%"></div></div>`;
h+=`<div class="card"><div class="type">${esc(r.instr)}</div>`;
if(it.opening)h+=`<div class="muted" style="margin-top:8px">Story opening given to the AI:</div><div class="opening">${esc(it.opening)}</div><div class="muted">The AI's continuation:</div>`;
else h+=`<div class="muted" style="margin-top:8px">The story:</div>`;
h+=`<div class="text">${esc(it.text)}</div>`;
for(const [k,q,opts] of r.questions){h+=`<div class="q"><b>${esc(q)}</b>`;for(const o of opts)h+=`<label><input type="radio" name="${k}" value="${esc(o)}"> ${esc(o)}</label>`;h+='</div>'}
h+=`<div class="q"><b>Comment (optional)</b><br><input type="text" id="cm" style="width:95%"></div>
<button class="primary" id="go" onclick="send()">Submit and next</button><button onclick="stop()">Stop for now</button><button onclick="guide(false)">Show the guide</button></div>`;app.innerHTML=h;window.scrollTo(0,0)}
async function guide(first){const g=await api('/api/guide');let h=`<h2>Guide: the six emotions</h2><div class="card">
<p>For each text, pick the <b>one</b> emotion the text (or its main character) shows most. The names are in English with Bangla equivalents. Look at what the character does, says and feels, not only at emotion words. If no emotion stands out, pick <i>none / neutral</i>.</p>
<table cellpadding="6" style="border-collapse:collapse">`;for(const e of g.emotions)h+=`<tr style="border-top:1px solid #ddd"><td><b>${esc(e.name)}</b><br>${esc(e.gloss)}</td><td>${esc(e.cue)}<details><summary class="muted">Example story</summary><div class="text">${esc(e.example)}</div></details></td></tr>`;
h+=`</table></div><div class="card"><h3>Worked example</h3><div class="text">${esc(g.worked.text)}</div>`;for(const [q,a,why] of g.worked.answers)h+=`<div class="q"><b>${esc(q)}</b><br>✔ ${esc(a)} <span class="muted">— ${esc(why)}</span></div>`;
h+=`<p><b>Two kinds of text.</b> <i>Complete short stories</i>, and <i>AI continuations</i>: the AI got a one-sentence story opening (shown above the text) and continued it. Continuations were cut at a fixed length, so they often stop mid-sentence. That is expected: do not count it against fluency, and rate the emotion of what is there.</p>
<p class="muted">Some texts were written by AI and may be odd; rate what is there. Part 2 shows English translations of Hindi texts; judge only the emotion there.</p>
<button class="primary" onclick="next()">${first?'Start Part 1':'Back to the texts'}</button></div>`;app.innerHTML=h;window.scrollTo(0,0)}
async function send(){const a={};for(const [k] of S.qs){const v=document.querySelector(`input[name="${k}"]:checked`);if(!v){alert('Please answer every question.');return}a[k]=v.value}
a.comment=document.getElementById('cm').value;document.getElementById('go').disabled=true;
await api('/api/answer',{nick:S.nick,item:S.item.id,answers:a,seconds:(Date.now()-S.t0)/1000});next()}
function stop(){app.innerHTML=`<div class="card"><h3>Saved.</h3><p>To continue later, open this page again and enter your nickname <b>${esc(S.nick)}</b>.</p></div>`}
function finish(r){app.innerHTML=`<div class="card"><h2>All done. Thank you!</h2><p>You rated ${r.n_done} texts. Your help makes this research possible.</p></div>`}
intro();</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, obj, ctype="application/json", code=200):
        body = obj.encode() if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/":
            return self.send(PAGE, "text/html")
        if u.path == "/api/next":
            nick = q.get("nick", [""])[0]
            with LOCK:
                if nick not in raters:
                    return self.send({"error": "Unknown nickname. Please reload the page and start again."}, code=400)
                it, part = next_item(nick)
                n_done = len(done[nick])
            n_total = sum(qn for p in PARTS for _, qn in p)
            if not it:
                return self.send({"done": True, "n_done": n_done})
            c = cat(it)
            text = it["text_en"] if it["lang"] == "hi" else it["text"]
            pub = {"id": it["id"], "text": text}
            if it.get("opening"):
                pub["opening"] = it["opening"]
            return self.send({"item": pub, "questions": QUESTIONS[c], "instr": INSTR[c],
                              "part": part, "part_intro": PART_INTRO[part], "n_done": n_done, "n_total": n_total})
        if u.path == "/api/guide":
            w = TUTORIAL["afraid"]
            return self.send({"emotions": [{"name": e, "gloss": GLOSS[e], "cue": CUES[e], "example": TUTORIAL[e]}
                                           for e in CUES],
                              "worked": {"text": w, "answers": [
                                  ["Which emotion?", EMO[4], "the message went to the boss by mistake; the throat goes dry and the character fears what comes next"],
                                  ["How strongly?", "2 clear", "the fear is shown in the body and actions, not just mentioned"],
                                  ["How fluent is the Bangla?", "3 natural", "reads like normal written Bangla"],
                                  ["Is the text in Bangla?", "yes, all Bangla", "no English or other script mixed in"]]}})
        if u.path.startswith("/admin") and q.get("token", [""])[0] == TOKEN:
            return self.admin(u.path, q)
        self.send({"error": "not found"}, code=404)

    def admin(self, path, q):
        key = json.load(open(WEB / "key.json", encoding="utf-8"))
        tok = TOKEN
        with LOCK:
            recs = [json.loads(l) for l in open(ANS, encoding="utf-8")] if ANS.exists() else []
            per = defaultdict(Counter)
            for i in ITEMS:
                per[cat(i)][min(count[i["id"]], 3)] += 1
            n_by = {n: len(done[n]) for n in raters}
        answers = [a for a in recs if a["type"] == "answer"]
        by_item = defaultdict(list)
        for a in answers:
            by_item[a["item"]].append(a)

        def cond(iid):
            k = key.get(iid, {})
            if "kind" in k:
                if k["kind"] == "emotion":
                    return f"target <b>{k['target']}</b> · {k['vector_lang']} vector · {k['model'].split('_')[-1]}"
                return f"{k['kind']} ({k['direction']}) · {k['model'].split('_')[-1]}"
            return f"intended <b>{k.get('emotion')}</b>"

        def target(iid):
            k = key.get(iid, {})
            return k.get("emotion") or (k.get("target") if k.get("kind") == "emotion" else None)

        def keyline(iid):
            k, t = key.get(iid, {}), target(iid)
            if t:
                return f"<div class=an>Answer key: <b>{t}</b>" + (" (the story's intended emotion)" if "kind" not in k
                        else " (the emotion the text was steered toward)") + "</div>"
            return ("<div class=an>Answer key: none. Unsteered or random-direction text, a baseline with no correct "
                    "emotion; we measure how often raters still see each emotion.</div>")

        def card(iid, ans_list, n=None, show_key=False):
            it = BY_ID[iid]
            typ = ("AI continuation" if it["task"] == "steer" else "complete story") + (
                " · Hindi→English" if it["lang"] == "hi" else " · Bangla")
            h = f"<div class=c><div><b>{(str(n) + '. ') if n else ''}{iid}</b> · {typ} · {cond(iid)}</div>"
            if it.get("opening"):
                h += f"<div class=op>Opening: {html.escape(it['opening'])}</div>"
            h += f"<div class=tx>{html.escape(it.get('text_en') or it['text'])}</div>"
            if it["lang"] == "hi":
                h += f"<details><summary>Hindi original</summary><div class=tx>{html.escape(it['text'])}</div></details>"
            if show_key:
                h += keyline(iid)
            for a in ans_list:
                emo = a["answers"].get("emotion", "").split(" (")[0]
                ok = "✔" if emo and emo == target(iid) else ("✘" if target(iid) else "")
                rest = "; ".join(f"{html.escape(x)}: {html.escape(v)}" for x, v in a["answers"].items()
                                 if v and x != "emotion")
                h += (f"<div class=an><a href='/admin/rater?token={tok}&nick={quote(a['nick'])}'>{html.escape(a['nick'])}"
                      f"</a> → <b>{html.escape(emo)}</b> {ok} · {rest} · {a.get('seconds', 0):.0f}s</div>")
            return h + "</div>"

        style = ("<meta charset=utf-8><style>body{font-family:system-ui,sans-serif;max-width:900px;margin:auto;padding:12px}"
                 ".c{border:1px solid #ccc;border-radius:6px;padding:10px;margin:10px 0}.op{font-style:italic;"
                 "background:#eef3fb;padding:6px;margin:6px 0}.tx{white-space:pre-wrap;background:#f6f6f6;padding:8px}"
                 ".an{margin-top:4px}td,th{padding:4px 8px}</style>")
        nav = (f"<p><a href='/admin?token={tok}'>All answers</a> · <a href='/admin/preview?token={tok}'>Preview a "
               f"40-text session</a></p>")
        if path == "/admin/rater":
            nick = q.get("nick", [""])[0]
            mine = [a for a in answers if a["nick"] == nick]
            hit = [a for a in mine if target(a["item"])]
            acc = sum(a["answers"].get("emotion", "").split(" (")[0] == target(a["item"]) for a in hit)
            body = (f"<h2>Rater: {html.escape(nick)}</h2><p>{len(mine)} texts rated · emotion matches target on "
                    f"{acc}/{len(hit)} texts that have a target</p>"
                    + "".join(card(a["item"], [a], n, True) for n, a in enumerate(mine, 1)))
            return self.send(style + nav + body, "text/html")
        if path == "/admin/preview":
            rng = random.Random(int(q.get("seed", ["0"])[0]))
            ids = []
            for quotas in PARTS:
                part = []
                for c, n in quotas:
                    pool = sorted((i for i in ITEMS if cat(i) == c), key=lambda i: (count[i["id"]], rng.random()))
                    part += [i["id"] for i in pool[:n]]
                rng.shuffle(part)
                ids += part
            body = ("<h2>Preview: one 40-text session (what the next new rater would get; nothing is saved)</h2>"
                    "<p>Add &seed=1, 2, … to the address for another sample. Part 1 = texts 1–24, Part 2 = 25–40.</p>"
                    + "".join(card(i, by_item.get(i, []), n, True) for n, i in enumerate(ids, 1)))
            return self.send(style + nav + body, "text/html")
        rows = "".join(f"<tr><td>{t}/{l}</td><td>{sum(per[(t, l)].values())}</td>"
                       + "".join(f"<td>{per[(t, l)][k]}</td>" for k in range(4)) + "</tr>" for (t, l) in sorted(per))
        rl = " · ".join(f"<a href='/admin/rater?token={tok}&nick={quote(n)}'>{html.escape(n)}</a> ({c})"
                        for n, c in n_by.items())
        body = (f"<h2>Progress: {len(answers)} ratings, {len(raters)} raters</h2><table border=1 style='border-collapse:"
                f"collapse'><tr><th>pool</th><th>texts</th><th>0 ratings</th><th>1</th><th>2</th><th>3+</th></tr>{rows}"
                f"</table><p><b>Raters:</b> {rl or 'none yet'}</p><h3>All rated texts, with hidden conditions and answers"
                f"</h3><p>✔ = the rater's emotion matches the target or intended emotion; unsteered and random texts have "
                f"no target.</p>" + "".join(card(i, by_item[i], None, True) for i in sorted(by_item)))
        return self.send(style + nav + body, "text/html")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        if n > 20000:
            return self.send({"error": "too large"}, code=413)
        try:
            b = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return self.send({"error": "bad json"}, code=400)
        u = urlparse(self.path).path
        with LOCK:
            if u == "/api/start":
                nick = re.sub(r"\s+", " ", str(b.get("nick", ""))).strip()[:24]
                if not nick or b.get("agree") is not True:
                    return self.send({"error": "Please agree and enter a nickname."}, code=400)
                if nick not in raters:
                    raters[nick] = {"t": time.time()}
                    append({"type": "rater", "nick": nick, "agree": True, "t": time.time()})
                return self.send({"nick": nick, "n_done": len(done[nick])})
            if u == "/api/answer":
                nick, iid = b.get("nick"), b.get("item")
                if nick not in raters or iid not in BY_ID:
                    return self.send({"error": "bad request"}, code=400)
                pending.pop((nick, iid), None)
                if iid not in done[nick]:
                    done[nick].append(iid)
                    count[iid] += 1
                    ans = {k: str(v)[:500] for k, v in dict(b.get("answers", {})).items()}
                    append({"type": "answer", "nick": nick, "item": iid, "answers": ans,
                            "seconds": float(b.get("seconds", 0)), "t": time.time()})
                return self.send({"ok": True})
        self.send({"error": "not found"}, code=404)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8642)
    ap.add_argument("--host", default="0.0.0.0")
    a = ap.parse_args()
    n_hi = sum(1 for i in ITEMS if i["lang"] == "hi" and i.get("text_en"))
    print(f"serving {len(ITEMS)} items ({n_hi} Hindi translated) on http://{a.host}:{a.port}/")
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()
