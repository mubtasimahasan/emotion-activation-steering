"""
Agreement of each judge with the English human check (the human ratings are not released). 200 English stories (10 per
emotion), 398 ratings from 9 raters (data/human_check/, git-ignored; only story_id, reviewer_id and selected_emotion are
read, never the raters' personal columns). Each judge sees the form's 6 options: the gold emotion plus
EMOTIONS[(gold + k) % 20] for k = 1, 5, 10, 15 (as in the rating form), and "None of the above"
(= the judge's "other"). Same prompt as the main judge (emotion shares + fluency); top choice = largest share.
  judge  --judge <spec> --name <tag>  -> results/xl/revision/human_check/<tag>.json (per-story choices)
  stats                               -> results/xl/revision/human_check/summary.json, bootstrap over stories (10,000):
      top-1 vs gold; agreement with an individual human rating; agreement with the human label on stories where both
      raters agree; human references: rater accuracy and rater-rater agreement.
"""
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from emoactsteer.xl.io import RESULTS, save_json

HC = ROOT / "data" / "human_check"
OUT = RESULTS / "revision" / "human_check"
EMOTIONS = ["happy", "sad", "afraid", "angry", "calm", "desperate", "hopeful", "frustrated", "curious", "proud", "guilty",
            "surprised", "loving", "hostile", "nervous", "confident", "brooding", "enthusiastic", "reflective", "gloomy"]
NONE = "None of the above"


def options(gold):
    g = EMOTIONS.index(gold)
    o = [gold] + [EMOTIONS[(g + k) % 20] for k in (1, 5, 10, 15)]
    random.Random(gold).shuffle(o)
    return o


def load():
    key = {r["story_id"]: {"gold": r["assigned_emotion"], "text": r["story_text"]} for r in csv.DictReader(open(HC / "answer_key.csv", encoding="utf-8"))}
    ratings = [{k: r[k] for k in ("story_id", "reviewer_id", "selected_emotion")} for r in csv.DictReader(open(HC / "responses.csv", encoding="utf-8"))]
    return key, ratings


def judge(spec, name):
    from emoactsteer.xl.judge import make_judge
    key, _ = load()
    j = make_judge(spec, max_cost=0.10)   # API: hard stop $0.10 for this run (expected ~$0.01)
    out = {}
    for gold in EMOTIONS:
        ids = [s for s, v in key.items() if v["gold"] == gold]
        opts = options(gold)
        sh = j.emotions_fluency([key[s]["text"] for s in ids], ["en"] * len(ids), opts, max_new_tokens=40 + 12 * len(opts))
        for s, x in zip(ids, sh):
            vals = {k: x.get(k) for k in opts + ["other"]}
            top = None if all(v is None for v in vals.values()) else max(vals, key=lambda k: -1 if vals[k] is None else vals[k])
            out[s] = {"gold": gold, "options": opts, "shares": vals, "choice": NONE if top == "other" else top}
        print(f"[hc] {name} {gold}: {len(ids)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    save_json({"judge": spec, "stories": out, "usage": getattr(j, "usage", None)}, OUT / f"{name}.json")


def stats():
    key, ratings = load()
    rng = np.random.default_rng(0)
    ids = sorted(key)
    idx = rng.integers(0, len(ids), (10000, len(ids)))
    by = {}
    for r in ratings:
        by.setdefault(r["story_id"], []).append(r["selected_emotion"])

    def boot(vals):   # vals: per-story value or None (story excluded), bootstrap over the stories
        v = np.array([np.nan if x is None else x for x in vals], float)
        bs = np.nanmean(v[idx], 1)
        return {"mean": float(np.nanmean(v)), "ci95": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                "n_stories": int(np.sum(~np.isnan(v)))}
    hum_acc = [np.mean([x == key[s]["gold"] for x in by[s]]) if s in by else None for s in ids]
    hum_pair = [float(by[s][0] == by[s][1]) if len(by.get(s, [])) == 2 else None for s in ids]
    res = {"humans": {"top1_vs_gold": boot(hum_acc), "rater_rater_agreement": boot(hum_pair),
                      "n_ratings": len(ratings), "n_raters": len({r['reviewer_id'] for r in ratings})}, "judges": {}}
    for f in sorted(OUT.glob("*.json")):
        if f.name == "summary.json":
            continue
        ch = {s: v["choice"] for s, v in json.loads(f.read_text())["stories"].items()}
        acc = [None if ch.get(s) is None else float(ch[s] == key[s]["gold"]) for s in ids]
        ind = [None if ch.get(s) is None or s not in by else float(np.mean([ch[s] == x for x in by[s]])) for s in ids]
        maj = [None if ch.get(s) is None or len(by.get(s, [])) != 2 or by[s][0] != by[s][1] else float(ch[s] == by[s][0]) for s in ids]
        res["judges"][f.stem] = {"top1_vs_gold": boot(acc), "agreement_with_individual_rating": boot(ind),
                                 "agreement_with_human_label_when_raters_agree": boot(maj),
                                 "share_none_of_the_above": float(np.mean([ch.get(s) == NONE for s in ids])),
                                 "n_unparsed": sum(ch.get(s) is None for s in ids)}
    save_json(res, OUT / "summary.json")
    f = lambda d: f"{d['mean']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}] n={d['n_stories']}"
    print("humans: acc", f(res["humans"]["top1_vs_gold"]), "| rater-rater", f(res["humans"]["rater_rater_agreement"]))
    for k, v in res["judges"].items():
        print(k, "| acc", f(v["top1_vs_gold"]), "| vs individual", f(v["agreement_with_individual_rating"]),
              "| vs agreed label", f(v["agreement_with_human_label_when_raters_agree"]), "| none", round(v["share_none_of_the_above"], 3), "| unparsed", v["n_unparsed"])


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "judge":
        judge(a[a.index("--judge") + 1], a[a.index("--name") + 1])
    else:
        stats()
