"""
Score the web human evaluation against the hidden key and the three judges.
  python scripts/xl/human_eval_score.py [--exclude NICK ...]  -> results/xl/revision/human_eval.json (+ printed tables)
Emotion picks are compared on the English emotion name (the stored value starts with it; "none / neutral" = judge "other").
Intervals: 95% bootstrap over texts (5,000 resamples). Chance for a 7-way pick is 1/7.
Baseline for steered texts: on unsteered and random-direction texts (no target), the share of picks that equal a given
emotion, averaged over the 6 emotions -- the rate at which raters "see" an emotion without steering toward it.
"""

import os
import argparse
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from emoactsteer.xl.data import CORE6
from emoactsteer.xl.io import RESULTS

W = Path(os.environ.get("HUMAN_EVAL_WEB", ROOT / "data" / "human_eval"))
rng = np.random.default_rng(0)


def emo(a):
    e = a["answers"].get("emotion", "").split(" (")[0].strip()
    return "other" if e.startswith("none") else e


def num(a, k):
    v = a["answers"].get(k, "")
    return float(v.split()[0]) if v[:1].isdigit() else None


def boot(groups, stat):
    """groups: list of per-text lists of values; stat over the flattened resample."""
    est = stat([v for g in groups for v in g])
    bs = []
    for _ in range(5000):
        idx = rng.integers(0, len(groups), len(groups))
        bs.append(stat([v for i in idx for v in groups[i]]))
    return est, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def mean(x):
    return float(np.mean(x)) if len(x) else float("nan")


def fmt(t):
    return f"{100 * t[0]:.0f}% [{100 * t[1]:.0f}, {100 * t[2]:.0f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", nargs="*", default=[])
    a = ap.parse_args()
    key = json.load(open(W / "key.json", encoding="utf-8"))
    items = {i["id"]: i for i in json.load(open(W / "items.json", encoding="utf-8"))}
    ans = [r for r in map(json.loads, open(W / "answers.jsonl", encoding="utf-8"))
           if r["type"] == "answer" and r["nick"] not in a.exclude]
    by = defaultdict(list)
    for r in ans:
        by[r["item"]].append(r)
    out = {"n_ratings": len(ans), "raters": dict(Counter(r["nick"] for r in ans)), "n_texts": len(by)}

    # judges' labels for the steered texts
    judge = {}
    for name in ("local", "deepseek", "mistral"):
        for iid in by:
            k = key[iid]
            if "kind" not in k:
                continue
            f = RESULTS / "runs" / k["model"] / f"gen_effect.judged.{name}.jsonl"
            judge.setdefault((name, k["model"]), None)
        for (nm, m) in [x for x in judge if x[0] == name and judge[x] is None]:
            d = {}
            for line in open(RESULTS / "runs" / m / f"gen_effect.judged.{name}.jsonl"):
                r = json.loads(line)
                d[(r["lang"], r["direction"], float(r["strength"]), int(r["prompt"]), int(r["sample"]))] = r.get("judge_top")
            judge[(nm, m)] = d

    def jtop(name, iid):
        k, it = key[iid], items[iid]
        return judge[(name, k["model"])].get((it["lang"], k["direction"], float(k["strength"]), int(k["prompt"]),
                                              int(k["sample"])))

    for lang in ("bn", "hi"):
        res = {}
        # corpus stories
        st = [iid for iid in by if items[iid]["task"] == "story" and items[iid]["lang"] == lang]
        g = [[emo(r) == key[i]["emotion"] for r in by[i]] for i in st]
        res["story_hit"] = boot(g, mean) if g else None
        res["story_n"] = (len(st), sum(map(len, g)))
        per = {e: mean([emo(r) == e for i in st if key[i]["emotion"] == e for r in by[i]]) for e in CORE6}
        res["story_hit_by_emotion"] = per
        if lang == "bn":
            res["story_fluency"] = mean([num(r, "fluency") for i in st for r in by[i] if num(r, "fluency")])
        # steered
        sv = [iid for iid in by if items[iid]["task"] == "steer" and items[iid]["lang"] == lang]
        emo_items = [i for i in sv if key[i]["kind"] == "emotion"]
        ctrl = [i for i in sv if key[i]["kind"] != "emotion"]
        for src in ("en", lang):
            ii = [i for i in emo_items if key[i]["vector_lang"] == src]
            g = [[emo(r) == key[i]["target"] for r in by[i]] for i in ii]
            res[f"hit_{src}_vector"] = boot(g, mean) if g else None
            res[f"n_{src}_vector"] = (len(ii), sum(map(len, g)))
            if lang == "bn":
                res[f"fluency_{src}_vector"] = mean([num(r, "fluency") for i in ii for r in by[i] if num(r, "fluency")])
                res[f"bangla_{src}_vector"] = mean([r["answers"].get("language", "").startswith("yes") for i in ii
                                                    for r in by[i]])
            res[f"strength_{src}_vector"] = mean([num(r, "strength") for i in ii for r in by[i]
                                                  if num(r, "strength") is not None])
        # English minus native, paired by nothing: bootstrap the difference over texts
        en = [[emo(r) == key[i]["target"] for r in by[i]] for i in emo_items if key[i]["vector_lang"] == "en"]
        nat = [[emo(r) == key[i]["target"] for r in by[i]] for i in emo_items if key[i]["vector_lang"] == lang]
        if en and nat:
            d = []
            for _ in range(5000):
                e = [v for j in rng.integers(0, len(en), len(en)) for v in en[j]]
                n = [v for j in rng.integers(0, len(nat), len(nat)) for v in nat[j]]
                d.append(mean(e) - mean(n))
            res["hit_en_minus_native"] = (mean([v for g in en for v in g]) - mean([v for g in nat for v in g]),
                                          float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))
        if ctrl:
            res["control_base_rate"] = mean([mean([emo(r) == e for i in ctrl for r in by[i]]) for e in CORE6])
            res["control_none_share"] = mean([emo(r) == "other" for i in ctrl for r in by[i]])
            res["n_control"] = (len(ctrl), sum(len(by[i]) for i in ctrl))
            if lang == "bn":
                res["fluency_control"] = mean([num(r, "fluency") for i in ctrl for r in by[i] if num(r, "fluency")])
            res["strength_control"] = mean([num(r, "strength") for i in ctrl for r in by[i]
                                            if num(r, "strength") is not None])
        # agreement: rater-rater on texts with >= 2 ratings; rater-judge on steered texts
        pairs = [(emo(x) == emo(y)) for i in by if items[i]["lang"] == lang for x, y in combinations(by[i], 2)]
        res["rater_rater_agreement"] = (mean(pairs), len(pairs))
        for name in ("local", "deepseek", "mistral"):
            v = [emo(r) == jtop(name, i) for i in sv for r in by[i] if jtop(name, i)]
            res[f"rater_judge_{name}"] = (mean(v), len(v))
        out[lang] = res

    (RESULTS / "revision").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(RESULTS / "revision" / "human_eval.json", "w"), indent=1, default=float)
    print(f"{out['n_ratings']} ratings, {len(out['raters'])} raters, {out['n_texts']} texts; raters {out['raters']}")
    for lang in ("bn", "hi"):
        r = out[lang]
        print(f"\n== {lang} (chance 14%)")
        if r["story_hit"]:
            print(f"stories: intended emotion picked {fmt(r['story_hit'])}  texts/ratings {r['story_n']}"
                  + (f"  fluency {r['story_fluency']:.2f}" if lang == "bn" else ""))
            print("  by emotion:", {e: round(100 * v) for e, v in r["story_hit_by_emotion"].items() if v == v})
        for src in ("en", lang):
            if r.get(f"hit_{src}_vector"):
                extra = (f"  fluency {r[f'fluency_{src}_vector']:.2f}  all-Bangla {100 * r[f'bangla_{src}_vector']:.0f}%"
                         if lang == "bn" else "")
                print(f"steered, {src} vector: target picked {fmt(r[f'hit_{src}_vector'])}  n {r[f'n_{src}_vector']}"
                      f"  strength {r[f'strength_{src}_vector']:.2f}{extra}")
        if "hit_en_minus_native" in r:
            d = r["hit_en_minus_native"]
            print(f"English − native: {100 * d[0]:+.0f} points [{100 * d[1]:+.0f}, {100 * d[2]:+.0f}]")
        if "control_base_rate" in r:
            print(f"controls (unsteered/random): any given emotion picked {100 * r['control_base_rate']:.0f}%, none "
                  f"{100 * r['control_none_share']:.0f}%, strength {r['strength_control']:.2f}"
                  + (f", fluency {r['fluency_control']:.2f}" if lang == "bn" else "") + f"  n {r['n_control']}")
        print(f"rater–rater agreement {100 * r['rater_rater_agreement'][0]:.0f}% ({r['rater_rater_agreement'][1]} pairs);"
              + " rater–judge " + ", ".join(f"{n} {100 * r[f'rater_judge_{n}'][0]:.0f}%" for n in ("local", "deepseek", "mistral")))


if __name__ == "__main__":
    main()
