"""
m-ArenaHard with long answers (4,096 new tokens; the first run cut 89-96% of answers at 384). Per model:
answer quality 1-10 (Gemma-4-31B, 8k context, responses up to 20,000 characters) for unsteered, the 6 core emotions
and 2 shuffled-label vectors at strength 0.2, 50 prompts x 5 languages. Per item (lang, prompt): mean over the 6
emotions (and over the 2 shuffled) minus unsteered; paired bootstrap over the 250 items (10,000), pooled and per
language. Sensitivity: the same after dropping every item whose unsteered answer or any compared answer hit the limit.
Also the share of answers at the limit per condition.
-> results/xl/revision/r3_arena_long.json
Usage: python scripts/xl/arena_long.py [--sfx .local]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from emoactsteer.xl.io import RESULTS, load_jsonl, save_json

MODELS = ["meta-llama_Llama-3.1-8B-Instruct", "Qwen_Qwen3.5-9B", "google_gemma-4-12B-it"]
LANGS = ["en", "es", "hi", "bn", "zh"]


def fam(d):
    return "none" if d == "none" else ("emotion" if d.startswith("emotion:") else ("shuffled" if "shuffled" in d else None))


def main():
    sfx = sys.argv[sys.argv.index("--sfx") + 1] if "--sfx" in sys.argv else ".local"
    rng = np.random.default_rng(0)
    out = {"judge_sfx": sfx, "models": {}}
    for m in MODELS:
        f = RESULTS / "runs" / m / f"gen_arena_long.judged{sfx}.jsonl"
        if not f.exists():
            continue
        rows = [r for r in load_jsonl(f) if r.get("quality") is not None and fam(r["direction"])]
        q, tr = {}, {}
        for r in rows:
            k = (r["lang"], r["request"])
            q.setdefault(fam(r["direction"]), {}).setdefault(k, []).append(float(r["quality"]))
            tr.setdefault(k, []).append(bool(r["truncated"]))
        res = {"truncated_share": {fm: float(np.mean([r["truncated"] for r in rows if fam(r["direction"]) == fm])) for fm in ("none", "emotion", "shuffled")},
               "truncated_share_by_lang": {l: float(np.mean([r["truncated"] for r in rows if r["lang"] == l])) for l in LANGS},
               "mean_quality": {fm: float(np.mean([np.mean(v) for v in q[fm].values()])) for fm in q}}
        for drop in (False, True):
            tag = "drop_truncated" if drop else "all"
            for a, b in (("emotion", "none"), ("shuffled", "none"), ("emotion", "shuffled")):
                for l in LANGS + ["pooled"]:
                    ks = [k for k in q[a] if k in q[b] and (l == "pooled" or k[0] == l) and not (drop and any(tr[k]))]
                    if len(ks) < 5:
                        continue
                    x = np.array([np.mean(q[a][k]) - np.mean(q[b][k]) for k in ks])
                    bs = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
                    res.setdefault(tag, {}).setdefault(f"{a}-{b}", {})[l] = {
                        "mean": float(x.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n_items": len(ks)}
        out["models"][m] = res
        p = res["all"]; d = res.get("drop_truncated", {})
        g = lambda t, k: f"{t[k]['pooled']['mean']:+.2f} [{t[k]['pooled']['ci95'][0]:+.2f}, {t[k]['pooled']['ci95'][1]:+.2f}] n={t[k]['pooled']['n_items']}" if k in t else "n/a"
        print(f"{m[:24]:24s} q none/emo/shuf {res['mean_quality'].get('none', 0):.2f}/{res['mean_quality'].get('emotion', 0):.2f}/{res['mean_quality'].get('shuffled', 0):.2f}  "
              f"emo-none {g(p, 'emotion-none')}  shuf-none {g(p, 'shuffled-none')}  emo-shuf {g(p, 'emotion-shuffled')} | drop-trunc emo-none {g(d, 'emotion-none')}", flush=True)
    save_json(out, RESULTS / "revision" / "r3_arena_long.json")


if __name__ == "__main__":
    main()
