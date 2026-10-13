"""
Validation sets for es / hi / zh by machine translation.
Translates the English intensity templates and implicit scenarios with a local instruction model (default
Gemma-4-31B-it, 8-bit; greedy). The {value} placeholder, the value lists and the expected emotions are copied
unchanged; a template whose translation loses the placeholder is retried, then left in English and reported.
The Bangla set (data/bn/validation) is also machine-translated into data/bn/validation_mt/ as a
check of translation quality: validation.py can be run on both and the scores compared.
-> data/<lang>/validation/{intensity_scales,implicit_scenarios}.json (+ translation_meta.json)

Usage: python scripts/xl/translate_validation.py [--langs es,hi,zh] [--model google/gemma-4-31B-it]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from emoactsteer.xl.core import chat_prompt, generate, load_lm

ROOT = Path(__file__).resolve().parents[2]
NAMES = {"es": "Spanish", "hi": "Hindi", "bn": "Bengali (Bangla)", "zh": "Simplified Chinese"}


def ask(lm, texts, lang, keep_placeholder):
    rule = (" Keep the placeholder {value} exactly as written (same braces, untranslated)." if keep_placeholder else "")
    prompts = [chat_prompt(lm, f"Translate the following text into natural, everyday {NAMES[lang]}, as a native "
                               f"speaker would write it.{rule} Output only the translation, nothing else.\n\n{t}")
               for t in texts]
    return [o.strip().strip('"').strip() for o in generate(lm, prompts, max_new_tokens=200, batch_size=8)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--langs", default="es,hi,zh,bn")
    p.add_argument("--model", default="google/gemma-4-31B-it")
    p.add_argument("--use-8bit", action="store_true", default=True)
    args = p.parse_args()
    src = ROOT / "data" / "validation"
    scales = json.loads((src / "intensity_scales.json").read_text())
    scen = json.loads((src / "implicit_scenarios.json").read_text())
    lm = load_lm(args.model, "auto", use_8bit=args.use_8bit)
    for lang in args.langs.split(","):
        out_d = ROOT / "data" / lang / ("validation_mt" if lang == "bn" else "validation")
        out_d.mkdir(parents=True, exist_ok=True)
        users = {k: v["template"].split("User:", 1)[1].rsplit("Assistant:", 1)[0].strip() for k, v in scales.items()}
        tr = dict(zip(users, ask(lm, list(users.values()), lang, True)))
        failed = []
        for k in [k for k, t in tr.items() if "{value}" not in t]:
            tr[k] = ask(lm, [users[k]], lang, True)[0]
            if "{value}" not in tr[k]:
                tr[k], _ = users[k], failed.append(k)
        new_scales = {k: dict(v, template=f"User: {tr[k]}\n\nAssistant:") for k, v in scales.items()}
        new_scen = [dict(s, scenario=t) for s, t in zip(scen, ask(lm, [s["scenario"] for s in scen], lang, False))]
        (out_d / "intensity_scales.json").write_text(json.dumps(new_scales, ensure_ascii=False, indent=2))
        (out_d / "implicit_scenarios.json").write_text(json.dumps(new_scen, ensure_ascii=False, indent=2))
        (out_d / "translation_meta.json").write_text(json.dumps(
            {"source": "data/validation (English)", "translator": args.model, "decoding": "greedy",
             "placeholder_failures_left_in_english": failed}, indent=2))
        print(f"[translate] {lang}: {len(new_scales)} templates, {len(new_scen)} scenarios -> {out_d}"
              + (f"; placeholder lost in {failed}" if failed else ""), flush=True)
        for k in list(tr)[:2]:
            print(f"   {k}: {tr[k]}", flush=True)
        print(f"   scenario 1: {new_scen[0]['scenario']}", flush=True)


if __name__ == "__main__":
    main()
