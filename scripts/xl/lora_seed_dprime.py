"""Bangla d' of each retrained seed-1/2 LoRA (<name>-s<k>r) vs the seed-0 model."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from emoactsteer.xl.io import RESULTS
for k in (1, 2):
    for a in ("emotion", "neutral", "neutral_story"):
        o, r = (RESULTS / "runs" / f"ft_llama31-bn-{a}-s{k}{x}" / "exp05_coherence.json" for x in ("", "r"))
        if r.exists():
            do, dr = (json.loads(p.read_text())["langs"]["bn"]["dprime_mean"] for p in (o, r))
            print(f"{a}-s{k}: seed0 {do:.3f}  retrained {dr:.3f}  diff {dr - do:+.3f}")
