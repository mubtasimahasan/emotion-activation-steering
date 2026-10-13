"""Shared paths, arguments and loading helpers for scripts/xl/*."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from emoactsteer.xl.data import EMOTIONS, LANGS, ROOT
from emoactsteer.xl.geometry import label_vectors, neutral_basis

RESULTS = ROOT / "results" / "xl"
SMOKE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def base_parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--model", default=SMOKE_MODEL)
    p.add_argument("--langs", default=",".join(LANGS))
    p.add_argument("--device", default="auto")
    p.add_argument("--use-4bit", action="store_true")
    p.add_argument("--use-8bit", action="store_true", help="8-bit weights (e.g. Gemma-4-31B on one GPU)")
    p.add_argument("--smoke", action="store_true", help="tiny sizes, CPU-friendly, results under results/xl/smoke")
    p.add_argument("--layer", type=int, default=None, help="steering/summary layer (default: chosen layer file, else 2/3 depth)")
    p.add_argument("--seed", type=int, default=0)
    return p


def langs_of(args) -> List[str]:
    return [l.strip() for l in args.langs.split(",") if l.strip()]


def out_dir(model: str, smoke: bool) -> Path:
    d = RESULTS / ("smoke" if smoke else "runs") / model.replace("/", "_")
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, torch.Tensor):
            return o.tolist()
        return str(o)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=default), encoding="utf-8")
    print(f"[xl] wrote {path.relative_to(ROOT)}")


def save_jsonl(rows: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"[xl] wrote {path.relative_to(ROOT)} ({len(rows)} rows)")


def load_jsonl(path: Path) -> List[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_acts(d: Path, lang: str, split: Optional[str] = "train") -> dict:
    """
    Saved activations for one language. By default only TRAIN-topic stories are returned, so every vector
    and geometry score is built without the held-out topics (whose premises are the steering openings).
    split=None returns everything.
    """
    p = d / f"acts_{lang}.pt"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run scripts/xl/read_run.py first")
    a = torch.load(p, weights_only=False)
    if split is None or split not in set(a.get("split", [])) or len(set(a["split"])) == 1:
        return a
    keep = [i for i, s in enumerate(a["split"]) if s == split]
    idx = torch.tensor(keep)
    a["acts"] = {l: v[idx] for l, v in a["acts"].items()}
    for k in ("emotion", "topic", "split", "id", "text"):
        if k in a:
            a[k] = [a[k][i] for i in keep]
    return a


def steer_layer(d: Path, n_layers: int, override: Optional[int] = None) -> int:
    if override is not None:
        return override
    f = d / "chosen_layer.json"
    if f.exists():
        return json.loads(f.read_text())["layer"]
    return round(n_layers * 2 / 3)


def denoise_all(d: Path, langs: List[str]) -> bool:
    """Denoise with neutral texts only if every language has a neutral corpus (keeps languages comparable)."""
    return all(load_acts(d, l)["neutral"] for l in langs)


def emotion_vectors_at(d: Path, lang: str, layer: int, denoise: bool, labels_key: str = "emotion") -> Dict[str, torch.Tensor]:
    a = load_acts(d, lang)
    basis = neutral_basis(a["neutral"][layer].float()) if denoise else None
    return label_vectors(a["acts"][layer].float(), a[labels_key], basis, EMOTIONS if labels_key == "emotion" else None)


def shuffled_dirs(d: Path, lang: str, layer: int, denoise: bool, n: int) -> Dict[str, torch.Tensor]:
    """Shuffled-label null directions, the same construction as steer_gen.py --random-kind shuffled (used for collapse):
    emotion vectors built from the real stories with permuted labels (seed 100 + r), one emotion slot per seed."""
    from emoactsteer.xl.geometry import shuffled_labels
    a = load_acts(d, lang)
    basis = neutral_basis(a["neutral"][layer].float()) if denoise else None
    out = {}
    for r in range(n):
        sv = label_vectors(a["acts"][layer].float(), shuffled_labels(a["emotion"], seed=100 + r), basis, EMOTIONS)
        out[f"random:shuffled{r}"] = sv[EMOTIONS[r % len(EMOTIONS)]]
    return out


def random_unit(d_model: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(10_000 + seed)
    v = torch.randn(d_model, generator=g)
    return v / v.norm()


def norms(d: Path) -> Dict[int, float]:
    return {int(k): v for k, v in json.loads((d / "norms.json").read_text()).items()}


def strengths(arg: str) -> List[float]:
    return [float(x) for x in arg.split(",")]
