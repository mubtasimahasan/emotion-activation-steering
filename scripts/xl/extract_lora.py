"""
Recover a LoRA adapter from a merged fine-tune. lora_train.py merged each adapter into the base model and saved
only the merged weights. A rank-r LoRA changes each target matrix by an exactly rank-r delta, so the adapter can be
recovered by a truncated SVD of (merged - base) per target matrix (up to bf16 rounding), which lets the merged
weights be deleted for disk space and recreated without retraining.
  extract: -> <model dir>/lora_extracted.pt {name: (B [out, r], A [r, in]) in bf16} + check of the reconstruction error
  merge:   recreate model.safetensors = base + B @ A (for a later rerun)
Usage: python scripts/xl/extract_lora.py extract|merge <merged dir> [--base meta-llama/Llama-3.1-8B-Instruct] [--rank 16]
"""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def base_weights(base):
    from huggingface_hub import snapshot_download
    d = Path(snapshot_download(base, allow_patterns=["*.safetensors", "*.json"]))
    w = {}
    for f in sorted(d.glob("*.safetensors")):
        w.update(load_file(str(f)))
    return w


def extract(mdir, base, rank):
    mdir = Path(mdir)
    merged = {}
    for f in sorted(mdir.glob("*.safetensors")):
        merged.update(load_file(str(f)))
    bw = base_weights(base)
    out, errs, other = {}, [], 0.0
    for k, m in merged.items():
        b = bw[k]
        if any(t in k for t in TARGETS) and k.endswith(".weight"):
            delta = m.float() - b.float()
            # the delta is exactly rank-r plus bf16 rounding, so a randomized low-rank SVD recovers it (much faster)
            U, S, V = torch.svd_lowrank(delta, q=rank + 8, niter=4)
            B = (U[:, :rank] * S[:rank]).to(torch.bfloat16).contiguous()
            A = V[:, :rank].T.to(torch.bfloat16).contiguous()
            rec = b.float() + B.float() @ A.float()
            errs.append(float((rec.to(torch.bfloat16).float() - m.float()).abs().max()))
            out[k + "::B"], out[k + "::A"] = B, A
        else:
            other = max(other, float((m.float() - b.float()).abs().max()))
    save_file(out, str(mdir / "lora_extracted.safetensors"))
    info = {"base": base, "rank": rank, "n_matrices": len(errs), "max_abs_reconstruction_error": max(errs),
            "max_abs_diff_non_target_tensors": other,
            "note": "merged = base + B @ A per target matrix; recreate with extract_lora.py merge"}
    (mdir / "lora_extracted.json").write_text(json.dumps(info, indent=1))
    print(f"[extract] {mdir.name}: {len(errs)} matrices, max reconstruction error {max(errs):.2e}, "
          f"non-target max diff {other:.2e}", flush=True)


def merge(mdir, base):
    mdir = Path(mdir)
    lora = load_file(str(mdir / "lora_extracted.safetensors"))
    w = base_weights(base)
    for k in list(w):
        if k + "::B" in lora:
            w[k] = (w[k].float() + lora[k + "::B"].float() @ lora[k + "::A"].float()).to(torch.bfloat16)
    save_file(w, str(mdir / "model.safetensors"), metadata={"format": "pt"})
    print(f"[merge] wrote {mdir / 'model.safetensors'}", flush=True)


if __name__ == "__main__":
    a = sys.argv
    base = a[a.index("--base") + 1] if "--base" in a else "meta-llama/Llama-3.1-8B-Instruct"
    rank = int(a[a.index("--rank") + 1]) if "--rank" in a else 16
    {"extract": lambda: extract(a[2], base, rank), "merge": lambda: merge(a[2], base)}[a[1]]()
