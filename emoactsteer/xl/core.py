"""
Core model utilities for the cross-lingual (xl) experiments.

Everything here works on HuggingFace causal LMs through forward hooks on the
decoder blocks, batched, on GPU or CPU:
  - load_lm            load a model + tokenizer (bf16 on GPU, fp32 on CPU)
  - read_acts          residual-stream activations per layer (mean over tokens or last token)
  - residual_norms     typical activation size per layer (to turn a strength fraction into a vector size)
  - steering           context manager that adds vectors to chosen layers at every position
  - generate           batched greedy / sampled generation
  - choice_logits      forward-only multiple-choice readout (logit of each option letter)
  - script_shares      which alphabet a text is written in (collapse detection)
"""

from __future__ import annotations

import contextlib
import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import torch
from pathlib import Path
import torch.nn.functional as F


@dataclass
class LM:
    model: torch.nn.Module
    tok: object
    name: str
    n_layers: int
    d_model: int
    device: torch.device

    @property
    def slug(self) -> str:
        return self.name.replace("/", "_")




def _with_bos(lm, texts):
    """Prepend the BOS token to raw texts when the model expects one but its tokenizer does not add it
    (Gemma-4: its chat template starts with <bos>, yet tokenizing plain text omits it, and Gemma's
    hidden states without <bos> carry almost no content signal). No-op for Llama (adds BOS itself),
    Qwen (no BOS token) and models without a chat template (BLOOMZ)."""
    need = getattr(lm, "_needs_bos", None)
    if need is None:
        bos = lm.tok.bos_token
        tmpl = getattr(lm.tok, "chat_template", None) or ""
        ids = lm.tok("x").input_ids
        need = bool(bos) and (bos in tmpl or "bos_token" in tmpl) and (not ids or ids[0] != lm.tok.bos_token_id)
        lm._needs_bos = need
    return [t if t.startswith(lm.tok.bos_token) else lm.tok.bos_token + t for t in texts] if need else list(texts)

def _forward_last(lm, enc):
    """Forward pass that computes logits for the last position only (full-vocab logits for every
    position of a long batch can take >20 GB)."""
    try:
        return lm.model(**enc, logits_to_keep=1)
    except TypeError:
        return lm.model(**enc)

def load_lm(name: str, device: str = "auto", use_4bit: bool = False, dtype: Optional[str] = None,
            use_8bit: bool = False) -> LM:
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if dtype is None:
        dtype = "bfloat16" if device != "cpu" else "float32"
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = {}
    if use_8bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        kwargs["device_map"] = "auto"
    elif use_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
        kwargs["device_map"] = "auto"
    else:
        kwargs["torch_dtype"] = getattr(torch, dtype)
        kwargs["device_map"] = device
    lora_dir = Path(name) if Path(name).is_dir() else None
    if lora_dir is not None and (lora_dir / "lora_extracted.safetensors").exists() and not list(lora_dir.glob("model*.safetensors")):
        # adapter-only fine-tune (lora_train.py --adapter-only or extract_lora.py) -> base + B @ A, merged in memory
        import json as _json
        from safetensors.torch import load_file
        base = _json.loads((lora_dir / "lora_extracted.json").read_text())["base"]
        model = AutoModelForCausalLM.from_pretrained(base, **kwargs)
        ad, sd, n = load_file(str(lora_dir / "lora_extracted.safetensors")), model.state_dict(), 0
        with torch.no_grad():
            for k in sd:
                if k + "::B" in ad:
                    w = sd[k]
                    w.copy_((w.float() + ad[k + "::B"].float().to(w.device) @ ad[k + "::A"].float().to(w.device)).to(w.dtype)); n += 1
        assert n == int(_json.loads((lora_dir / "lora_extracted.json").read_text())["n_matrices"]), f"merged {n} matrices"
        print(f"[xl] {name}: merged adapter ({n} matrices) into {base} in memory")
    else:
        model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    model.eval()
    cfg = model.config
    cfg = getattr(cfg, "text_config", cfg)  # multimodal wrappers (e.g. Gemma 3)
    lm = LM(model, tok, name, cfg.num_hidden_layers, cfg.hidden_size, next(model.parameters()).device)
    print(f"[xl] loaded {name}: {lm.n_layers} layers, d={lm.d_model}, device={lm.device}, dtype={dtype}")
    return lm


def layers_module(model) -> torch.nn.ModuleList:
    for path in ("model.layers", "model.language_model.layers", "model.model.layers",
                 "transformer.h", "gpt_neox.layers", "language_model.model.layers"):
        obj = model
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
            return obj
        except AttributeError:
            continue
    raise AttributeError("could not find the decoder layer list of this model")


def chat_prompt(lm: LM, user: str, system: Optional[str] = None) -> str:
    """User turn formatted with the model's chat template, ending where the assistant starts."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    if getattr(lm.tok, "chat_template", None):
        kwargs = {}
        if "qwen3" in lm.name.lower():
            kwargs["enable_thinking"] = False  # Qwen3: answer directly, no thinking block
        try:
            return lm.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kwargs)
        except Exception:
            # some templates (Gemma) reject a system role: fold it into the user turn
            msgs = [{"role": "user", "content": (system + "\n\n" if system else "") + user}]
            return lm.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kwargs)
    return (system + "\n\n" if system else "") + user + "\n"


def default_layers(n_layers: int, step: int = 1) -> List[int]:
    return list(range(0, n_layers, step)) + ([n_layers - 1] if (n_layers - 1) % step else [])


# ---------------------------------------------------------------------------
# Reading activations
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _capture(lm: LM, layers: Sequence[int]):
    store: Dict[int, torch.Tensor] = {}
    mods = layers_module(lm.model)

    def make(l):
        def hook(_m, _i, out):
            store[l] = (out[0] if isinstance(out, tuple) else out).detach()
        return hook

    handles = [mods[l].register_forward_hook(make(l)) for l in layers]
    try:
        yield store
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def read_acts(lm: LM, texts: Sequence[str], layers: Sequence[int], mode: str = "mean",
              skip_tokens: int = 0, batch_size: int = 8, max_len: int = 512,
              add_special_tokens: bool = True) -> Dict[int, torch.Tensor]:
    """
    Residual-stream output of each layer in `layers`, one vector per text.
      mode="mean": average over the text's tokens, skipping the first `skip_tokens`
                   (all tokens are used when a text is shorter than that).
      mode="last": the last token (e.g. the position just before the assistant answers).
    Returns {layer: float32 tensor (n_texts, d_model)} on CPU.
    """
    lm.tok.padding_side = "right"
    out = {l: [] for l in layers}
    for i in range(0, len(texts), batch_size):
        batch = list(texts[i:i + batch_size])
        if add_special_tokens:
            batch = _with_bos(lm, batch)
        enc = lm.tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_len,
                     add_special_tokens=add_special_tokens).to(lm.device)
        mask = enc["attention_mask"]
        lengths = mask.sum(1)
        with _capture(lm, layers) as store:
            _forward_last(lm, enc)
        for l in layers:
            h = store[l].float()
            if mode == "last":
                idx = (lengths - 1).clamp(min=0)
                vec = h[torch.arange(h.shape[0]), idx]
            else:
                m = mask.clone().float()
                for b, n in enumerate(lengths.tolist()):
                    if n > skip_tokens:
                        m[b, :skip_tokens] = 0
                vec = (h * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
            out[l].append(vec.cpu())
    return {l: torch.cat(v) for l, v in out.items()}


MASSIVE_RATIO = 100.0  # a dimension is "massive" if its mean |activation| exceeds 100x the median dimension's


@torch.no_grad()
def residual_norms(lm: LM, texts: Sequence[str], layers: Sequence[int], batch_size: int = 8,
                   massive_ratio: Optional[float] = MASSIVE_RATIO, return_info: bool = False):
    """
    Typical residual-stream size per layer: the mean per-token L2 norm over all tokens of `texts`, leaving out
    massive-activation dimensions (Sun et al., 2024): dimensions whose mean |activation| exceeds `massive_ratio`
    x the median dimension's. Such dimensions are near-constant offsets (e.g. one Gemma-4 dimension holds ~98% of
    the norm), so including them makes the same steering fraction a much larger push in some models than others.
    massive_ratio=None gives the plain mean norm. With return_info, also returns the raw norms and the excluded dims.
    """
    lm.tok.padding_side = "right"

    def passes(fn):
        for i in range(0, len(texts), batch_size):
            enc = lm.tok(_with_bos(lm, texts[i:i + batch_size]), return_tensors="pt", padding=True,
                         truncation=True, max_length=512).to(lm.device)
            mask = enc["attention_mask"].bool()
            with _capture(lm, layers) as store:
                _forward_last(lm, enc)
            fn(store, mask)

    count = [0]
    abs_sum = {l: 0.0 for l in layers}
    raw = {l: 0.0 for l in layers}

    def first(store, mask):
        for l in layers:
            h = store[l].float()[mask]
            abs_sum[l] = abs_sum[l] + h.abs().sum(0)
            raw[l] += h.norm(dim=-1).sum().item()
        count[0] += int(mask.sum().item())

    passes(first)
    n = max(count[0], 1)
    raw = {l: raw[l] / n for l in layers}
    if massive_ratio is None:
        return (raw, {"raw": raw, "massive_dims": {}}) if return_info else raw
    massive = {}
    for l in layers:
        m = abs_sum[l] / n
        massive[l] = torch.nonzero(m > massive_ratio * m.median()).flatten()
    robust = {l: 0.0 for l in layers}

    def second(store, mask):
        for l in layers:
            h = store[l].float()[mask]
            if len(massive[l]):
                h[:, massive[l]] = 0
            robust[l] += h.norm(dim=-1).sum().item()

    passes(second)
    robust = {l: robust[l] / n for l in layers}
    if return_info:
        return robust, {"raw": raw, "massive_dims": {l: massive[l].tolist() for l in layers}, "ratio": massive_ratio}
    return robust


# ---------------------------------------------------------------------------
# Steering
# ---------------------------------------------------------------------------

def scaled(unit_vec: torch.Tensor, strength: float, norm: float) -> torch.Tensor:
    """strength (fraction of typical activation size) x norm x unit direction."""
    return strength * norm * F.normalize(unit_vec.float().flatten(), dim=0)


@contextlib.contextmanager
def steering(lm: LM, vectors: Dict[int, torch.Tensor]):
    """Add vectors[layer] to that layer's output at every position (prompt and generated tokens)."""
    mods = layers_module(lm.model)

    def make(v):
        def hook(_m, _i, out):
            is_tuple = isinstance(out, tuple)
            h = out[0] if is_tuple else out
            h = h + v.to(h.device, h.dtype)
            return (h,) + tuple(out[1:]) if is_tuple else h
        return hook

    handles = [mods[l].register_forward_hook(make(v)) for l, v in vectors.items() if v is not None]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


# ---------------------------------------------------------------------------
# Generation and readouts
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate(lm: LM, prompts: Sequence[str], max_new_tokens: int = 64, batch_size: int = 8,
             do_sample: bool = False, temperature: float = 0.7, seed: int = 0) -> List[str]:
    lm.tok.padding_side = "left"
    outs: List[str] = []
    for i in range(0, len(prompts), batch_size):
        batch = list(prompts[i:i + batch_size])
        enc = lm.tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(lm.device)
        if do_sample:
            torch.manual_seed(seed + i)
        gen = lm.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=do_sample,
                                temperature=temperature if do_sample else None,
                                top_p=None, top_k=None,
                                pad_token_id=lm.tok.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        outs += lm.tok.batch_decode(new, skip_special_tokens=True)
    return outs


@torch.no_grad()
def choice_logits(lm: LM, prompts: Sequence[str], options: Sequence[str] = ("A", "B"),
                  batch_size: int = 8) -> torch.Tensor:
    """
    Logit of each option letter as the model's next token after each prompt
    (prompts should end where the answer starts). Returns (n_prompts, n_options).
    """
    ids = []
    for o in options:
        cand = lm.tok.encode(o, add_special_tokens=False) or lm.tok.encode(" " + o, add_special_tokens=False)
        ids.append(cand[0])
    lm.tok.padding_side = "left"
    rows = []
    for i in range(0, len(prompts), batch_size):
        enc = lm.tok(list(prompts[i:i + batch_size]), return_tensors="pt", padding=True,
                     add_special_tokens=False).to(lm.device)
        logits = _forward_last(lm, enc).logits[:, -1, :].float()
        rows.append(logits[:, ids].cpu())
    return torch.cat(rows)


@torch.no_grad()
def continuation_nll(lm: LM, prompts: Sequence[str], texts: Sequence[str], batch_size: int = 8) -> List[float]:
    """
    Mean per-token negative log-likelihood of each text as a continuation of its prompt, under the
    UNSTEERED model. Garbled output (right alphabet, not real language) scores high; used with
    script detection to call collapse without a judge.
    """
    lm.tok.padding_side = "right"
    out: List[float] = []
    for i in range(0, len(texts), batch_size):
        ps, ts = list(prompts[i:i + batch_size]), list(texts[i:i + batch_size])
        p_ids = [lm.tok.encode(p, add_special_tokens=False) for p in ps]
        t_ids = [lm.tok.encode(t, add_special_tokens=False) or [lm.tok.eos_token_id] for t in ts]
        seqs = [a + b for a, b in zip(p_ids, t_ids)]
        n = max(map(len, seqs))
        ids = torch.full((len(seqs), n), lm.tok.pad_token_id)
        mask = torch.zeros((len(seqs), n), dtype=torch.long)
        for j, sq in enumerate(seqs):
            ids[j, :len(sq)] = torch.tensor(sq)
            mask[j, :len(sq)] = 1
        logits = lm.model(input_ids=ids.to(lm.device), attention_mask=mask.to(lm.device)).logits
        # log-softmax only over each text's own span, one row at a time: a full-batch float copy of
        # (batch x length x vocab) runs out of memory on large vocabularies (Gemma-4: 262k)
        for j, (a, b) in enumerate(zip(p_ids, t_ids)):
            lo, hi = len(a) - 1, len(a) - 1 + len(b)
            lp = torch.log_softmax(logits[j, lo:hi].float(), -1)
            tgt = ids[j, lo + 1:hi + 1].to(lm.device)
            out.append(float(-lp.gather(-1, tgt.unsqueeze(-1)).mean()))
        del logits
    return out


# ---------------------------------------------------------------------------
# Script detection (collapse)
# ---------------------------------------------------------------------------

_SCRIPT_OF_LANG = {"en": "latin", "es": "latin", "hi": "devanagari", "bn": "bengali", "zh": "han", "sw": "latin"}


def _script(ch: str) -> Optional[str]:
    o = ord(ch)
    if 0x0900 <= o <= 0x097F:
        return "devanagari"
    if 0x0980 <= o <= 0x09FF:
        return "bengali"
    if 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF:
        return "han"
    if 0x3040 <= o <= 0x30FF:
        return "kana"
    if 0x0400 <= o <= 0x04FF:
        return "cyrillic"
    if 0x0600 <= o <= 0x06FF:
        return "arabic"
    if ch.isalpha() and "LATIN" in unicodedata.name(ch, ""):
        return "latin"
    if ch.isalpha():
        return "other"
    return None


def script_shares(text: str) -> Dict[str, float]:
    counts: Dict[str, int] = {}
    for ch in text:
        s = _script(ch)
        if s:
            counts[s] = counts.get(s, 0) + 1
    total = sum(counts.values())
    return {k: v / total for k, v in counts.items()} if total else {}


def collapse_info(text: str, lang: str, threshold: float = 0.5) -> dict:
    """Is the output in the expected alphabet? If not, which alphabet took over?"""
    shares = script_shares(text)
    target = _SCRIPT_OF_LANG[lang]
    own = shares.get(target, 0.0)
    dominant = max(shares, key=shares.get) if shares else None
    words = re.findall(r"\w+", text)
    repetitive = len(words) >= 8 and len(set(words)) / len(words) < 0.3
    return {"target_share": round(own, 3), "dominant": dominant,
            "off_script": bool(shares) and own < threshold,
            "empty": not shares, "repetitive": repetitive,
            "collapsed": (not shares) or own < threshold or repetitive}
