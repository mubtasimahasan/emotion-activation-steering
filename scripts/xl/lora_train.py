"""
LoRA fine-tunes of the base model on Bangla, controlled (same tokens, same settings):
  --data emotion  the TEST-topic Bangla emotion stories (1,198). Vectors are always built from the TRAIN topics
                  (load_acts' default), so the fine-tuned model never saw the stories its vectors come from.
  --data neutral  Bangla Wikipedia paragraphs, chunked to the stories' length, with the same total token count.
  --data neutral_story emotionally neutral Bangla stories from the same generator, prompt
                  format and test topics (scripts/xl/neutral_stories.py), token-matched. --seed 0/1/2 for every arm.
Plain causal-LM loss on raw text. The adapter is merged and the full model saved, so every xl script can load it
by path (e.g. --model ft/llama31-bn-emotion; `ft` links to results/xl/models).

Usage: python scripts/xl/lora_train.py --model meta-llama/Llama-3.1-8B-Instruct --data emotion --out ft/llama31-bn-emotion
"""

import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling, Trainer, \
    TrainingArguments
from datasets import Dataset

from emoactsteer.xl.core import script_shares
from emoactsteer.xl.data import load_stories

NEUTRAL_STORIES = Path(__file__).resolve().parents[2] / "data" / "story_gen" / "neutral_stories_bn.jsonl"
WIKI = Path(os.environ.get("BN_WIKI", "data/external/wiki_bn/bn-00000.parquet"))


def wiki_chunks(tok, n_tokens, mean_chars, seed):
    import pyarrow.parquet as pq
    texts = pq.read_table(WIKI, columns=["text"]).column("text").to_pylist()
    random.Random(seed).shuffle(texts)
    out, total = [], 0
    for t in texts:
        for para in t.split("\n"):
            para = para.strip()
            if len(para) < mean_chars // 2 or script_shares(para).get("bengali", 0) < 0.9:
                continue
            para = para[:int(mean_chars * 1.5)]
            out.append(para)
            total += len(tok(para, add_special_tokens=False).input_ids)
            if total >= n_tokens:
                return out, total
    return out, total


def neutral_stories(tok, n_tokens, seed):
    """Emotionally neutral Bangla stories from the same generator and topics (neutral_stories.py),
    shuffled by seed and cut at the emotion set's token count."""
    rows = [json.loads(l) for l in NEUTRAL_STORIES.read_text(encoding="utf-8").splitlines() if l.strip()]
    texts = [r["text"] for r in rows if script_shares(r["text"]).get("bengali", 0) >= 0.9]
    random.Random(seed).shuffle(texts)
    out, total = [], 0
    for t in texts:
        out.append(t)
        total += len(tok(t, add_special_tokens=False).input_ids)
        if total >= n_tokens:
            break
    return out, total


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--data", choices=["emotion", "neutral", "neutral_story"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--adapter-only", action="store_true", help="save the rank-r adapter, not merged weights (disk)")
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2,
                   help="effective batch = batch-size x grad-accum (16 for every arm; batch 4 x 4 when GPU memory is short)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="20 texts, 2 steps")
    args = p.parse_args()
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    stories = [s["text"] for s in load_stories("bn") if s["split"] == "test"]
    n_tok = sum(len(tok(s, add_special_tokens=False).input_ids) for s in stories)
    got = n_tok
    if args.data == "emotion":
        texts = stories
    elif args.data == "neutral_story":
        texts, got = neutral_stories(tok, n_tok, args.seed)
        print(f"[lora] neutral_story: {len(texts)} neutral GPT-6 Luna stories, {got} tokens (target {n_tok})", flush=True)
    else:
        texts, got = wiki_chunks(tok, n_tok, sum(map(len, stories)) // len(stories), args.seed)
        print(f"[lora] neutral: {len(texts)} Wikipedia chunks, {got} tokens (target {n_tok})", flush=True)
    if args.smoke:
        texts = texts[:20]
    print(f"[lora] {args.data}: {len(texts)} texts; emotion-set tokens {n_tok}", flush=True)

    ds = Dataset.from_dict({"text": texts}).map(
        lambda b: tok(b["text"], truncation=True, max_length=args.max_len), batched=True, remove_columns=["text"])
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map={"": 0})
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                                                             "up_proj", "down_proj"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    out = Path(args.out)
    steps = int(len(ds) / (args.batch_size * args.grad_accum) * args.epochs)
    targs = TrainingArguments(output_dir=str(out) + "_ckpt", per_device_train_batch_size=args.batch_size,
                              gradient_accumulation_steps=args.grad_accum, num_train_epochs=args.epochs, learning_rate=args.lr,
                              lr_scheduler_type="cosine", warmup_steps=max(1, int(0.05 * steps)), logging_steps=10, save_strategy="no",
                              bf16=True, report_to=[], seed=args.seed, max_steps=2 if args.smoke else -1)
    tr = Trainer(model=model, args=targs, train_dataset=ds,
                 data_collator=DataCollatorForLanguageModeling(tok, mlm=False))
    res = tr.train()
    out.mkdir(parents=True, exist_ok=True)
    if args.adapter_only:   # disk: save only B (x scaling) and A per target matrix, as extract_lora.py does;
        from safetensors.torch import save_file   # load_lm merges them into the base in memory
        ad = {}
        for name, mod in model.named_modules():
            if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}):
                k = name.replace("base_model.model.", "", 1) + ".weight"
                ad[k + "::B"] = (mod.lora_B["default"].weight.float() * mod.scaling["default"]).to(torch.bfloat16).contiguous().cpu()
                ad[k + "::A"] = mod.lora_A["default"].weight.to(torch.bfloat16).contiguous().cpu()
        save_file(ad, str(out / "lora_extracted.safetensors"))
        model.base_model.model.config.save_pretrained(out)
        (out / "lora_extracted.json").write_text(json.dumps({"base": args.model, "rank": args.rank, "n_matrices": len(ad) // 2,
                                                             "note": "saved directly by lora_train.py --adapter-only"}, indent=1))
    else:
        model = model.merge_and_unload()
        model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    (out / "lora_info.json").write_text(json.dumps({
        "base": args.model, "data": args.data, "seed": args.seed, "train_tokens": got if args.data != "emotion" else n_tok, "n_texts": len(texts), "emotion_set_tokens": n_tok,
        "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size, "grad_accum": args.grad_accum, "rank": args.rank, "max_len": args.max_len,
        "train_loss": res.training_loss, "log": tr.state.log_history}, indent=1))
    print(f"[lora] saved {out} (train loss {res.training_loss:.3f})", flush=True)


if __name__ == "__main__":
    main()
