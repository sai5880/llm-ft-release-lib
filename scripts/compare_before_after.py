"""
Before vs After Fine-tuning Comparison
=======================================
Tests the same prompts on:
  (A) Base model (Qwen2.5-1.5B-Instruct) — no fine-tuning
  (B) LoRA fine-tuned model (output/adapter-cpu-test)

Output: data/comparison_results.json + printed table
"""

import json
import sys
import time
import torch
from pathlib import Path

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_PATH = "output/adapter-cpu-test"
OUTPUT_PATH = "data/comparison_results.json"
MAX_NEW_TOKENS = 150
TEMPERATURE = 0.7

TEST_PROMPTS = [
    "How to install PyTorch with CUDA support?",
    "Give me libraries for LLM training",
    "What is the difference between LoRA and QLoRA?",
    "Write a simple PyTorch training loop",
    "What CUDA version does TensorFlow 2.15.0 require?",
]


def load_base_model():
    """Load base model without LoRA."""
    from transformers import AutoTokenizer, AutoModelForCausalLM
    print(f"  Loading base model: {BASE_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, device_map="auto", torch_dtype=torch.float32, trust_remote_code=True,
    )
    return tokenizer, model


def load_finetuned_model():
    """Load base model WITH LoRA adapter."""
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    print(f"  Loading base model: {BASE_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, device_map="auto", torch_dtype=torch.float32, trust_remote_code=True,
    )
    print(f"  Loading LoRA adapter: {ADAPTER_PATH}")
    model = PeftModel.from_pretrained(base, ADAPTER_PATH)
    return tokenizer, model


def generate(tokenizer, model, prompt):
    """Generate a response for a given prompt."""
    formatted = f"### Instruction:\n{prompt}\n\n### Response:\n"
    inputs = tokenizer(formatted, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return generated.strip()


def compare():
    print("=" * 70)
    print("BEFORE vs AFTER Fine-tuning Comparison")
    print("=" * 70)
    print(f"Base model: {BASE_MODEL}")
    print(f"Adapter:    {ADAPTER_PATH}")
    print(f"Prompts:    {len(TEST_PROMPTS)}")
    print()

    results = []

    # ── Run BEFORE (base model) ──
    print("[A] Loading BASE model (untrained)...")
    t0 = time.time()
    tok_base, model_base = load_base_model()
    t1 = time.time()
    print(f"    Loaded in {t1-t0:.1f}s")

    before = []
    print("\n    Generating responses (BEFORE)...")
    for i, prompt in enumerate(TEST_PROMPTS):
        print(f"    [{i+1}/{len(TEST_PROMPTS)}] {prompt[:60]}...")
        t0 = time.time()
        resp = generate(tok_base, model_base, prompt)
        t1 = time.time()
        before.append({"prompt": prompt, "response": resp, "time_sec": round(t1-t0, 1)})
        print(f"      ({t1-t0:.1f}s) {resp[:80]}...")

    # Free memory
    del model_base
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # ── Run AFTER (fine-tuned) ──
    print(f"\n[B] Loading FINE-TUNED model (LoRA adapter)...")
    t0 = time.time()
    tok_ft, model_ft = load_finetuned_model()
    t1 = time.time()
    print(f"    Loaded in {t1-t0:.1f}s")

    after = []
    print("\n    Generating responses (AFTER)...")
    for i, prompt in enumerate(TEST_PROMPTS):
        print(f"    [{i+1}/{len(TEST_PROMPTS)}] {prompt[:60]}...")
        t0 = time.time()
        resp = generate(tok_ft, model_ft, prompt)
        t1 = time.time()
        after.append({"prompt": prompt, "response": resp, "time_sec": round(t1-t0, 1)})
        print(f"      ({t1-t0:.1f}s) {resp[:80]}...")

    del model_ft

    # ── Save results FIRST (before any print that might crash) ──
    results = {
        "base_model": BASE_MODEL,
        "adapter_path": ADAPTER_PATH,
        "max_new_tokens": MAX_NEW_TOKENS,
        "temperature": TEMPERATURE,
        "before": before,
        "after": after,
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {OUTPUT_PATH}")

    # ── Build comparison ──
    LINE = "-" * 70
    print("\n" + "=" * 70)
    print("COMPARISON RESULTS")
    print("=" * 70)

    for i in range(len(TEST_PROMPTS)):
        print(f"\n{LINE}")
        print(f"Q{i+1}: {TEST_PROMPTS[i]}")
        print(f"{LINE}")
        print(f"\n  [BEFORE] ({before[i]['time_sec']}s):")
        print(f"  {before[i]['response'][:300]}")
        print(f"\n  [AFTER]  ({after[i]['time_sec']}s):")
        print(f"  {after[i]['response'][:300]}")
        print()

    # ── Analysis ──
    print("=" * 70)
    print("ANALYSIS")
    print("=" * 70)
    improved = 0
    same_quality = 0
    for i in range(len(TEST_PROMPTS)):
        b = before[i]["response"].lower()
        a = after[i]["response"].lower()
        b_has_format = "```" in b or "pip install" in b or "|" in b
        a_has_format = "```" in a or "pip install" in a or "|" in a
        if a_has_format and not b_has_format:
            print(f"  Q{i+1}: AFTER better (uses structured format)")
            improved += 1
        elif a_has_format == b_has_format:
            print(f"  Q{i+1}: Similar quality (both {'have' if a_has_format else 'lack'} structure)")
            same_quality += 1
        else:
            print(f"  Q{i+1}: BEFORE better")
    print()
    print(f"  AFTER improved format:  {improved}/{len(TEST_PROMPTS)}")
    print(f"  Similar quality:        {same_quality}/{len(TEST_PROMPTS)}")
    print(f"  BEFORE better:          {len(TEST_PROMPTS) - improved - same_quality}/{len(TEST_PROMPTS)}")

    print(f"\n  Full results saved to: {OUTPUT_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    compare()
