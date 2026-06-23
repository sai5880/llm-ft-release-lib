"""
Phase 3: QLoRA Fine-tuning
==========================
Fine-tunes a ~1.5-2B parameter LLM on the synthetic dataset.

Requirements:
  pip install torch transformers accelerate peft bitsandbytes datasets trl

Usage:
  python scripts/fine_tune.py                          # Full training
  python scripts/fine_tune.py --dry-run                 # Check setup only
  python scripts/fine_tune.py --resume /path/to/adapter # Resume from adapter
"""

import json
import os
import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def parse_args():
    parser = argparse.ArgumentParser(description="QLoRA fine-tune a 2B model")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct",
                        help="Base model to fine-tune")
    parser.add_argument("--dataset", default="data/training_dataset.jsonl",
                        help="Path to training dataset (JSONL)")
    parser.add_argument("--output-dir", default="output/adapter",
                        help="Output directory for LoRA adapter")
    parser.add_argument("--merged-output", default="output/merged",
                        help="Output directory for merged model")
    parser.add_argument("--dry-run", action="store_true",
                        help="Check setup without training")
    parser.add_argument("--resume", default=None,
                        help="Resume from adapter path")
    parser.add_argument("--merge", action="store_true",
                        help="Merge LoRA weights into base model after training")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-acc", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    return parser.parse_args()


def check_setup():
    """Verify all required packages are installed."""
    missing = []
    for pkg in ["torch", "transformers", "accelerate", "peft", "bitsandbytes", "datasets"]:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)

    if missing:
        print(f"Missing packages: {', '.join(missing)}")
        print(f"Install with: pip install {' '.join(missing)} trl")
        return False

    import torch
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA devices: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  [{i}] {torch.cuda.get_device_name(i)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
    else:
        print("WARNING: No CUDA GPU detected. Training will be very slow on CPU.")

    return True


def format_chat(instruction, output):
    """Format as chat for instruct-tuned models."""
    return {
        "messages": [
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": output},
        ]
    }


def format_text(instruction, output):
    """Format as plain text for base/code models."""
    return f"### Instruction:\n{instruction}\n\n### Response:\n{output}"


def load_dataset(path, max_samples=None):
    """Load and format the training dataset."""
    from datasets import Dataset as HFDataset

    samples = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            sample = json.loads(line)
            samples.append(format_text(sample["instruction"], sample["output"]))

    print(f"Loaded {len(samples)} training samples")
    return HFDataset.from_dict({"text": samples})


def train(args):
    """Run the full fine-tuning pipeline."""
    import torch
    from transformers import (
        AutoTokenizer, AutoModelForCausalLM,
        BitsAndBytesConfig, TrainingArguments,
        DataCollatorForLanguageModeling,
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from datasets import Dataset as HFDataset
    from transformers import Trainer

    print(f"\n{'=' * 60}")
    print("Phase 3: QLoRA Fine-tuning")
    print(f"{'=' * 60}\n")

    # ── Load dataset ──
    print("Loading dataset...")
    dataset = load_dataset(args.dataset)
    split = dataset.train_test_split(test_size=0.05, seed=42)
    train_data = split["train"]
    eval_data = split["test"]

    # ── Load tokenizer ──
    print(f"Loading tokenizer: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        trust_remote_code=True,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Tokenize dataset ──
    def tokenize_fn(batch):
        result = tokenizer(
            batch["text"],
            truncation=True,
            padding=False,
            max_length=args.max_length,
        )
        result["labels"] = result["input_ids"].copy()
        return result

    print("Tokenizing dataset...")
    train_data = train_data.map(tokenize_fn, batched=True, remove_columns=["text"])
    eval_data = eval_data.map(tokenize_fn, batched=True, remove_columns=["text"])

    # ── Load model with QLoRA config ──
    print(f"Loading base model: {args.base_model}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )

    print(f"Model loaded. Trainable params before LoRA: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f}M")

    # ── Apply LoRA ──
    model = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    print(f"Trainable params after LoRA: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f}M")

    # ── Training arguments ──
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_acc,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        logging_steps=10,
        save_strategy="epoch",
        evaluation_strategy="epoch",
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        bf16=False,
        report_to="none",
        dataloader_num_workers=0,
        remove_unused_columns=False,
        optim="adamw_torch",
    )

    # ── Data collator ──
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    # ── Trainer ──
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=eval_data,
        data_collator=data_collator,
    )

    # ── Train ──
    print("\nStarting training...")
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"\nAdapter saved to {output_dir}")

    # ── Optionally merge weights ──
    if args.merge:
        print("\nMerging LoRA weights into base model...")
        merged_dir = Path(args.merged_output)
        merged_dir.mkdir(parents=True, exist_ok=True)

        merged = model.merge_and_unload()
        merged.save_pretrained(str(merged_dir))
        tokenizer.save_pretrained(str(merged_dir))
        print(f"Merged model saved to {merged_dir}")

    print("\nDone!")


def main():
    args = parse_args()

    if not check_setup():
        sys.exit(1)

    if args.dry_run:
        print("Dry run: setup verified successfully.")
        return

    if args.resume:
        print(f"Resume mode not fully implemented. Loading from {args.resume}")
        # TODO: implement resume logic
        pass

    train(args)


if __name__ == "__main__":
    main()
