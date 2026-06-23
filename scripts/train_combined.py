"""
Full CPU fine-tuning on combined dataset (405 samples, 770 KB).
Uses all 80 cores + 128 GB RAM. 3 epochs.
"""
import json, torch, sys, random, os, time
from pathlib import Path

if __name__ == "__main__":
    os.environ["OMP_NUM_THREADS"] = "80"
    os.environ["MKL_NUM_THREADS"] = "80"
    torch.set_num_threads(80)

    BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
    DATASET_PATH = "data/combined_dataset.jsonl"
    OUTPUT_DIR = "output/adapter-combined"
    EPOCHS = 3
    BATCH_SIZE = 4
    GRAD_ACC = 2
    MAX_LENGTH = 512
    LR = 2e-4

    print("=" * 60)
    print(f"Fine-tuning on combined dataset")
    print(f"CPU threads: {torch.get_num_threads()}")
    print("=" * 60)

    samples = []
    with open(DATASET_PATH, encoding="utf-8") as f:
        for line in f:
            samples.append(json.loads(line))
    print(f"Total samples: {len(samples)}")

    random.seed(42)
    random.shuffle(samples)
    train_s = samples[:-30]
    eval_s = samples[-30:]
    print(f"Train: {len(train_s)}, Eval: {len(eval_s)}")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model, TaskType

    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, device_map="auto", torch_dtype=torch.float32, trust_remote_code=True,
    )
    lora = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj","v_proj","k_proj","o_proj"], lora_dropout=0.05, bias="none", task_type=TaskType.CAUSAL_LM)
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable: {trainable/1e3:.1f}K / {sum(p.numel() for p in model.parameters())/1e6:.0f}M total")

    fmt = lambda i, o: f"### Instruction:\n{i}\n\n### Response:\n{o}"
    print("Tokenizing...")
    texts = [fmt(s["instruction"], s["output"]) for s in train_s]
    tok = tokenizer(texts, truncation=True, padding="max_length", max_length=MAX_LENGTH, return_tensors="pt")
    eval_texts = [fmt(s["instruction"], s["output"]) for s in eval_s]
    eval_tok = tokenizer(eval_texts, truncation=True, padding="max_length", max_length=MAX_LENGTH, return_tensors="pt")

    from datasets import Dataset as HFDataset
    train_ds = HFDataset.from_dict({"input_ids": tok["input_ids"].tolist(), "attention_mask": tok["attention_mask"].tolist(), "labels": tok["input_ids"].tolist()})
    eval_ds = HFDataset.from_dict({"input_ids": eval_tok["input_ids"].tolist(), "attention_mask": eval_tok["attention_mask"].tolist(), "labels": eval_tok["input_ids"].tolist()})

    from transformers import TrainingArguments, Trainer, DefaultDataCollator
    out_dir = Path(OUTPUT_DIR); out_dir.mkdir(parents=True, exist_ok=True)

    args = TrainingArguments(
        output_dir=str(out_dir), num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE, gradient_accumulation_steps=GRAD_ACC,
        learning_rate=LR, warmup_steps=20, logging_steps=5,
        save_strategy="no", fp16=False, bf16=False,
        report_to="none", dataloader_num_workers=0,
        remove_unused_columns=False, optim="adamw_torch",
        eval_strategy="steps", eval_steps=50,
        ddp_find_unused_parameters=False,
    )
    data_collator = DefaultDataCollator()
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds, data_collator=data_collator)

    print("\nTraining (3 epochs, 405 samples)...")
    t0 = time.time()
    trainer.train()
    t1 = time.time()
    print(f"\nTraining completed in {(t1-t0)/60:.1f} minutes")

    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    print(f"Adapter saved to {out_dir}")
