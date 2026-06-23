"""
Continue fine-tuning from existing adapter for more epochs.
Trains for 3 more epochs on the release dataset.
"""
import sys, json, torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_PATH = "output/adapter-cpu-test"
DATASET_PATH = "data/release_dataset.jsonl"
MAX_SAMPLES = 50
EPOCHS = 3
BATCH_SIZE = 2
GRAD_ACC = 2
MAX_LENGTH = 512
LR = 2e-4

print("=" * 60)
print("Continue fine-tuning: 3 more epochs")
print("=" * 60)

# Load dataset
samples = []
with open(DATASET_PATH, encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i >= MAX_SAMPLES:
            break
        samples.append(json.loads(line))
print(f"Dataset: {len(samples)} samples")

from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

from peft import PeftModel
from transformers import AutoModelForCausalLM

print("Loading base model + existing adapter...")
base = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL, device_map="auto", torch_dtype=torch.float32, trust_remote_code=True,
)
model = PeftModel.from_pretrained(base, ADAPTER_PATH)
model.train()
for name, param in model.named_parameters():
    param.requires_grad_(any(k in name for k in ["lora_A", "lora_B"]))
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable params: {trainable/1e3:.1f}K")

# Tokenize
texts = [f"### Instruction:\n{s['instruction']}\n\n### Response:\n{s['output']}" for s in samples]
tok = tokenizer(texts, truncation=True, padding="max_length", max_length=MAX_LENGTH, return_tensors="pt")
from datasets import Dataset as HFDataset
dataset = HFDataset.from_dict({
    "input_ids": tok["input_ids"].tolist(),
    "attention_mask": tok["attention_mask"].tolist(),
    "labels": tok["input_ids"].tolist(),
})

from transformers import TrainingArguments, Trainer, DefaultDataCollator
output_dir = Path(ADAPTER_PATH)
args = TrainingArguments(
    output_dir=str(output_dir),
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACC,
    learning_rate=LR,
    warmup_steps=5,
    logging_steps=1,
    save_strategy="no",
    fp16=False, bf16=False,
    report_to="none",
    dataloader_num_workers=0,
    remove_unused_columns=False,
    optim="adamw_torch",
)
trainer = Trainer(model=model, args=args, train_dataset=dataset, data_collator=DefaultDataCollator())

print("\nTraining for 3 more epochs...")
trainer.train()

# Save updated adapter
trainer.save_model(str(output_dir))
tokenizer.save_pretrained(str(output_dir))
print(f"\nUpdated adapter saved to {output_dir}")
