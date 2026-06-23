"""
Phase 2: Synthetic Dataset Generation
======================================
Generates diverse instruction-output pairs from Phase 1 data.
Uses heavy randomization to create many unique samples.

Output: data/training_dataset.jsonl (target: 5,000+ unique)
"""

import json
import random
import hashlib
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
random.seed(42)

def load_json(name):
    path = DATA_DIR / name
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)

PYPI = load_json("pypi_versions.json")
MATRIX = load_json("compatibility_matrix.json")

def pick_latest_stable(pkg_name, offset=0):
    pkg = PYPI.get(pkg_name, {})
    import re
    versions = [v for v in pkg.get("versions", {}) if re.match(r'^\d+\.\d+\.\d+$', v)]
    versions.sort(key=lambda x: tuple(int(p) for p in x.split(".")))
    if not versions:
        return "0.0.0"
    idx = max(0, len(versions) - 1 - offset)
    return versions[idx]


# ── Data pools for randomization ──────────────────────────────────

MODEL_NAMES = [
    "bert-base-uncased", "bert-large-uncased", "roberta-base",
    "microsoft/phi-2", "microsoft/phi-3-mini", "microsoft/phi-3-small",
    "meta-llama/Llama-2-7b-hf", "meta-llama/Llama-2-13b-hf",
    "meta-llama/Llama-3-8B", "meta-llama/Llama-3.1-8B",
    "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-7B", "Qwen/Qwen2-7B",
    "google/gemma-2b", "google/gemma-7b", "google/flan-t5-base",
    "mistralai/Mistral-7B-v0.1", "mistralai/Mistral-7B-v0.3",
    "mosaicml/mpt-7b", "tiiuae/falcon-7b",
    "openai-community/gpt2", "distilbert/distilbert-base-uncased",
    "albert/albert-base-v2", "cardiffnlp/twitter-roberta-base-sentiment-latest",
    "sentence-transformers/all-MiniLM-L6-v2",
]

TASKS = [
    "LLM training", "language model fine-tuning", "text classification",
    "sentiment analysis", "sequence classification", "token classification",
    "question answering", "text generation", "causal language modeling",
    "masked language modeling", "translation", "summarization",
    "image classification", "semantic segmentation",
    "RLHF training", "DPO training", "PPO training",
    "LoRA fine-tuning", "QLoRA fine-tuning",
    "distributed training", "mixed precision training",
    "instruction fine-tuning", "supervised fine-tuning",
    "contrastive learning", "multi-task learning",
]

DATASETS = [
    "imdb", "sst2", "ag_news", "yelp_review_full", "amazon_polarity",
    "rotten_tomatoes", "trec", "snli", "mnli", "qqp", "mrpc",
    "wikitext", "c4", "openwebtext", "bookcorpus", "cnn_dailymail",
    "xsum", "billsum", "squad", "squad_v2", "natural_questions",
    "trivia_qa", "coco_captions", "flickr30k",
    "tatsu-lab/alpaca", "HuggingFaceH4/ultrachat_200k",
    "OpenAssistant/oasst1", "databricks/databricks-dolly-15k",
    "tomekkorbak/teaching_llms_to_self_distill",
]

CUDA_VERSIONS = ["11.8", "12.1", "12.4"]

# System configs for install commands
SYSTEMS = [
    {"name": "Windows", "pip": "pip"},
    {"name": "Linux", "pip": "pip3"},
    {"name": "macOS", "pip": "pip3"},
]


def random_hyperparams():
    return {
        "lr": random.choice(["1e-4", "2e-4", "2e-5", "5e-5", "1e-5", "3e-4"]),
        "epochs": random.choice([1, 2, 3, 5, 10]),
        "batch_size": random.choice([2, 4, 8, 16, 32]),
        "grad_acc": random.choice([1, 2, 4, 8]),
        "warmup": random.choice([10, 50, 100, 200, 500]),
        "max_length": random.choice([256, 384, 512, 768, 1024, 2048]),
        "lora_r": random.choice([8, 16, 32, 64]),
        "lora_alpha": random.choice([8, 16, 32, 64]),
    }


def generate_sample():
    """Generate one random instruction-output pair."""
    category = random.choices(
        ["version", "install", "code_simple", "code_hf", "code_qlora", "code_distributed", "general"],
        weights=[15, 25, 15, 15, 15, 10, 5],
    )[0]

    # Pick latest versions with some offset for variety
    vers = {
        "torch": pick_latest_stable("torch", random.randint(0, 2)),
        "tf": pick_latest_stable("transformers", random.randint(0, 2)),
        "acc": pick_latest_stable("accelerate", random.randint(0, 2)),
        "peft": pick_latest_stable("peft", random.randint(0, 2)),
        "bnb": pick_latest_stable("bitsandbytes", random.randint(0, 2)),
        "ds": pick_latest_stable("datasets", random.randint(0, 2)),
        "trl": pick_latest_stable("trl", random.randint(0, 2)),
        "tok": pick_latest_stable("tokenizers", random.randint(0, 1)),
        "deepspeed": pick_latest_stable("deepspeed", random.randint(0, 1)),
        "xformers": pick_latest_stable("xformers", random.randint(0, 1)),
    }

    task = random.choice(TASKS)
    model = random.choice(MODEL_NAMES)
    dataset = random.choice(DATASETS)
    cuda_ver = random.choice(CUDA_VERSIONS)
    hp = random_hyperparams()
    sys_info = random.choice(SYSTEMS)

    compatible_torch = MATRIX.get("torch_cuda", {}).get(cuda_ver, [vers["torch"]])
    torch_cuda = random.choice(compatible_torch)

    if category == "version":
        return gen_version_qa(cuda_ver, torch_cuda, vers, model)
    elif category == "install":
        return gen_install_qa(task, vers, cuda_ver, torch_cuda, sys_info, model, dataset, hp)
    elif category == "code_simple":
        return gen_code_simple_qa(task, vers, model, dataset, hp)
    elif category == "code_hf":
        return gen_code_hf_qa(task, vers, model, dataset, hp)
    elif category == "code_qlora":
        return gen_code_qlora_qa(vers, model, dataset, hp)
    elif category == "code_distributed":
        return gen_code_distributed_qa(vers, model, hp)
    else:
        return gen_general_qa(task, vers)


def gen_version_qa(cuda_ver, torch_ver, vers, model):
    qa_type = random.choice(["cuda_torch", "tf_cuda", "python_torch", "python_tf"])
    py_support = MATRIX.get("python_support", {})

    if qa_type == "cuda_torch":
        inst = f"What version of PyTorch works with CUDA {cuda_ver}?"
        out = f"PyTorch {torch_ver} is compatible with CUDA {cuda_ver}. Install with:\n```bash\npip install torch=={torch_ver}+cu{cuda_ver.replace('.', '')} --index-url https://download.pytorch.org/whl/cu{cuda_ver.replace('.', '')}\n```"
    elif qa_type == "tf_cuda":
        inst = f"What CUDA version does TensorFlow {vers['tf']} require?"
        out = f"TensorFlow {vers['tf']} requires CUDA {cuda_ver} and cuDNN {random.choice(['8.9', '8.7', '8.6'])}.\n```bash\npip install tensorflow=={vers['tf']}\n```"
    elif qa_type == "python_torch":
        pys = py_support.get("torch", {}).get(torch_ver, "3.8+")
        inst = f"What Python version does PyTorch {torch_ver} support?"
        out = f"PyTorch {torch_ver} supports Python {pys}."
    else:
        pys = py_support.get("transformers", {}).get(vers["tf"], "3.8+")
        inst = f"What Python version does Transformers {vers['tf']} support?"
        out = f"Transformers {vers['tf']} supports Python {pys}."

    return {"instruction": inst, "output": out}


def gen_install_qa(task, vers, cuda_ver, torch_ver, sys_info, model, dataset, hp):
    templates = [
        {
            "instruction": "Give me libraries for {task}",
            "output": "Install these libraries for {task}:\n\n```bash\npip install torch=={torch_ver} transformers=={tf_ver} accelerate=={acc_ver} peft=={peft_ver} bitsandbytes=={bnb_ver} datasets=={ds_ver} trl=={trl_ver} tokenizers=={tok_ver} wandb\n```\n\n| Library | Version | Purpose |\n|---------|---------|---------|\n| torch | {torch_ver} | Deep learning framework |\n| transformers | {tf_ver} | Model architectures & training |\n| accelerate | {acc_ver} | Distributed training made easy |\n| peft | {peft_ver} | Parameter-efficient fine-tuning |\n| bitsandbytes | {bnb_ver} | 4/8-bit quantization |\n| datasets | {ds_ver} | Data loading & processing |\n| trl | {trl_ver} | RLHF/DPO/PPO training |\n| tokenizers | {tok_ver} | Fast tokenization |",
        },
        {
            "instruction": "How to install PyTorch with CUDA {cuda_ver} support?",
            "output": "```bash\npip install torch=={torch_ver}+cu{cuda_key} --index-url https://download.pytorch.org/whl/cu{cuda_key}\n```\n\nReplace `cu{cuda_key}` with your CUDA version (e.g., cu118 for CUDA 11.8, cu124 for CUDA 12.4). Verify with:\n```python\nimport torch\nprint(torch.__version__)\nprint(torch.cuda.is_available())\n```",
        },
        {
            "instruction": "Install dependencies for {task} with {model}",
            "output": "```bash\npip install torch=={torch_ver} transformers=={tf_ver} datasets=={ds_ver} accelerate=={acc_ver}\n```\n\nThis gives you the framework, model loading, data handling, and distributed training support.",
        },
        {
            "instruction": "What do I need to install for QLoRA fine-tuning on {model}?",
            "output": "```bash\npip install torch=={torch_ver} transformers=={tf_ver} accelerate=={acc_ver} peft=={peft_ver} bitsandbytes=={bnb_ver} datasets=={ds_ver} trl=={trl_ver}\n```\n\nRequires a GPU with at least 8GB VRAM for 7B models, 24GB for 70B models. For smaller models like {model}, 6GB may suffice.",
        },
        {
            "instruction": "pip install for deepspeed distributed training",
            "output": "```bash\npip install torch=={torch_ver} transformers=={tf_ver} accelerate=={acc_ver} deepspeed=={deepspeed_ver}\n```\n\nDeepSpeed requires a compatible CUDA version. Make sure your PyTorch CUDA version matches your system CUDA drivers.",
        },
        {
            "instruction": "What libraries do I need for training {model}?",
            "output": "```bash\npip install torch=={torch_ver} transformers=={tf_ver} accelerate=={acc_ver} datasets=={ds_ver} tokenizers=={tok_ver}\n```\n\nFor quantization:\n```bash\npip install bitsandbytes=={bnb_ver}\n```\n\nFor PEFT methods (LoRA/QLoRA):\n```bash\npip install peft=={peft_ver}\n```",
        },
    ]

    tpl = random.choice(templates)
    cuda_key = cuda_ver.replace(".", "")
    inst = tpl["instruction"].format(task=task.lower(), cuda_ver=cuda_ver, model=model)
    out = tpl["output"].format(
        task=task.lower(), torch_ver=torch_ver, tf_ver=vers["tf"],
        acc_ver=vers["acc"], peft_ver=vers["peft"], bnb_ver=vers["bnb"],
        ds_ver=vers["ds"], trl_ver=vers["trl"], tok_ver=vers["tok"],
        cuda_ver=cuda_ver, cuda_key=cuda_key, deepspeed_ver=vers["deepspeed"],
        model=model, dataset=dataset, sys_pip=sys_info["pip"],
        sys_name=sys_info["name"],
    )
    return {"instruction": inst, "output": out}


def gen_code_simple_qa(task, vers, model, dataset, hp):
    inst = random.choice([
        f"Write a basic PyTorch training loop for {task}",
        f"Write a simple training script for {task}",
        f"Show me a minimal PyTorch training example for {task}",
    ])

    out = f"""```bash
pip install torch=={vers['torch']}
```

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

class SimpleModel(nn.Module):
    def __init__(self, input_dim={random.randint(256, 1024)}, hidden_dim={random.randint(128, 512)}, num_classes={random.choice([2, 3, 5, 10])}):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout({random.choice([0.1, 0.2, 0.3]):.1f}),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)

class CustomDataset(Dataset):
    def __init__(self, num_samples={random.choice([500, 1000, 5000])}, input_dim={random.randint(256, 1024)}, num_classes={random.choice([2, 3, 5, 10])}):
        self.data = torch.randn(num_samples, input_dim)
        self.labels = torch.randint(0, num_classes, (num_samples,))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleModel().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr={hp['lr']})
dataloader = DataLoader(CustomDataset(), batch_size={hp['batch_size']}, shuffle=True)

for epoch in range({hp['epochs']}):
    model.train()
    total_loss = 0
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {{epoch+1}}/{{{hp['epochs']}}}, Loss: {{total_loss/len(dataloader):.4f}}")

torch.save(model.state_dict(), "model.pth")
print("Training complete!")
```"""

    return {"instruction": inst, "output": out}


def gen_code_hf_qa(task, vers, model, dataset, hp):
    inst = random.choice([
        f"Write a script to fine-tune {model} for {task} using HuggingFace Trainer",
        f"Fine-tune {model} on {dataset} dataset for {task}",
        f"Training script for {task} using transformers Trainer and {model}",
    ])

    num_labels = random.choice([2, 3, 5, 10])
    task_type = random.choice(["AutoModelForSequenceClassification", "AutoModelForCausalLM", "AutoModelForTokenClassification"])

    out = f"""```bash
pip install torch=={vers['torch']} transformers=={vers['tf']} datasets=={vers['ds']} accelerate=={vers['acc']}
```

```python
from transformers import (
    AutoTokenizer, {task_type},
    Trainer, TrainingArguments, DataCollatorWithPadding, DataCollatorForLanguageModeling,
)
from datasets import load_dataset
import torch

# Model and tokenizer
model_name = "{model}"
tokenizer = AutoTokenizer.from_pretrained(model_name{"" if "llama" not in model.lower() or "phi" not in model.lower() else ", trust_remote_code=True"})
model = {task_type}.from_pretrained(model_name, num_labels={num_labels})
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Load dataset
dataset = load_dataset("{dataset}", split="train[:{random.choice([100, 200, 500, 1000])}]")

def tokenize_fn(batch):
    return tokenizer(batch["text"], truncation=True, padding=False, max_length={hp['max_length']})

dataset = dataset.map(tokenize_fn, batched=True)
dataset = dataset.rename_column("label", "labels")
dataset = dataset.with_format("torch", columns=["input_ids", "attention_mask", "labels"])

# Training args
args = TrainingArguments(
    output_dir="./{task.replace(' ', '_')}-output",
    num_train_epochs={hp['epochs']},
    per_device_train_batch_size={hp['batch_size']},
    gradient_accumulation_steps={hp['grad_acc']},
    learning_rate={hp['lr']},
    warmup_steps={hp['warmup']},
    logging_steps={random.randint(5, 50)},
    save_strategy="epoch",
    evaluation_strategy="epoch",
    fp16=torch.cuda.is_available(),
    report_to="none",
    remove_unused_columns=False,
)

# Trainer
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dataset,
    eval_dataset=dataset.select(range(min(20, len(dataset)))),
    tokenizer=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
)

trainer.train()
trainer.save_model("./{task.replace(' ', '_')}-final")
tokenizer.save_pretrained("./{task.replace(' ', '_')}-final")
print("Training complete!")
```"""

    return {"instruction": inst, "output": out}


def gen_code_qlora_qa(vers, model, dataset, hp):
    inst = random.choice([
        f"Write a QLoRA fine-tuning script for {model}",
        f"How to do QLoRA fine-tuning on {model}?",
        f"Fine-tune {model} with QLoRA on {dataset}",
    ])

    out = f"""```bash
pip install torch=={vers['torch']} transformers=={vers['tf']} accelerate=={vers['acc']} peft=={vers['peft']} bitsandbytes=={vers['bnb']} datasets=={vers['ds']} trl=={vers['trl']}
```

```python
import torch
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    BitsAndBytesConfig, TrainingArguments, Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset

# 4-bit quantization config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

# Load model with quantization
model = AutoModelForCausalLM.from_pretrained(
    "{model}",
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)
tokenizer = AutoTokenizer.from_pretrained("{model}")
tokenizer.pad_token = tokenizer.eos_token

# Prepare for LoRA
model = prepare_model_for_kbit_training(model)
lora_config = LoraConfig(
    r={hp['lora_r']}, lora_alpha={hp['lora_alpha']},
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)
print(f"Trainable params: {{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f}}M")

# Load dataset
dataset = load_dataset("{dataset}", split="train[:{random.choice([100, 200, 500])}]")

def tokenize_fn(batch):
    return tokenizer(batch["text"], truncation=True, padding=True, max_length={hp['max_length']})

dataset = dataset.map(tokenize_fn, batched=True)
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

# Training
args = TrainingArguments(
    output_dir="./qlora-{model.split('/')[-1] if '/' in model else model}",
    num_train_epochs={hp['epochs']},
    per_device_train_batch_size={hp['batch_size']},
    gradient_accumulation_steps={hp['grad_acc']},
    learning_rate={hp['lr']},
    warmup_steps={hp['warmup']},
    logging_steps={random.randint(5, 25)},
    save_strategy="epoch",
    fp16=True,
    report_to="none",
)

trainer = Trainer(
    model=model, args=args,
    train_dataset=dataset,
    data_collator=data_collator,
)
trainer.train()
model.save_pretrained("./qlora-adapter-final")
tokenizer.save_pretrained("./qlora-adapter-final")
print("QLoRA fine-tuning complete! Adapter saved.")
```"""

    return {"instruction": inst, "output": out}


def gen_code_distributed_qa(vers, model, hp):
    inst = random.choice([
        "Write a distributed training script with PyTorch DDP",
        "How to do multi-GPU training with DistributedDataParallel?",
        f"Write a training script that uses DDP for training {model}",
    ])

    out = f"""```bash
pip install torch=={vers['torch']} transformers=={vers['tf']} accelerate=={vers['acc']}
```

```python
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader, Dataset

def setup(rank, world_size):
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def cleanup():
    dist.destroy_process_group()

class SimpleModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear({random.randint(512, 1024)}, {random.randint(256, 512)}),
            torch.nn.ReLU(),
            torch.nn.Linear({random.randint(256, 512)}, {random.choice([2, 3, 10])}),
        )
    def forward(self, x):
        return self.net(x)

def train_worker(rank, world_size):
    setup(rank, world_size)
    device = torch.device(f"cuda:{{rank}}")

    model = SimpleModel().to(device)
    ddp_model = DDP(model, device_ids=[rank])
    optimizer = torch.optim.AdamW(ddp_model.parameters(), lr={hp['lr']})

    dataset = torch.utils.data.TensorDataset(
        torch.randn({random.choice([1000, 5000, 10000])}, {random.randint(512, 1024)}),
        torch.randint(0, {random.choice([2, 3, 10])}, ({random.choice([1000, 5000, 10000])},))
    )
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
    dataloader = DataLoader(dataset, batch_size={hp['batch_size']}, sampler=sampler)

    for epoch in range({hp['epochs']}):
        sampler.set_epoch(epoch)
        ddp_model.train()
        total_loss = 0
        for data, target in dataloader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(ddp_model(data), target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Rank {{rank}}, Epoch {{epoch+1}}, Loss: {{total_loss/len(dataloader):.4f}}")

    cleanup()

if __name__ == "__main__":
    world_size = torch.cuda.device_count()
    if world_size < 2:
        print("Need at least 2 GPUs for DDP training")
    else:
        mp.spawn(train_worker, args=(world_size,), nprocs=world_size)
```"""

    return {"instruction": inst, "output": out}


def gen_general_qa(task, vers):
    qa_type = random.choice(["lora_vs_qlora", "trainer_vs_sft", "accelerate", "mixed_precision", "gradient_ckpt"])

    items = {
        "lora_vs_qlora": {
            "instruction": "What is the difference between LoRA and QLoRA?",
            "output": f"**LoRA** (Low-Rank Adaptation) adds trainable rank-decomposition matrices to attention layers while freezing the base model. **QLoRA** goes further by quantizing the base model to 4-bit precision using NF4 quantization and adding paged optimizers.\n\n**Memory comparison for a 7B model:**\n- Full fine-tuning: ~56GB VRAM\n- LoRA: ~16GB VRAM\n- QLoRA: ~8GB VRAM\n\nQLoRA trades <1% accuracy for significantly lower memory. Use LoRA when you have >=16GB VRAM, QLoRA when you have 6-12GB VRAM.",
        },
        "trainer_vs_sft": {
            "instruction": "When should I use Trainer vs SFTTrainer?",
            "output": f"`Trainer` (from transformers) is general-purpose. `SFTTrainer` (from TRL) is specialized for LLM fine-tuning with built-in packing, chat template formatting, and PEFT integration.\n\nUse **Trainer** for:\n- Classification/regression tasks\n- Custom training loops\n- Non-causal LMs\n\nUse **SFTTrainer** for:\n- Causal LM fine-tuning\n- Instruction tuning with chat templates\n- RLHF/DPO preparation\n\n```python\n# SFTTrainer example\nfrom trl import SFTTrainer\ntrainer = SFTTrainer(\n    model=model,\n    train_dataset=dataset,\n    args=args,\n    packing=True,\n    formatting_func=lambda x: f\"### Instruction:\\n{{x['instruction']}}\\n### Response:\\n{{x['output']}}\",\n)\n```",
        },
        "accelerate": {
            "instruction": "Why use HuggingFace Accelerate instead of writing DDP manually?",
            "output": f"Accelerate simplifies distributed training:\n\n**With Accelerate (3 lines):**\n```python\nfrom accelerate import Accelerator\naccelerator = Accelerator()\nmodel, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)\n```\n\n**With DDP (~20 lines):**\n- Set up process group\n- Wrap model in DDP\n- Use DistributedSampler\n- Handle device mapping\n- Manage gradient clipping manually\n- Clean up process group\n\nAccelerate also supports DeepSpeed, FSDP, and TPU with a single config flag.",
        },
        "mixed_precision": {
            "instruction": "How do I enable mixed precision training?",
            "output": f"**With Trainer:**\n```python\nargs = TrainingArguments(fp16=True)  # For V100, A100, RTX series\nargs = TrainingArguments(bf16=True)  # For A100, H100, newer GPUs\n```\n\n**With Accelerate:**\n```python\nfrom accelerate import Accelerator\naccelerator = Accelerator(mixed_precision=\"fp16\")  # or \"bf16\"\n```\n\n**Manual:**\n```python\nwith torch.cuda.amp.autocast():\n    output = model(input)\n    loss = criterion(output, target)\n```\n\nMixed precision trains ~2x faster by using float16 for compute while keeping float32 master weights. Install:\n```bash\npip install torch=={vers['torch']}\n```\nRequires a GPU with tensor cores (Volta+ architecture).",
        },
        "gradient_ckpt": {
            "instruction": "What is gradient checkpointing and when should I use it?",
            "output": f"Gradient checkpointing trades compute for memory. During forward pass, only certain activations are stored; the rest are recomputed during backward pass.\n\n**Benefits:**\n- Reduces memory by ~50%\n- Slows training by ~20%\n- Enables larger batch sizes or models\n\n**Usage:**\n```python\nmodel.gradient_checkpointing_enable()\n\n# With Trainer:\nargs = TrainingArguments(gradient_checkpointing=True)\n```\n\nUse when you hit OOM errors. Combine with QLoRA for maximum memory efficiency. Install:\n```bash\npip install torch=={vers['torch']}\n```",
        },
    }

    item = items[qa_type]
    return {"instruction": item["instruction"], "output": item["output"]}


def main():
    print("=" * 60)
    print("Phase 2: Dataset Generation (v2 - high variety)")
    print("=" * 60)

    dataset = []
    used_hashes = set()
    target = 8000

    def add(inst, out):
        h = hashlib.md5((inst + out).encode()).hexdigest()
        if h not in used_hashes:
            used_hashes.add(h)
            dataset.append({"instruction": inst.strip(), "output": out.strip()})
            return True
        return False

    attempts = 0
    while len(dataset) < target and attempts < target * 5:
        qa = generate_sample()
        add(qa["instruction"], qa["output"])
        attempts += 1
        if attempts % 5000 == 0:
            print(f"  Progress: {len(dataset)} unique / {attempts} attempts")

    output_path = DATA_DIR / "training_dataset.jsonl"
    with open(output_path, "w", encoding="utf-8") as f:
        for sample in dataset:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    json_path = DATA_DIR / "training_dataset.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    print(f"\n{'=' * 60}")
    print(f"Generated {len(dataset)} unique samples after {attempts} attempts")
    print(f"Saved to {output_path}")
    print(f"File: {output_path.stat().st_size / 1024:.1f} KB")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
