"""
Phase 1: Data Collection
=======================
Scrapes structured package data from PyPI JSON API and builds
version compatibility matrices for ML libraries.

Output:
  data/pypi_versions.json     - All versions + deps for each package
  data/compatibility_matrix.json - CUDA/Python version mappings
  data/doc_examples.json      - Extracted code examples from docs
"""

import json
import os
import sys
import time
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import HTTPError, URLError

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Core packages to track — these cover 95% of ML workflows
CORE_PACKAGES = {
    "torch": {"category": "framework", "alias": "PyTorch"},
    "tensorflow": {"category": "framework", "alias": "TensorFlow"},
    "transformers": {"category": "ml", "alias": "HuggingFace Transformers"},
    "accelerate": {"category": "ml", "alias": "HuggingFace Accelerate"},
    "peft": {"category": "ml", "alias": "HuggingFace PEFT"},
    "trl": {"category": "ml", "alias": "HuggingFace TRL"},
    "bitsandbytes": {"category": "quant", "alias": "bitsandbytes"},
    "datasets": {"category": "data", "alias": "HuggingFace Datasets"},
    "tokenizers": {"category": "data", "alias": "HuggingFace Tokenizers"},
    "deepspeed": {"category": "distributed", "alias": "DeepSpeed"},
    "xformers": {"category": "optim", "alias": "xFormers"},
    "flash-attn": {"category": "optim", "alias": "Flash Attention"},
    "sentencepiece": {"category": "tokenizer", "alias": "SentencePiece"},
    "einops": {"category": "utility", "alias": "Einops"},
    "wandb": {"category": "logging", "alias": "Weights & Biases"},
    "tensorboard": {"category": "logging", "alias": "TensorBoard"},
    "onnx": {"category": "export", "alias": "ONNX"},
    "onnxruntime": {"category": "export", "alias": "ONNX Runtime"},
    "optimum": {"category": "optim", "alias": "HuggingFace Optimum"},
    "safetensors": {"category": "serialization", "alias": "SafeTensors"},
}

# Known CUDA compatibility matrix: CUDA version → torch versions that support it
# Source: pytorch.org/get-started/previous-versions
TORCH_CUDA_MATRIX = {
    "12.4": ["2.4.0", "2.5.0", "2.5.1", "2.6.0"],
    "12.1": ["2.1.0", "2.1.1", "2.1.2", "2.2.0", "2.2.1", "2.2.2", "2.3.0", "2.3.1", "2.4.0", "2.5.0", "2.5.1", "2.6.0"],
    "11.8": ["2.0.0", "2.0.1", "2.1.0", "2.1.1", "2.1.2", "2.2.0", "2.2.1", "2.2.2", "2.3.0", "2.3.1", "2.4.0", "2.5.0", "2.5.1", "2.6.0"],
    "11.7": ["1.13.0", "1.13.1", "2.0.0", "2.0.1"],
    "11.6": ["1.12.0", "1.12.1", "1.13.0", "1.13.1"],
    "11.3": ["1.10.0", "1.10.1", "1.10.2", "1.11.0", "1.12.0", "1.12.1"],
    "11.1": ["1.8.0", "1.8.1", "1.9.0", "1.9.1", "1.10.0", "1.10.1", "1.10.2"],
    "10.2": ["1.5.0", "1.5.1", "1.6.0", "1.7.0", "1.7.1", "1.8.0", "1.8.1"],
}

# Known TensorFlow CUDA compatibility matrix
TF_CUDA_MATRIX = {
    "2.16.0": {"cuda": "12.3", "cudnn": "8.9"},
    "2.15.0": {"cuda": "12.2", "cudnn": "8.9"},
    "2.14.0": {"cuda": "11.8", "cudnn": "8.7"},
    "2.13.0": {"cuda": "11.8", "cudnn": "8.6"},
    "2.12.0": {"cuda": "11.8", "cudnn": "8.6"},
    "2.11.0": {"cuda": "11.2", "cudnn": "8.2"},
    "2.10.0": {"cuda": "11.2", "cudnn": "8.2"},
    "2.9.0": {"cuda": "11.2", "cudnn": "8.1"},
    "2.8.0": {"cuda": "11.2", "cudnn": "8.1"},
    "2.7.0": {"cuda": "11.2", "cudnn": "8.1"},
    "2.6.0": {"cuda": "10.1", "cudnn": "7.6"},
}

# Python version support ranges per major package version
PYTHON_SUPPORT = {
    "torch": {
        "2.0.0": "3.8-3.11", "2.1.0": "3.8-3.11", "2.2.0": "3.8-3.12",
        "2.3.0": "3.8-3.12", "2.4.0": "3.8-3.12", "2.5.0": "3.9-3.12",
        "2.6.0": "3.9-3.13",
    },
    "tensorflow": {
        "2.16.0": "3.9-3.12", "2.15.0": "3.9-3.12", "2.14.0": "3.9-3.11",
        "2.13.0": "3.8-3.11", "2.12.0": "3.8-3.11", "2.11.0": "3.7-3.10",
    },
    "transformers": {
        "4.44.0": "3.8-3.12", "4.45.0": "3.8-3.12", "4.46.0": "3.8-3.12",
        "4.47.0": "3.9-3.12", "4.48.0": "3.9-3.12", "4.49.0": "3.9-3.13",
    }
}


def fetch_json(url, retries=3):
    """Fetch JSON from a URL with retry logic."""
    headers = {"User-Agent": "proj-llm-fine/1.0 (data collector)"}
    for attempt in range(retries):
        try:
            req = Request(url, headers=headers)
            with urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (HTTPError, URLError, OSError) as e:
            if attempt < retries - 1:
                wait = (attempt + 1) * 2
                print(f"  Retry {attempt + 1}/{retries} for {url} after {wait}s: {e}")
                time.sleep(wait)
            else:
                print(f"  Failed to fetch {url}: {e}")
                return None


def fetch_pypi_package(package_name):
    """Fetch full metadata for a package from PyPI JSON API."""
    url = f"https://pypi.org/pypi/{package_name}/json"
    print(f"Fetching {package_name}...")
    data = fetch_json(url)
    if data is None:
        return None

    info = data.get("info", {})
    releases = data.get("releases", {})

    # Extract structured info per version
    versions = {}
    for ver, files in releases.items():
        if not files:
            continue
        # Get requires_dist from the info (same for all releases of a version)
        # We need to look at specific uploads for per-version requires_dist
        requires_dist = info.get("requires_dist", [])
        upload_time = None
        python_requires = None
        for f in files:
            if f.get("packagetype") == "bdist_wheel":
                upload_time = f.get("upload_time_iso_8601", upload_time)
                py_req = f.get("requires_python")
                if py_req:
                    python_requires = py_req
                break

        # For per-version requires_dist, look at the upload metadata
        # Actually PyPI API gives requires_dist at info level, not per-version
        # We'll use the info-level field

        versions[ver] = {
            "requires_dist": requires_dist,
            "python_requires": python_requires,
            "upload_time": upload_time,
        }

    return {
        "name": package_name,
        "summary": info.get("summary", ""),
        "home_page": info.get("home_page", ""),
        "project_urls": info.get("project_urls", {}),
        "license": info.get("license", ""),
        "versions": versions,
    }


def build_compatibility_matrix():
    """Build the full compatibility matrix from known data."""
    matrix = {
        "torch_cuda": TORCH_CUDA_MATRIX,
        "tensorflow_cuda": {ver: req["cuda"] for ver, req in TF_CUDA_MATRIX.items()},
        "tensorflow_cudnn": {ver: req["cudnn"] for ver, req in TF_CUDA_MATRIX.items()},
        "python_support": PYTHON_SUPPORT,
    }
    return matrix


def extract_doc_examples():
    """Extract known code examples for common ML tasks.
    
    These are curated from official documentation and common patterns.
    Will be expanded in Phase 2 with synthetic generation.
    """
    examples = {
        "basic_torch_training": {
            "task": "Basic PyTorch training loop",
            "code": """
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

class MyDataset(Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

class MyModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)

model = MyModel(input_dim=784, hidden_dim=256, num_classes=10)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
dataloader = DataLoader(MyDataset(torch.randn(1000, 784), torch.randint(0, 10, (1000,))), batch_size=32)

for epoch in range(10):
    for inputs, labels in dataloader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch} done")
""",
            "dependencies": ["torch>=2.0.0"],
        },
        "huggingface_trainer": {
            "task": "Train with HuggingFace Trainer",
            "code": """
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    Dataset,
)
import numpy as np

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)

train_texts = ["I loved this movie", "This was terrible"]
train_labels = [1, 0]
encodings = tokenizer(train_texts, truncation=True, padding=True, return_tensors="pt")
dataset = Dataset.from_dict({"input_ids": encodings["input_ids"], "attention_mask": encodings["attention_mask"], "labels": torch.tensor(train_labels)})

args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    save_strategy="epoch",
    logging_dir="./logs",
)
trainer = Trainer(model=model, args=args, train_dataset=dataset)
trainer.train()
""",
            "dependencies": ["torch>=2.0.0", "transformers>=4.30.0", "datasets>=2.14.0"],
        },
        "qlora_finetune": {
            "task": "QLoRA fine-tuning of a language model",
            "code": """
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(
    "microsoft/phi-2",
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)
tokenizer = AutoTokenizer.from_pretrained("microsoft/phi-2")
tokenizer.pad_token = tokenizer.eos_token

model = prepare_model_for_kbit_training(model)
lora_config = LoraConfig(
    r=16, lora_alpha=32,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)

texts = ["Write a poem about AI", "Explain quantum computing"]
dataset = Dataset.from_dict({"text": texts})

def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, padding=True, max_length=512)

dataset = dataset.map(tokenize, batched=True)
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

args = TrainingArguments(
    output_dir="./qlora-out",
    num_train_epochs=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    warmup_steps=10,
    logging_steps=10,
    save_strategy="epoch",
    fp16=True,
)
trainer = Trainer(model=model, args=args, train_dataset=dataset, data_collator=data_collator)
trainer.train()
model.save_pretrained("./qlora-out/adapter")
""",
            "dependencies": ["torch>=2.1.0", "transformers>=4.36.0", "accelerate>=0.25.0", "peft>=0.7.0", "bitsandbytes>=0.41.0", "datasets>=2.16.0"],
        },
    }
    return examples


def main():
    print("=" * 60)
    print("Phase 1: Data Collection")
    print("=" * 60)

    # 1. Fetch PyPI data for all core packages
    pypi_data = {}
    for pkg_name in CORE_PACKAGES:
        data = fetch_pypi_package(pkg_name)
        if data:
            pypi_data[pkg_name] = data
        time.sleep(0.5)  # Rate limiting

    # Save PyPI data
    pypi_path = DATA_DIR / "pypi_versions.json"
    with open(pypi_path, "w", encoding="utf-8") as f:
        json.dump(pypi_data, f, indent=2, ensure_ascii=False)
    print(f"\nSaved PyPI data to {pypi_path}")

    # 2. Build compatibility matrix
    matrix = build_compatibility_matrix()
    matrix_path = DATA_DIR / "compatibility_matrix.json"
    with open(matrix_path, "w", encoding="utf-8") as f:
        json.dump(matrix, f, indent=2, ensure_ascii=False)
    print(f"Saved compatibility matrix to {matrix_path}")

    # 3. Extract doc examples
    examples = extract_doc_examples()
    examples_path = DATA_DIR / "doc_examples.json"
    with open(examples_path, "w", encoding="utf-8") as f:
        json.dump(examples, f, indent=2, ensure_ascii=False)
    print(f"Saved doc examples to {examples_path}")

    # Summary
    total_versions = sum(len(pkg.get("versions", {})) for pkg in pypi_data.values())
    print(f"\n{'=' * 60}")
    print(f"Collected data for {len(pypi_data)} packages")
    print(f"Total package versions tracked: {total_versions}")
    print(f"Compatibility matrix entries: {sum(len(v) for v in TORCH_CUDA_MATRIX.values())} torch-CUDA + {len(TF_CUDA_MATRIX)} TF-CUDA")
    print(f"Doc examples: {len(examples)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
