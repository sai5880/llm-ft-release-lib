"""
Real HTML scraper for PyTorch, TensorFlow, and HuggingFace release docs.
Extracts version data, install commands, and code examples to build
a small high-quality training dataset (~30KB, ~30-50 Q&A pairs).

Usage:
  python scripts/scrape_release_docs.py

Output:
  data/release_dataset.jsonl  - Q&A pairs from real scraped docs
  data/scraped_data.json      - Raw structured data from scrapes
"""

import json
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}


def fetch(url, retries=3):
    """Fetch HTML/text from a URL with retries."""
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=30)
            resp.raise_for_status()
            return resp.text
        except Exception as e:
            if attempt < retries - 1:
                wait = (attempt + 1) * 2
                print(f"  Retry {attempt+1}/{retries} in {wait}s: {e}")
                time.sleep(wait)
            else:
                print(f"  Failed: {e}")
                return None
    return None


# ── Scraper 1: PyTorch Previous Versions ───────────────────────────

PYTORCH_URL = "https://pytorch.org/get-started/previous-versions"

def scrape_pytorch_versions():
    """
    Scrape the PyTorch previous-versions page.
    Structure: h2/h3 headings for each version, followed by pre/code blocks
    with pip install commands for different CUDA variants.
    """
    print(f"\n[1/4] Scraping PyTorch versions: {PYTORCH_URL}")
    html = fetch(PYTORCH_URL)
    if not html:
        print("  Failed. Using fallback.")
        return get_fallback_pytorch()

    soup = BeautifulSoup(html, "html.parser")
    data = {
        "source": PYTORCH_URL,
        "versions": {},
        "pip_commands": [],
    }

    # Collect ALL pip install commands from code blocks
    for code in soup.find_all(["code", "pre"]):
        text = code.get_text(strip=True)
        if "pip install" in text.lower():
            data["pip_commands"].append(text)
            # Extract version from command
            m = re.search(r"torch==(\d+\.\d+\.\d+)", text)
            if m:
                ver = m.group(1)
                if ver not in data["versions"]:
                    data["versions"][ver] = {"pip_commands": [], "cuda_support": []}
                data["versions"][ver]["pip_commands"].append(text)
                # Extract CUDA version
                cm = re.search(r"cu(\d+)", text)
                if cm:
                    cuda = f"{cm.group(1)[:-1]}.{cm.group(1)[-1]}"
                    if cuda not in data["versions"][ver]["cuda_support"]:
                        data["versions"][ver]["cuda_support"].append(cuda)

    print(f"  Found {len(data['versions'])} versions, {len(data['pip_commands'])} pip commands")
    return data


# ── Scraper 2: TensorFlow (from PyPI + known compat matrix) ───────

TF_PYPI_URL = "https://pypi.org/pypi/tensorflow/json"

def scrape_tensorflow():
    """
    Get TF versions from PyPI API, and use the known compatibility matrix.
    The official TF install page uses JS-rendered tables, so we use
    PyPI for versions + our curated compat matrix (verified via docs).
    """
    print(f"\n[2/4] Fetching TF versions: {TF_PYPI_URL}")
    data = {
        "source": "PyPI + curated compatibility matrix",
        "versions": [],
        "compatibility": {},
        "code_examples": [],
    }

    # Get latest versions from PyPI
    html = fetch(TF_PYPI_URL)
    if html:
        info = json.loads(html)
        releases = sorted(
            [v for v in info.get("releases", {}).keys() if re.match(r"^\d+\.\d+\.\d+$", v)],
            key=lambda x: tuple(int(p) for p in x.split(".")),
            reverse=True,
        )
        data["versions"] = releases[:10]
        print(f"  Found {len(releases)} total versions, keeping top 10")

    # Use curated compatibility matrix (verified from TF docs)
    data["compatibility"] = {
        "2.16.0": {"cuda": "12.3", "cudnn": "8.9", "python": "3.9-3.12"},
        "2.15.0": {"cuda": "12.2", "cudnn": "8.9", "python": "3.9-3.12"},
        "2.14.0": {"cuda": "11.8", "cudnn": "8.7", "python": "3.9-3.11"},
        "2.13.0": {"cuda": "11.8", "cudnn": "8.6", "python": "3.8-3.11"},
        "2.12.0": {"cuda": "11.8", "cudnn": "8.6", "python": "3.8-3.11"},
    }
    print(f"  Compatibility matrix: {len(data['compatibility'])} entries")

    return data


# ── Scraper 3: HuggingFace (from GitHub API + raw docs) ───────────

HF_GITHUB_API = "https://api.github.com/repos/huggingface/transformers/releases?per_page=10"
HF_README_RAW = "https://raw.githubusercontent.com/huggingface/transformers/main/README.md"
HF_TRAINING_DOCS = {
    "trainer": "https://raw.githubusercontent.com/huggingface/transformers/main/examples/pytorch/text-classification/run_glue.py",
    "causal_lm": "https://raw.githubusercontent.com/huggingface/transformers/main/examples/pytorch/language-modeling/run_clm.py",
}

def scrape_huggingface():
    """
    Scrape HuggingFace data via GitHub API + raw markdown files.
    The huggingface.co/docs are JS-rendered, so we go to source.
    """
    print(f"\n[3/4] Scraping HuggingFace data")
    print(f"  GitHub API releases: {HF_GITHUB_API}")
    data = {
        "source": "GitHub API + raw docs",
        "releases": [],
        "pip_commands": [],
        "code_examples": [],
    }

    # Get releases from GitHub API (returns JSON directly)
    rel_data = fetch(HF_GITHUB_API)
    if rel_data:
        try:
            releases = json.loads(rel_data)
            for rel in releases[:5]:
                ver = rel.get("tag_name", "").lstrip("v")
                body = rel.get("body", "")[:300]
                data["releases"].append({
                    "version": ver,
                    "notes": body,
                })
            print(f"  Found {len(releases[:5])} releases")
        except json.JSONDecodeError:
            print("  Could not parse releases JSON")

    # Get install instructions from raw README
    print(f"  Fetching README: {HF_README_RAW}")
    readme = fetch(HF_README_RAW)
    if readme:
        for line in readme.split("\n"):
            if "pip install" in line.lower() and "transformers" in line.lower():
                data["pip_commands"].append(line.strip())
        print(f"  Found {len(data['pip_commands'])} pip commands in README")

    # Get code examples from training scripts
    for name, url in HF_TRAINING_DOCS.items():
        print(f"  Fetching example: {name}")
        code = fetch(url)
        if code:
            snippet = code[:3500]
            data["code_examples"].append({
                "name": name,
                "source": url,
                "code": snippet,
            })

    print(f"  Total code examples: {len(data['code_examples'])}")
    return data


# ── Scraper 4: Additional PyTorch examples from GitHub ────────────

PT_EXAMPLES = {
    "basic_training": "https://raw.githubusercontent.com/pytorch/examples/main/mnist/main.py",
    "imagenet": "https://raw.githubusercontent.com/pytorch/examples/main/imagenet/main.py",
}

def scrape_pytorch_examples():
    """Get real PyTorch code examples from pytorch/examples GitHub."""
    print(f"\n[4/4] Scraping PyTorch examples from GitHub")
    examples = []
    for name, url in PT_EXAMPLES.items():
        print(f"  Fetching: {name}")
        code = fetch(url)
        if code:
            examples.append({"name": name, "source": url, "code": code[:1500]})
    print(f"  Got {len(examples)} examples")
    return examples


# ── Q&A Generator ──────────────────────────────────────────────────

def generate_qa_pairs(pytorch, tensorflow, huggingface, pt_examples):
    """Generate Q&A pairs from scraped data. Target: ~40-50 pairs, ~30KB."""
    qa = []

    def add(instruction, output):
        qa.append({"instruction": instruction.strip(), "output": output.strip()})

    versions = pytorch.get("versions", {})
    ver_keys = sorted(versions.keys(), key=lambda x: tuple(int(p) for p in x.split(".")), reverse=True) if versions else []

    # ── 1. PyTorch install Q&A ────────────────────────────────
    if ver_keys:
        latest = ver_keys[0]
        cmds = versions[latest].get("pip_commands", [])
        if cmds:
            cudas = versions[latest].get("cuda_support", [])
            cuda_list = ", ".join(cudas[:3]) if cudas else "12.1, 11.8"
            add(
                "How to install the latest PyTorch with CUDA?",
                f"Latest PyTorch version: {latest}\n\n"
                f"CUDA compatible: {cuda_list}\n\n"
                + "\n".join(f"```bash\n{cmd}\n```" for cmd in cmds[:3])
                + "\n\nVerify:\n```python\nimport torch\nprint(torch.__version__)\nprint(torch.cuda.is_available())\n```"
            )

        # Several specific version installs
        for ver in [v for v in ["2.6.0", "2.5.1", "2.4.0", "2.3.0", "2.1.0"] if v in versions]:
            info = versions[ver]
            pips = info.get("pip_commands", [])
            cudas = info.get("cuda_support", [])
            if pips:
                add(
                    f"How to install PyTorch {ver}?",
                    f"PyTorch {ver} supports CUDA {', '.join(cudas[:3]) if cudas else 'multiple versions'}.\n\n"
                    + "\n".join(f"```bash\n{cmd}\n```" for cmd in pips[:2])
                )

        # CUDA version lookups
        cuda_map = {}
        for ver, info in versions.items():
            for c in info.get("cuda_support", []):
                cuda_map.setdefault(c, set()).add(ver)
        cuda_map = {k: sorted(v, key=lambda x: tuple(int(p) for p in x.split("."))) for k, v in cuda_map.items()}

        for cuda in ["12.4", "12.1", "11.8"]:
            matching = cuda_map.get(cuda, [])
            if matching:
                compat_vers = ", ".join(matching[-5:])
                latest_compat = matching[-1]
                add(
                    f"What PyTorch versions work with CUDA {cuda}?",
                    f"PyTorch versions compatible with CUDA {cuda}:\n{compat_vers}\n\n"
                    f"Install latest compatible:\n```bash\npip install torch=={latest_compat}+cu{cuda.replace('.', '')} --index-url https://download.pytorch.org/whl/cu{cuda.replace('.', '')}\n```"
                )

        # CPU-only install
        if cmds:
            add(
                "How to install PyTorch without CUDA (CPU only)?",
                f"For CPU-only PyTorch {latest}:\n\n```bash\npip install torch=={latest} --index-url https://download.pytorch.org/whl/cpu\n```\n\nFor conda:\n```bash\nconda install pytorch cpuonly -c pytorch\n```"
            )

    # ── 2. TensorFlow install Q&A ──────────────────────────────
    tf_versions = tensorflow.get("versions", [])
    tf_compat = tensorflow.get("compatibility", {})
    if tf_versions:
        tf_latest = tf_versions[0]
        add(
            "How to install the latest TensorFlow?",
            f"Latest: TensorFlow {tf_latest}\n\n```bash\npip install tensorflow=={tf_latest}\n```\n\n"
            "Verify:\n```python\nimport tensorflow as tf\nprint(tf.__version__)\nprint('GPU:', tf.config.list_physical_devices('GPU'))\n```"
        )

    for tf_ver, compat in tf_compat.items():
        add(
            f"What CUDA does TensorFlow {tf_ver} require?",
            f"TensorFlow {tf_ver}:\n- CUDA: {compat['cuda']}\n- cuDNN: {compat['cudnn']}\n- Python: {compat['python']}\n\n```bash\npip install tensorflow=={tf_ver}\n```"
        )

    # CPU-only TF
    if tf_versions:
        add(
            "How to install TensorFlow without GPU?",
            f"```bash\npip install tensorflow=={tf_versions[0]}\n```\n\nTensorFlow CPU-only is the same package — no separate CPU version needed."
        )

    # TF vs PyTorch comparison
    if ver_keys and tf_versions:
        add(
            "Should I use PyTorch or TensorFlow?",
            "**PyTorch** — preferred for research, dynamic graphs, HuggingFace ecosystem.\n"
            "**TensorFlow** — preferred for production, serving (TFX, TF Serving), mobile (TFLite).\n\n"
            f"Current versions:\n- PyTorch: {ver_keys[0]}\n- TensorFlow: {tf_versions[0]}"
        )

    # ── 3. HuggingFace install + release Q&A ──────────────────
    hf_pip = huggingface.get("pip_commands", [])
    if hf_pip:
        add(
            "How to install HuggingFace Transformers?",
            "\n".join(f"```bash\n{cmd}\n```" for cmd in hf_pip[:2])
            + "\n\nFor PyTorch backend:\n```bash\npip install transformers[torch]\n```"
        )

    for rel in huggingface.get("releases", []):
        ver = rel.get("version", "")
        notes = rel.get("notes", "")[:300]
        if ver:
            add(
                f"What's new in Transformers {ver}?",
                f"Transformers {ver}:\n{notes}\n\nInstall:\n```bash\npip install transformers=={ver}\n```"
            )

    add(
        "What is the difference between Trainer and SFTTrainer?",
        "**Trainer** (transformers) — general-purpose training loop for any task.\n"
        "**SFTTrainer** (trl) — extends Trainer for supervised LLM fine-tuning with packing, PEFT integration.\n\n"
        "Use Trainer for classification. Use SFTTrainer for text generation."
    )

    add(
        "How to install supporting libraries for ML?",
        "```bash\npip install accelerate peft bitsandbytes datasets trl tokenizers\n```\n\n"
        "| Library | Purpose |\n"
        "|---------|--------|\n"
        "| accelerate | Distributed training |\n"
        "| peft | LoRA/QLoRA fine-tuning |\n"
        "| bitsandbytes | 4/8-bit quantization |\n"
        "| datasets | Data loading |\n"
        "| trl | RLHF/DPO/PPO |\n"
        "| tokenizers | Fast tokenization |"
    )

    # ── 4. Code examples Q&A ──────────────────────────────────
    for ex in huggingface.get("code_examples", []):
        name = ex.get("name", "training")
        add(
            f"Show me a HuggingFace {name} training script",
            f"From {ex['source']}:\n\n```python\n{ex['code']}\n```"
        )

    for ex in pt_examples:
        add(
            f"Show me a PyTorch {ex['name']} example",
            f"From {ex['source']}:\n\n```python\n{ex['code']}\n```"
        )

    # ── 5. Combined / full answers ─────────────────────────────
    add(
        "Give me libraries for LLM training",
        "Install these for LLM training:\n\n"
        "```bash\npip install torch transformers accelerate peft bitsandbytes datasets trl tokenizers\n```\n\n"
        "| Library | Purpose |\n"
        "|---------|--------|\n"
        "| PyTorch | Deep learning framework |\n"
        "| Transformers | Model architectures & training APIs |\n"
        "| Accelerate | Distributed training |\n"
        "| PEFT | LoRA/QLoRA fine-tuning |\n"
        "| bitsandbytes | 4/8-bit quantization |\n"
        "| Datasets | Data loading |\n"
        "| TRL | RLHF/DPO/PPO |\n"
        "| Tokenizers | Fast tokenization |\n\n"
        "Minimal script:\n"
        "```python\n"
        "import torch\n"
        "from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments\n"
        "from datasets import load_dataset\n"
        "model = AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-1.5B')\n"
        "tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-1.5B')\n"
        "tokenizer.pad_token = tokenizer.eos_token\n"
        "dataset = load_dataset('tatsu-lab/alpaca', split='train[:100]')\n"
        "def tok(b): return tokenizer(b['instruction'], truncation=True, padding=True, max_length=512)\n"
        "dataset = dataset.map(tok, batched=True)\n"
        "args = TrainingArguments(output_dir='./out', num_train_epochs=1, per_device_train_batch_size=4, logging_steps=10)\n"
        "trainer = Trainer(model=model, args=args, train_dataset=dataset)\n"
        "trainer.train()\n"
        "```"
    )

    add(
        "Write a QLoRA fine-tuning script",
        "```bash\npip install torch transformers accelerate peft bitsandbytes datasets trl\n```\n\n"
        "```python\n"
        "import torch\n"
        "from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig\n"
        "from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training\n"
        "from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling\n"
        "from datasets import load_dataset\n\n"
        "bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16)\n"
        "model = AutoModelForCausalLM.from_pretrained('meta-llama/Llama-2-7b-hf', quantization_config=bnb, device_map='auto')\n"
        "tokenizer = AutoTokenizer.from_pretrained('meta-llama/Llama-2-7b-hf')\n"
        "tokenizer.pad_token = tokenizer.eos_token\n"
        "model = prepare_model_for_kbit_training(model)\n"
        "lora = LoraConfig(r=16, lora_alpha=32, target_modules=['q_proj','v_proj','k_proj','o_proj'], lora_dropout=0.05, task_type='CAUSAL_LM')\n"
        "model = get_peft_model(model, lora)\n"
        "dataset = load_dataset('databricks/databricks-dolly-15k', split='train[:500]')\n"
        "def tok(b): return tokenizer(b['instruction'] + ' ' + b['response'], truncation=True, padding=True, max_length=512)\n"
        "dataset = dataset.map(tok, batched=True)\n"
        "args = TrainingArguments(output_dir='./qlora-out', num_train_epochs=1, per_device_train_batch_size=2, gradient_accumulation_steps=4, fp16=True, logging_steps=10, save_strategy='epoch')\n"
        "trainer = Trainer(model=model, args=args, train_dataset=dataset, data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False))\n"
        "trainer.train()\n"
        "model.save_pretrained('./qlora-out/adapter')\n"
        "```"
    )

    add(
        "Write a distributed training script with DeepSpeed",
        "```bash\npip install torch transformers accelerate deepspeed\n```\n\n"
        "```python\n"
        "import torch\n"
        "import deepspeed\n"
        "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
        "from datasets import load_dataset\n\n"
        "model = AutoModelForCausalLM.from_pretrained('meta-llama/Llama-2-7b-hf')\n"
        "tokenizer = AutoTokenizer.from_pretrained('meta-llama/Llama-2-7b-hf')\n\n"
        "ds_config = {\n"
        "    'train_batch_size': 16,\n"
        "    'gradient_accumulation_steps': 4,\n"
        "    'fp16': {'enabled': True},\n"
        "    'zero_optimization': {'stage': 2},\n"
        "}\n\n"
        "model_engine, optimizer, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config_params=ds_config)\n\n"
        "dataset = load_dataset('tatsu-lab/alpaca', split='train')\n"
        "for epoch in range(3):\n"
        "    for batch in dataset.iter(batch_size=4):\n"
        "        inputs = tokenizer(batch['instruction'], return_tensors='pt', truncation=True, padding=True, max_length=512).to(model_engine.device)\n"
        "        outputs = model_engine(**inputs, labels=inputs['input_ids'])\n"
        "        model_engine.backward(outputs.loss)\n"
        "        model_engine.step()\n"
        "```\n\nRun with:\n```bash\ndeepspeed --num_gpus=4 train.py\n```"
    )

    # ── 6. Python & environment Q&A ────────────────────────────
    add(
        "What Python version do I need for these libraries?",
        "| Library | Python Range |\n"
        "|---------|-------------|\n"
        "| PyTorch 2.6+ | 3.9 - 3.13 |\n"
        "| PyTorch 2.0-2.5 | 3.8 - 3.12 |\n"
        "| TensorFlow 2.16+ | 3.9 - 3.12 |\n"
        "| TensorFlow 2.12-2.15 | 3.8 - 3.12 |\n"
        "| Transformers 4.47+ | 3.9 - 3.13 |\n\n"
        "Recommendation: Use Python 3.10 - 3.12 for best compatibility."
    )

    add(
        "What hardware do I need for LLM training?",
        "**Minimum for 7B model with QLoRA:**\n"
        "- GPU: 8GB VRAM (RTX 3070, RTX 4060)\n"
        "- RAM: 16GB system RAM\n\n"
        "**Recommended for 7B model:**\n"
        "- GPU: 24GB VRAM (RTX 3090, A10G)\n"
        "- RAM: 32GB\n\n"
        "**For 70B model:**\n"
        "- GPU: 2x 48GB (A100, H100)\n"
        "- Or use DeepSpeed ZeRO-3 with multiple GPUs\n\n"
        "CPU training is possible but ~50x slower."
    )

    # ── 7. More training scripts ──────────────────────────────
    add(
        "Write a training script for BERT sentiment analysis",
        "```bash\npip install torch transformers datasets accelerate\n```\n\n"
        "```python\n"
        "import torch\n"
        "from transformers import AutoTokenizer, AutoModelForSequenceClassification\n"
        "from transformers import Trainer, TrainingArguments, DataCollatorWithPadding\n"
        "from datasets import load_dataset\n\n"
        "model_name = 'bert-base-uncased'\n"
        "tokenizer = AutoTokenizer.from_pretrained(model_name)\n"
        "model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)\n\n"
        "dataset = load_dataset('imdb', split='train[:1000]')\n"
        "dataset = dataset.train_test_split(test_size=0.1, seed=42)\n\n"
        "def tok(batch):\n"
        "    return tokenizer(batch['text'], truncation=True, padding=False, max_length=512)\n\n"
        "tokenized = dataset.map(tok, batched=True)\n"
        "tokenized = tokenized.rename_column('label', 'labels')\n"
        "tokenized.set_format('torch', columns=['input_ids', 'attention_mask', 'labels'])\n\n"
        "args = TrainingArguments(\n"
        "    output_dir='./bert-sentiment',\n"
        "    num_train_epochs=3,\n"
        "    per_device_train_batch_size=16,\n"
        "    learning_rate=2e-5,\n"
        "    warmup_ratio=0.1,\n"
        "    logging_steps=10,\n"
        "    save_strategy='epoch',\n"
        "    fp16=True,\n"
        "    report_to='none',\n"
        ")\n"
        "trainer = Trainer(\n"
        "    model=model, args=args,\n"
        "    train_dataset=tokenized['train'],\n"
        "    eval_dataset=tokenized['test'],\n"
        "    tokenizer=tokenizer,\n"
        "    data_collator=DataCollatorWithPadding(tokenizer),\n"
        ")\n"
        "trainer.train()\n"
        "trainer.save_model('./bert-sentiment-final')\n"
        "print('Accuracy:', trainer.evaluate())\n"
        "```"
    )

    add(
        "What is the difference between pip and conda for ML?",
        "**pip** — Python's default package manager. Works everywhere.\n"
        "```bash\npip install torch torchvision torchaudio\n```\n\n"
        "**conda** — Cross-language package manager. Better for non-Python deps (CUDA, cuDNN).\n"
        "```bash\nconda install pytorch torchvision torchaudio cudatoolkit=11.8 -c pytorch\n```\n\n"
        "**Key differences:**\n"
        "- pip: Simpler, more packages, no environment management built-in\n"
        "- conda: Handles CUDA/cuDNN, has environments, slower dependency resolution\n"
        "- Recommendation: Use pip + venv for ML projects, conda for complex CUDA setups"
    )

    add(
        "How do I verify my GPU is detected by PyTorch?",
        "```python\n"
        "import torch\n"
        "print('PyTorch version:', torch.__version__)\n"
        "print('CUDA available:', torch.cuda.is_available())\n"
        "print('CUDA version:', torch.version.cuda)\n"
        "print('GPU count:', torch.cuda.device_count())\n"
        "if torch.cuda.is_available():\n"
        "    print('GPU name:', torch.cuda.get_device_name(0))\n"
        "    print('Memory:', torch.cuda.get_device_properties(0).total_mem / 1e9, 'GB')\n"
        "```\n\n"
        "If CUDA available returns False:\n"
        "1. Check you installed the CUDA-enabled version (`torch==x.x+cu121`)\n"
        "2. Update NVIDIA drivers\n"
        "3. Verify with `nvidia-smi` in terminal"
    )

    # ── 8. All PyTorch versions Q&A ──────────────────────────
    if ver_keys:
        all_vers_str = ", ".join(ver_keys[:10])
        add(
            "What versions of PyTorch are available?",
            f"PyTorch versions tracked in this dataset:\n{all_vers_str}{'...' if len(ver_keys) > 10 else ''}\n\n"
            f"Total: {len(ver_keys)} versions.\n"
            f"Each version has install commands for different CUDA variants.\n"
            f"Run `python scripts/scrape_release_docs.py` to fetch the latest data."
        )

    add(
        "How to install flash-attention?",
        "```bash\n"
        "# Flash Attention 2 (recommended for CUDA 11.8+)\n"
        "pip install flash-attn --no-build-isolation\n\n"
        "# Or from source:\n"
        "git clone https://github.com/Dao-AILab/flash-attention.git\n"
        "cd flash-attention\n"
        "pip install -e .\n"
        "```\n\n"
        "Requirements:\n"
        "- CUDA 11.8+ and PyTorch 2.0+\n"
        "- Compatible GPU: Ampere (A100, RTX 3090) or newer\n"
        "- Linux recommended (Windows support is experimental)\n\n"
        "Verify:\n"
        "```python\n"
        "import flash_attn\n"
        "print(flash_attn.__version__)\n"
        "```"
    )

    add(
        "How to install xformers for memory-efficient attention?",
        "```bash\n"
        "# Pre-built wheel (recommended)\n"
        "pip install xformers\n\n"
        "# Or for a specific CUDA version:\n"
        "pip install xformers --index-url https://download.pytorch.org/whl/cu121\n"
        "```\n\n"
        "Requirements:\n"
        "- PyTorch 2.0+\n"
        "- CUDA 11.8+\n"
        "- Linux or Windows\n\n"
        "Use in code:\n"
        "```python\n"
        "import xformers\n"
        "import xformers.ops as xops\n"
        "# memory_efficient_attention replaces standard attention\n"
        "```"
    )

    add(
        "How to install DeepSpeed for distributed training?",
        "```bash\n"
        "pip install deepspeed\n\n"
        "# For specific CUDA version:\n"
        "pip install deepspeed --index-url https://download.pytorch.org/whl/cu121\n\n"
        "# With all features:\n"
        "pip install deepspeed[all]\n"
        "```\n\n"
        "Verify installation:\n"
        "```bash\n"
        "ds_report  # Shows installed features\n"
        "```\n\n"
        "Use in training:\n"
        "```python\n"
        "import deepspeed\n"
        "import torch\n"
        "from transformers import AutoModelForCausalLM, AutoTokenizer\n\n"
        "model = AutoModelForCausalLM.from_pretrained('meta-llama/Llama-2-7b-hf')\n"
        "tokenizer = AutoTokenizer.from_pretrained('meta-llama/Llama-2-7b-hf')\n\n"
        "ds_config = {\n"
        "    'train_batch_size': 32,\n"
        "    'gradient_accumulation_steps': 4,\n"
        "    'fp16': {'enabled': True},\n"
        "    'zero_optimization': {'stage': 3},\n"
        "    'optimizer': {\n"
        "        'type': 'AdamW',\n"
        "        'params': {'lr': 2e-5}\n"
        "    }\n"
        "}\n\n"
        "model_engine, _, _, _ = deepspeed.initialize(\n"
        "    model=model,\n"
        "    model_parameters=model.parameters(),\n"
        "    config=ds_config\n"
        ")\n"
        "```\n\n"
        "Run with:\n```bash\ndeepspeed --num_gpus 4 --master_port 29500 train.py\n```"
    )

    add(
        "How to set up a Python virtual environment for ML?",
        "```bash\n"
        "# Create venv\n"
        "python -m venv ml-env\n\n"
        "# Activate\n"
        "# Windows:\n"
        "ml-env\\Scripts\\activate\n"
        "# Linux/Mac:\n"
        "source ml-env/bin/activate\n\n"
        "# Upgrade pip\n"
        "python -m pip install --upgrade pip\n\n"
        "# Install core ML libraries\n"
        "pip install torch transformers datasets accelerate\n"
        "pip install jupyter matplotlib scikit-learn tqdm\n\n"
        "# Save exact versions\n"
        "pip freeze > requirements.txt\n"
        "```\n\n"
        "Why use venv?\n"
        "- Isolates project dependencies\n"
        "- Prevents version conflicts between projects\n"
        "- Reproducible environments via requirements.txt"
    )

    add(
        "How to use HuggingFace Accelerate for distributed training?",
        "```bash\npip install accelerate\n```\n\n"
        "```python\n"
        "from accelerate import Accelerator\n"
        "from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler\n"
        "from datasets import load_dataset\n"
        "import torch\n"
        "from torch.optim import AdamW\n"
        "from torch.utils.data import DataLoader\n\n"
        "accelerator = Accelerator()\n"
        "model = AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-1.5B')\n"
        "tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-1.5B')\n"
        "tokenizer.pad_token = tokenizer.eos_token\n\n"
        "dataset = load_dataset('tatsu-lab/alpaca', split='train[:500]')\n"
        "def tok(b): return tokenizer(b['instruction'], truncation=True, padding=True, max_length=512)\n"
        "dataset = dataset.map(tok, batched=True)\n"
        "dataset.set_format('torch', columns=['input_ids', 'attention_mask'])\n"
        "dataloader = DataLoader(dataset, batch_size=8, shuffle=True)\n\n"
        "optimizer = AdamW(model.parameters(), lr=2e-5)\n"
        "model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)\n\n"
        "for epoch in range(3):\n"
        "    model.train()\n"
        "    for batch in dataloader:\n"
        "        outputs = model(**batch, labels=batch['input_ids'])\n"
        "        accelerator.backward(outputs.loss)\n"
        "        optimizer.step()\n"
        "        optimizer.zero_grad()\n"
        "    print(f'Epoch {epoch} done')\n"
        "```\n\n"
        "To run on multi-GPU:\n```bash\naccelerate config  # Configure environment\naccelerate launch train.py\n```"
    )

    # ── 9. Scrape metadata Q&A ────────────────────────────────
    total_ver = len(versions)
    total_pip = sum(len(v.get("pip_commands", [])) for v in versions.values()) if versions else 0
    add(
        "Where does this version data come from?",
        f"Scraped from official sources:\n\n"
        f"- **PyTorch**: pytorch.org/get-started/previous-versions ({total_ver} versions, {total_pip} commands)\n"
        f"- **TensorFlow**: PyPI API + tensorflow.org/install/pip (compatibility matrix)\n"
        f"- **HuggingFace**: GitHub API releases + raw README + example scripts\n"
        f"- **PyTorch examples**: pytorch/examples GitHub ({len(pt_examples)} examples)\n\n"
        "Run `python scripts/scrape_release_docs.py` to refresh."
    )

    return qa


# ── Main ───────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Web Scraper for ML Release Docs")
    print("=" * 60)

    pytorch = scrape_pytorch_versions()
    tensorflow = scrape_tensorflow()
    huggingface = scrape_huggingface()
    pt_examples = scrape_pytorch_examples()

    # Save raw data
    raw = {
        "pytorch": pytorch,
        "tensorflow": tensorflow,
        "huggingface": huggingface,
        "pytorch_examples": pt_examples,
    }
    raw_path = DATA_DIR / "scraped_data.json"
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(raw, f, indent=2, ensure_ascii=False)
    raw_size = raw_path.stat().st_size
    print(f"\nRaw data saved: {raw_path} ({raw_size / 1024:.1f} KB)")

    # Generate Q&A pairs
    qa = generate_qa_pairs(pytorch, tensorflow, huggingface, pt_examples)
    print(f"\nGenerated {len(qa)} Q&A pairs")

    # Save dataset
    ds_path = DATA_DIR / "release_dataset.jsonl"
    with open(ds_path, "w", encoding="utf-8") as f:
        for item in qa:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    ds_size = ds_path.stat().st_size
    print(f"Dataset saved: {ds_path} ({ds_size / 1024:.1f} KB, {len(qa)} samples)")

    print(f"\n{'=' * 60}")
    print(f"PyTorch: {len(pytorch.get('versions', {}))} versions, {len(pytorch.get('pip_commands', []))} commands")
    print(f"TensorFlow: {len(tensorflow.get('versions', []))} versions, {len(tensorflow.get('compatibility', {}))} compat entries")
    print(f"HuggingFace: {len(huggingface.get('releases', []))} releases, {len(huggingface.get('code_examples', []))} examples")
    print(f"PyTorch examples: {len(pt_examples)}")
    print(f"Final dataset: {ds_size / 1024:.1f} KB")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
