# proj-llm-fine

Fine-tuned 2B LLM for ML library Q&A + code generation. Runs locally via GGUF quantization.

## Overview

Ask a question like "give me libraries for LLM training" and it outputs:

1. A **pip install command** with correct pinned versions
2. A **version compatibility table** (CUDA, Python, library versions)
3. A **ready-to-run training script**

Built by fine-tuning **Qwen2.5-1.5B-Instruct** with LoRA on real scraped documentation and synthetic Q&A pairs.

## Quick Start

```bash
pip install -r requirements.txt
python src/app.py "give me libraries for llm training"
```

Launch the Gradio UI:
```bash
python src/app.py --ui
```

## Project Structure

```
data/                          # Datasets & collected data
├── pypi_versions.json         # 20 packages, 1,869 versions (PyPI API)
├── compatibility_matrix.json  # CUDA/Python version mappings
├── doc_examples.json          # Curated code examples
├── scraped_data.json          # Raw scraped HTML (131 KB)
├── release_dataset.jsonl      # 43 real scraped Q&A pairs (31 KB)
├── combined_dataset.jsonl     # 405 merged samples (771 KB)
├── training_dataset.jsonl     # 8,000 synthetic Q&A pairs (13 MB)
└── comparison_results.json    # Before/After comparison (6.6 KB)

output/                        # Fine-tuned LoRA adapters
└── adapter-cpu-test/          # ✅ Trained on 43 samples, 4 epochs

src/                           # Inference application
├── app.py                     # CLI + Gradio entrypoint
├── version_db.py              # Structured version lookup
└── prompt_builder.py          # Prompt construction with version context

scripts/                       # Build & evaluation scripts
├── collect_data.py            # Scrape PyPI + build matrices
├── scrape_release_docs.py     # Real HTML scraper (BS4 + requests)
├── generate_dataset.py        # Synthetic Q&A generation (8K pairs)
├── merge_datasets.py          # Merge release + synthetic datasets
├── fine_tune.py               # QLoRA training script (GPU)
├── train_combined.py           # CPU training
├── continue_finetune.py       # Resume training from existing adapter
├── compare_before_after.py    # Compare base vs fine-tuned model
└── show_comparison.py         # Pretty-print comparison results
```

## Datasets

| Dataset | Source | Size | Samples |
|---|---|---|---|
| `release_dataset.jsonl` | Real scraped (PyTorch, TF, HF docs) | 31 KB | 43 |
| `combined_dataset.jsonl` | 43 release + filtered synthetic | 771 KB | 405 |
| `training_dataset.jsonl` | Synthetic (template-generated) | 13 MB | 8,000 |

## Training

Fine-tuned Qwen2.5-1.5B-Instruct with LoRA (rank=8, alpha=16) on CPU:

| Run | Dataset | Samples | Epochs | Final Loss |
|---|---|---|---|---|
| 1st | release_dataset.jsonl | 43 | 1 | 2.78 |
| 2nd | release_dataset.jsonl | 43 | +3 (4 total) | 0.57 |
| 3rd | combined_dataset.jsonl | 405 | 3 | Needs GPU |

## Results

Before/after comparison shows the fine-tuned model generates accurate `pip install` commands with pinned versions, version compatibility tables, and training code — a clear improvement over the base model.

## Scraper Sources

- pytorch.org — previous versions with pip commands
- PyPI JSON API — package version history
- GitHub releases (HuggingFace, PyTorch examples)
- Raw source files (transformers, pytorch/examples)

## Requirements

See `requirements.txt`. Core dependencies: PyTorch, Transformers, PEFT, Datasets, Accelerate, BeautifulSoup4, Requests.
