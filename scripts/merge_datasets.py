"""
Merge release_dataset.jsonl + filtered training_dataset.jsonl.
Filters synthetic data for high-quality samples with both pip install + code.
Saves combined dataset and trains for 5 epochs.
"""
import json, random
from pathlib import Path

DATA_DIR = Path("data")
random.seed(42)

# ── 1. Load release dataset (real scraped data) ──
release = []
with open(DATA_DIR / "release_dataset.jsonl", encoding="utf-8") as f:
    for line in f:
        release.append(json.loads(line))
print(f"Release dataset: {len(release)} samples")

# ── 2. Filter synthetic dataset for high-quality samples ──
synthetic = []
with open(DATA_DIR / "training_dataset.jsonl", encoding="utf-8") as f:
    for line in f:
        synthetic.append(json.loads(line))
print(f"Synthetic dataset: {len(synthetic)} total")

# Filter for samples that have both pip install commands AND python code
filtered = []
for s in synthetic:
    out = s["output"]
    has_pip = "```bash" in out or "pip install" in out
    has_code = "```python" in out
    has_table = "| " in out and "---" in out
    inst = s["instruction"].lower()

    # Prioritize: code with pip install > code only > pip only > general
    score = 0
    if has_pip and has_code: score += 3
    if has_table: score += 2
    if any(kw in inst for kw in ["train", "install", "script", "library", "lora", "qlora", "cuda", "version"]): score += 1

    filtered.append((score, s))

# Sort by score descending, take top 500 unique
filtered.sort(key=lambda x: -x[0])
top_synthetic = [s for _, s in filtered[:500]]

# Also add some diverse lower-scored ones for variety
diverse = [s for _, s in filtered[500:1000] if random.random() < 0.3]
combined = release + top_synthetic + diverse

# Deduplicate by instruction text
seen = set()
unique = []
for s in combined:
    h = s["instruction"][:100]
    if h not in seen:
        seen.add(h)
        unique.append(s)

print(f"Filtered synthetic (top): {len(top_synthetic)}")
print(f"Diverse synthetic: {len(diverse)}")
print(f"Combined unique: {len(unique)}")

# Save combined dataset
out_path = DATA_DIR / "combined_dataset.jsonl"
with open(out_path, "w", encoding="utf-8") as f:
    for s in unique:
        f.write(json.dumps(s, ensure_ascii=False) + "\n")
print(f"Saved to {out_path}")

# ── 3. Count stats ──
cats = {"pip+code": 0, "pip_only": 0, "code_only": 0, "other": 0}
for s in unique:
    o = s["output"]
    if "```bash" in o and "```python" in o: cats["pip+code"] += 1
    elif "```bash" in o or "pip install" in o: cats["pip_only"] += 1
    elif "```python" in o: cats["code_only"] += 1
    else: cats["other"] += 1

print(f"\nCategory breakdown:")
for k, v in cats.items():
    print(f"  {k}: {v}")
print(f"Total combined size: {sum(len(json.dumps(s)) for s in unique) / 1024:.1f} KB")
