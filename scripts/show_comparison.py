"""Read and display comparison results from JSON."""
import json

with open("data/comparison_results.json", encoding="utf-8") as f:
    data = json.load(f)

SEP = "-" * 70
print("=" * 70)
print("BEFORE vs AFTER Fine-tuning Comparison")
print("=" * 70)
print(f"Base model: {data['base_model']}")
print(f"Adapter:    {data['adapter_path']}")
print()

for i, (b, a) in enumerate(zip(data["before"], data["after"])):
    print(SEP)
    print(f"Q{i+1}: {b['prompt']}")
    print(SEP)
    print(f"\n[BEFORE] ({b['time_sec']}s):")
    print(f"  {b['response'][:300]}")
    print(f"\n[AFTER]  ({a['time_sec']}s):")
    print(f"  {a['response'][:300]}")
    print()

# Format analysis
print(SEP)
print("ANALYSIS")
print(SEP)
improved = 0
same = 0
for i in range(len(data["before"])):
    b = data["before"][i]["response"]
    a = data["after"][i]["response"]
    b_struct = "```" in b or "pip install" in b or "| " in b
    a_struct = "```" in a or "pip install" in a or "| " in a

    # Check for version specificity
    b_has_ver = any(c.isdigit() and "." in b[b.find(c)-1:b.find(c)+5] for c in b if c.isdigit())
    a_has_ver = any(c.isdigit() and "." in a[a.find(c)-1:a.find(c)+5] for c in a if c.isdigit())

    print(f"\nQ{i+1}: {data['before'][i]['prompt']}")
    if a_struct and not b_struct:
        print("  -> AFTER better: uses structured format (code blocks / tables)")
        improved += 1
    elif a_has_ver and not b_has_ver:
        print("  -> AFTER better: includes specific version numbers")
        improved += 1
    elif a_struct == b_struct:
        print("  -> Similar quality (both structured or both generic)")
        same += 1
    else:
        print("  -> BEFORE better")
    print(f"     BEFORE had format: {b_struct}, had versions: {b_has_ver}")
    print(f"     AFTER  had format: {a_struct}, had versions: {a_has_ver}")

print(f"\n{SEP}")
print(f"AFTER improved:  {improved}/{len(data['before'])}")
print(f"Similar:         {same}/{len(data['before'])}")
print(f"BEFORE better:   {len(data['before']) - improved - same}/{len(data['before'])}")
print(f"{SEP}")
