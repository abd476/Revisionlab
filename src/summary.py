"""Emit aggregate GitHub Actions results without any training text."""
import json
from pathlib import Path

if __name__ == "__main__":
    counts = json.loads(Path("reports/collection.json").read_text())["splits"]
    result = json.loads(Path("reports/preference.json").read_text())
    print("## Human revision experiment\n")
    print("| Split | Source pairs | Retained |")
    print("|---|---:|---:|")
    for split in ("train", "dev", "test"):
        print(f"| {split} | {counts[split]['raw']} | {counts[split]['kept']} |")
    print("\nDevelopment preference rate with half credit for ties\n")
    for key in ("learned","shorter"):
        print(f"- {key} {result[key]['tie_adjusted']:.1%}")
    print("\nThis measures ranking of existing alternatives. The test pairs remain unused for scoring.")
