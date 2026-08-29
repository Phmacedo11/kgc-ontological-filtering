import json
from pathlib import Path
import sys
from tbox_filter import DRUM
from tbox_filter import SimKGC
from tbox_filter import RGAT

output_base = Path(__file__).parent.parent / "results"


def run_drum(dataset: str, scenario: str):
    print(f"\n=== DRUM | {dataset} | {scenario} ===")
    model = DRUM(dataset, scenario)

    total, violations, rate = model.compute_violation()
    print(f"Violation rate (top-1): {violations}/{total} = {rate:.4%}")

    metrics = model.filter_and_recompute()
    print(f"TBox-filtered metrics: {metrics}")

    output_dir = output_base / "drum" / dataset / scenario / "tbox"
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "violation_rate": rate,
            "total_predictions": total,
            "violations": violations,
            **metrics
        }, f, indent=2)


def run_simkgc(dataset: str, scenario: str):
    print(f"\n=== SimKGC | {dataset} | {scenario} ===")
    model = SimKGC(dataset, scenario)

    metrics = model.run()
    print(f"TBox-filtered metrics: {metrics}")

    output_dir = output_base / "simkgc" / dataset / scenario / "tbox"
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def run_rgat(dataset: str, scenario: str):
    print(f"\n=== RGAT | {dataset} | {scenario} ===")
    model = RGAT(dataset, scenario)
    metrics = model.run()
    print(f"TBox-filtered metrics: {metrics}")

    output_dir = output_base / "rgat" / dataset / scenario / "tbox"
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    run_rgat("yago", "transductive")

   