from __future__ import annotations
import argparse, json
from formal_pipeline import run_phase_a

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("ABIDE", "ADHD200"))
    parser.add_argument("--fold", required=True, type=int, choices=range(10))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_phase_a(args.dataset, args.fold, args.resume), indent=2))
