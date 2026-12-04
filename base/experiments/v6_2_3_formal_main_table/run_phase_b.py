from __future__ import annotations
import argparse, json
from pathlib import Path
from formal_pipeline import run_phase_b

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("ABIDE", "ADHD200"))
    parser.add_argument("--fold", required=True, type=int, choices=range(10))
    parser.add_argument("--unlock-manifest", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_phase_b(args.dataset, args.fold, args.unlock_manifest, args.resume), indent=2))
