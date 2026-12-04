"""Run the public HARE-Fuse training and evaluation commands."""

import argparse
from pathlib import Path
import subprocess
import sys


COMMANDS = {
    "train-stage1": ("base/experiments/v6_2_3_formal_main_table/run_phase_a.py",
                     "Fit the base experts and prepare a development fold."),
    "train-stage2": ("base/experiments/v9_post_confirmatory_exploratory/run_v10_cross_view_representation.py",
                     "Train the structured encoders and bounded residual heads."),
    "replay-base": ("base/experiments/v11_architecture_closure_exploratory/run_v11_architecture_closure.py",
                    "Replay the frozen evidence-gated base model."),
    "train-bolt-stagin-abide": ("extension/hare_expert_encoder_v4_10fold_20260930/code/train_candidate.py",
                               "Train BolT or STAGIN for ABIDE-I."),
    "train-bolt-stagin-adhd": ("extension/hare_adhd_extension_10fold_20261005/code/train_candidate.py",
                              "Train BolT or STAGIN for ADHD200."),
    "fit-extension-abide": ("extension/hare_expert_encoder_v4_10fold_20260930/code/pilot.py",
                            "Fit the BolT and STAGIN corrections for ABIDE-I."),
    "fit-extension-adhd": ("extension/hare_adhd_extension_10fold_20261005/code/pilot.py",
                           "Fit the BolT and STAGIN corrections for ADHD200."),
    "train-asd-diagnet-abide": ("extension/hare_sfc_extension_v5_repair_20261002/code/sfc_extension.py",
                               "Train ASD-DiagNet and its correction for ABIDE-I."),
    "train-asd-diagnet-adhd": ("extension/hare_adhd_extension_10fold_20261005/code/sfc_extension.py",
                              "Train ASD-DiagNet and its correction for ADHD200."),
    "evaluate-reserved-test": ("base/experiments/v6_2_3_formal_main_table/run_phase_b.py",
                               "Evaluate a frozen base checkpoint on the reserved test fold."),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    description = "\n".join(f"  {name:<27} {help_text}" for name, (_, help_text) in COMMANDS.items())
    parser.epilog = "Commands:\n" + description
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.add_argument("command", metavar="COMMAND", choices=COMMANDS)
    parser.add_argument("arguments", nargs=argparse.REMAINDER,
                        help="arguments for the selected command")
    args = parser.parse_args()
    script, _ = COMMANDS[args.command]
    source = Path(__file__).resolve().parent / script
    return subprocess.call([sys.executable, str(source), *args.arguments])


if __name__ == "__main__":
    raise SystemExit(main())
