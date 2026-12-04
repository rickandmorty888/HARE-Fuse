# HARE-Fuse

Training sources for the ABIDE-I and ADHD200 results in the manuscript's main comparison table.

![Motivation for HARE-Fuse, showing how view utility changes across contexts and how a reliable anchor receives bounded corrections.](docs/assets/motivation-landscape.png)

- **8-expert model**. The base training code fits the expert scores, cross-fits the family encoders and residual heads, and estimates admission weights from training-fold evidence. Fusion adds the gated, bounded corrections to the anchor logits.
- **11-expert model**. The extension trains BolT, STAGIN, and ASD-DiagNet separately and adds their gated corrections to the frozen base member logits. Each member is converted to a probability before averaging.

The archived expert audit contains nine candidate columns. The canonical base scoring policy uses Basic FC for sFC, the mean of the two temporal Extra Trees scores for BOLD, and the individual dFC and sMRI scores. The code preserves that policy and the paper's model labels.

## Source entry points

Install the Python dependencies with `python -m pip install -r requirements.txt`. Set `HARE_DATA_DIR` to the prepared feature directory and `HARE_WORK_DIR` to the fold workspace. The original runners expect the historical relative layout, including the fold manifests and upstream fold artifacts. See the [feature registry](base/scripts/benchmark_v1/data_registry.py) and [fold registry](base/scripts/benchmark_v1/fold_registry.py) for input paths and split roles.

Run `python run.py --help` to list the commands, or `python run.py COMMAND --help` for the options of one command.

| Step | Command |
| --- | --- |
| Base expert fitting and fold setup | `python run.py train-stage1` |
| Structured encoders and bounded residual training | `python run.py train-stage2` |
| Evidence-gated base replay | `python run.py replay-base` |
| 11-expert extension on ABIDE-I | `train-bolt-stagin-abide`, `fit-extension-abide`, `train-asd-diagnet-abide` |
| 11-expert extension on ADHD200 | `train-bolt-stagin-adhd`, `fit-extension-adhd`, `train-asd-diagnet-adhd` |

The 11-expert runners also expect prepared extension inputs and the upstream BolT and STAGIN source trees. Set `HARE_EXTENSION_DIR` to the historical extension workspace when replaying those jobs. These source paths and the historical fold artifacts are external inputs to this source package.

## Validation and test roles

The historical structured encoder uses a fixed epoch budget. For new runs, set `HARE_VALIDATION_PATIENCE` to a positive integer to stop the structured encoder on development-validation binary cross-entropy and restore its lowest-loss checkpoint. Use a fresh fold workspace for this setting. The 11-expert BolT and STAGIN trainers also retain their original early stopping on an internal checkpoint split formed from training subjects.

The reported main table uses development-validation folds. If development-validation is used for early stopping, evaluate the selected model on the reserved test fold to report held-out performance. The `python run.py evaluate-reserved-test` command implements the original formal base checkpoint contract and requires its unlock manifest.
