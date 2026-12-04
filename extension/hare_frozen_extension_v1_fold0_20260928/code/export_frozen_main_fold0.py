"""Reconstruct ABIDE fold0 from the exact V10/V11 main-paper code chain.

Read-only against historical checkpoints. Writes a NEW export directory and
requires exact replay of reviewer_experiments/01_missing_modality fold0 input.
The 805/101/101 split is V54.split_8_1_1(ABIDE,0); only train805 and the
main-paper validation101 are exported. The separate test101 is excluded.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

from os import environ as _environ
_MANUSCRIPT_ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'base').is_dir() and (p / 'extension').is_dir())
_SOURCE_ROOT = _MANUSCRIPT_ROOT / 'base'
_WORK_ROOT = Path(_environ.get('HARE_WORK_DIR', _MANUSCRIPT_ROOT / 'runs')).resolve()
_DATA_ROOT = Path(_environ.get('HARE_DATA_DIR', _MANUSCRIPT_ROOT / 'data')).resolve()
_EXTENSION_ROOT = Path(_environ.get('HARE_EXTENSION_DIR', _MANUSCRIPT_ROOT / 'extension')).resolve()

import numpy as np
import pandas as pd

from contracts import ContractError
from prepare_baseline import prepare as prepare_baseline


PROJECT = Path(str(_DATA_ROOT))
WORK = Path(str(_WORK_ROOT / 'results/versioned_experiments'))
REPLAY = PROJECT / "experiments_tmi_final" / "reviewer_experiments" / "01_missing_modality"
SOURCE = REPLAY / "rev01_generate_A.py"
V10 = WORK / "v10_cross_view_representation_exploratory_v1" / "ABIDE" / "outer_fold_0" / "R2_K0.10"
EVIDENCE = WORK / "v11_architecture_closure_exploratory_v1" / "ABIDE" / "outer_fold_0" / "F0" / "bootstrap_evidence.csv"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_replay():
    spec = importlib.util.spec_from_file_location("hare_original_fold0_replay", SOURCE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def export(output: Path) -> dict:
    if output.exists():
        raise ContractError(f"output exists: {output}")
    mod = _load_replay()
    engine, _ = mod.V9D.V80.configure("ABIDE")
    data = engine.V54.load_views("ABIDE")
    split = engine.V54.split_8_1_1("ABIDE", 0)
    state = mod.V9D.load_train_state("ABIDE", 0, engine, data, split)
    if (len(state["train_ids"]), len(state["validation_ids"]), len(split["test"])) != (805, 101, 101):
        raise ContractError("historical 805/101/101 fold0 split mismatch")
    if state["anchor"] != "static_fc":
        raise ContractError("unexpected historical fold0 anchor")
    # The checkpoints predate formal_pipeline.transform_shared's private fifth
    # block. Keep this local to the exporter; never mutate the source module.
    def frozen_four_block(pls, anchor, auxiliary):
        ca, cb = pls.transform(anchor, auxiliary)
        shared = np.column_stack((ca, cb, ca * cb, np.abs(ca - cb))).astype(np.float32)
        if shared.shape[1] != 16:
            raise ContractError(f"frozen four-block width changed: {shared.shape[1]}")
        return shared
    engine.transform_shared = frozen_four_block
    # V9D.reconstruct_corrections reads the V8.1 latent_cache, whereas the
    # frozen V10 residuals were trained against V10's *retrained* encoders.
    # The paper replay loads those V10 encoders from each member directory.
    oof_correction, val_correction = {}, {}
    for family in (f for f in engine.FAMILIES if f != state["anchor"]):
        oof = np.full(len(state["labels"]), np.nan, dtype=float)
        val_members = []
        for j in range(5):
            latent = V10 / "shared_latent" / f"inner_fold_{j}"
            pre = mod.joblib.load(latent / "preprocessor.joblib")
            held_local = np.flatnonzero(state["assignment"] == j)
            held_arrays = engine.V54.transform(pre, data, state["train_indexes"][held_local])
            val_arrays = engine.V54.transform(pre, data, state["validation_indexes"])
            reps = {}
            for fam in (state["anchor"], family):
                enc = engine.load_encoder(latent / "encoders" / f"{fam}.pt")
                reps[fam] = (engine.V54.encode(enc, engine.V54.family_values(fam, held_arrays)),
                             engine.V54.encode(enc, engine.V54.family_values(fam, val_arrays)))
            res = V10 / "residuals" / family / f"inner_fold_{j}"
            paired = mod.joblib.load(res / "paired_pls.joblib")
            model = engine.load_residual(res / "residual_checkpoint.pt")
            ha, va = reps[state["anchor"]]
            hb, vb = reps[family]
            oof[held_local] = engine.V62.predict_correction(model, frozen_four_block(paired, ha, hb))
            val_members.append(engine.V62.predict_correction(model, frozen_four_block(paired, va, vb)))
        if not np.isfinite(oof).all():
            raise ContractError(f"non-finite frozen OOF correction: {family}")
        oof_correction[family] = oof
        val_correction[family] = val_members
    evidence = pd.read_csv(EVIDENCE)
    lam = {str(row.auxiliary): float(row.lambda_D0) for row in evidence.itertuples()}
    expected_aux = set(engine.FAMILIES) - {state["anchor"]}
    if set(lam) != expected_aux or set(oof_correction) != expected_aux:
        raise ContractError("frozen auxiliary set mismatch")
    train_final = np.asarray(state["anchor_logits"], float).copy()
    for family in expected_aux:
        train_final += lam[family] * oof_correction[family]
    member_anchor, member_final = [], []
    for j, member in enumerate(state["members"]):
        p = np.clip(member["calibrated"][state["anchor"]], 1e-7, 1 - 1e-7)
        za = np.log(p / (1 - p))
        zf = za.copy()
        for family in expected_aux:
            zf += lam[family] * val_correction[family][j]
        member_anchor.append(za)
        member_final.append(zf)
    member_anchor = np.stack(member_anchor)
    member_final = np.stack(member_final)
    p_anchor = (1 / (1 + np.exp(-np.clip(member_anchor, -30, 30)))).mean(axis=0)
    p_joint = (1 / (1 + np.exp(-np.clip(member_final, -30, 30)))).mean(axis=0)
    old = pd.read_csv(REPLAY / "fold_0_subject_inputs.csv", dtype={"subject_id": str})
    if not np.array_equal(old.subject_id.to_numpy(), state["validation_ids"]):
        raise ContractError("historical main-paper subject order mismatch")
    if not np.array_equal(old.y_true.to_numpy(int), state["validation_labels"]):
        raise ContractError("historical main-paper labels mismatch")
    joint_error = float(np.max(np.abs(p_joint - old.p_joint.to_numpy(float))))
    anchor_error = float(np.max(np.abs(p_anchor - old.p_anchor.to_numpy(float))))
    error = max(joint_error, anchor_error)
    # Historical sklearn 1.7.2 checkpoints are replayed under local 1.8.0.
    # Keep a tight numerical-drift bound and record the exact discrepancy.
    if error > 2e-5:
        raise ContractError(f"five-member main-paper replay differs: joint={joint_error}, anchor={anchor_error}, lambda={lam}")
    output.mkdir(parents=True, exist_ok=False)
    train_ids = np.asarray(state["train_ids"], str)
    valid_ids = np.asarray(state["validation_ids"], str)
    dataset = output / "dataset.npz"
    np.savez_compressed(dataset, train_ids=train_ids, train_y=state["labels"],
                        valid_ids=valid_ids, valid_y=state["validation_labels"],
                        train_inner_fold=state["assignment"],
                        train_fc=data["fc"][state["train_indexes"]],
                        valid_fc=data["fc"][state["validation_indexes"]],
                        train_bold=data["bold"][state["train_indexes"]],
                        valid_bold=data["bold"][state["validation_indexes"]])
    dataset.with_suffix(".json").write_text(json.dumps({
        "outer_fold": 0, "train_n": 805, "validation_n": 101,
        "test_n_excluded": 101, "outer_test_data_exported": False,
        "source": str(SOURCE), "source_sha256": sha(SOURCE),
        "main_replay_sha256": sha(REPLAY / "fold_0_subject_inputs.csv"),
        "output_sha256": sha(dataset)}, indent=2), encoding="utf-8")
    oof_file = output / "original_train_oof.csv"
    pd.DataFrame({"subject_id": train_ids, "y_true": state["labels"],
                  "inner_fold": state["assignment"],
                  "anchor_logit": state["anchor_logits"],
                  "final_logit": train_final}).to_csv(oof_file, index=False)
    hare_file, anchor_file = output / "original_hare_valid.csv", output / "original_anchor_valid.csv"
    for path, p in ((hare_file, p_joint), (anchor_file, p_anchor)):
        pd.DataFrame({"subject_id": valid_ids, "y_true": state["validation_labels"],
                      "y_prob": p}).to_csv(path, index=False)
    members_file = output / "original_member_logits.npz"
    np.savez_compressed(members_file, valid_ids=valid_ids, member_logits=member_final)
    folds = []
    for k in range(5):
        held = np.where(state["assignment"] == k)[0]
        fit = np.where(state["assignment"] != k)[0]
        folds.append({"fold": k, "held_ids": train_ids[held].tolist(),
                      "fit_ids": train_ids[fit].tolist(),
                      "checkpoint_ids": train_ids[fit].tolist(),
                      "preprocess_fit_ids": train_ids[fit].tolist(),
                      "checkpoint_note": "historical fixed-training pipeline; no separate checkpoint partition attested"})
    lineage = output / "original_lineage.json"
    lineage.write_text(json.dumps({
        "name": "frozen_HARE", "family": "baseline", "source": str(SOURCE),
        "source_sha256": sha(SOURCE),
        "outer_validation_used_for_score_model_selection": False,
        "outer_test_used": False, "oof_folds": folds,
        "validation_fit_ids": train_ids.tolist(),
        "validation_checkpoint_ids": train_ids.tolist(),
        "validation_preprocess_fit_ids": train_ids.tolist(),
        "validation_member_fit_note": "union of five historical inner-fit sets; member-specific fits recorded in oof_folds",
        "historical_replay_max_abs_error": error,
        "historical_replay_tolerance": 2e-5,
        "historical_sklearn_version": "1.7.2",
        "main_result_partition": "8-1-1 validation101, separate test101 excluded"
    }, indent=2), encoding="utf-8")
    baseline = output / "frozen_HARE.npz"
    prepare_baseline(dataset, oof_file, hare_file, anchor_file, members_file,
                     None, lineage, baseline)
    result = {"status": "PASS", "baseline": str(baseline), "dataset": str(dataset),
              "replay_max_abs_error": error, "train_n": 805, "validation_n": 101,
              "test_n_excluded": 101, "anchor": state["anchor"], "lambda": lam}
    (output / "EXPORT_RESULT.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(export(args.output), indent=2))


if __name__ == "__main__":
    main()
