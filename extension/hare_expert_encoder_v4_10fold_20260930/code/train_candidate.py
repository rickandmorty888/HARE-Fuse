"""Five-fold frozen BolT/STAGIN expert cache, isolated from outer validation/test.

Uses pinned author architectures with the project's CC200/100-timepoint input.
This is an aligned architecture adaptation, not exact original-paper training.
Run once per candidate; each run trains five OOF models plus one model for
development-validation prediction. It never evaluates the outer test.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn

from contracts import ContractError


def safe_gram_row_normalize(gram: torch.Tensor) -> torch.Tensor:
    """STAGIN's Gram regularizer with a finite zero-row convention.

    The author implementation divides every row by its maximum without an
    epsilon. A zero GIN activation produces a zero Gram row and 0/0, making
    the orthogonality loss and gradients NaN. Positive rows are unchanged.
    """
    denom = gram.max(dim=-1, keepdim=True).values
    return gram / denom.clamp_min(torch.finfo(gram.dtype).eps)


def stable_stagin_forward(model, model_module, v, a, t, sampling_endpoints):
    """Author forward, changing only the zero-denominator Gram operation."""
    rearrange, repeat = model_module.rearrange, model_module.repeat
    logit = 0.0
    reg_ortho = 0.0
    attention = {"node-attention": [], "time-attention": []}
    latent_list = []
    minibatch_size, num_timepoints, num_nodes = a.shape[:3]
    time_encoding = model.timestamp_encoder(t, sampling_endpoints)
    time_encoding = repeat(time_encoding, "b t c -> t b n c", n=num_nodes)
    h = torch.cat([v, time_encoding], dim=3)
    h = rearrange(h, "b t n c -> (b t n) c")
    h = model.initial_linear(h)
    a = model._collate_adjacency(a, model.sparsity)
    for layer, (graph, readout, transformer, linear) in enumerate(zip(
            model.gnn_layers, model.readout_modules,
            model.transformer_modules, model.linear_layers)):
        h = graph(h, a)
        h_bridge = rearrange(h, "(b t n) c -> t b n c", t=num_timepoints,
                             b=minibatch_size, n=num_nodes)
        h_readout, node_attention = readout(h_bridge, node_axis=2)
        if model.token_parameter is not None:
            h_readout = torch.cat([h_readout,
                                   model.token_parameter[layer].expand(
                                       -1, h_readout.shape[1], -1)])
        h_attend, time_attention = transformer(h_readout)
        ortho_latent = rearrange(h_bridge, "t b n c -> (t b) n c")
        gram = torch.bmm(ortho_latent, ortho_latent.permute(0, 2, 1))
        if model.training:
            small_rows = (gram.amax(dim=-1) <= torch.finfo(gram.dtype).eps).sum().detach()
            previous = getattr(model, "stagin_small_gram_rows", None)
            model.stagin_small_gram_rows = small_rows if previous is None else previous + small_rows
        reg_ortho = reg_ortho + (safe_gram_row_normalize(gram)
                                 - torch.eye(num_nodes, device=gram.device)).triu().norm(
                                     dim=(1, 2)).mean()
        latent = model.cls_token(h_attend)
        logit = logit + model.dropout(linear(latent))
        attention["node-attention"].append(node_attention)
        attention["time-attention"].append(time_attention)
        latent_list.append(latent)
    logit = logit.squeeze(1)
    attention["node-attention"] = torch.stack(attention["node-attention"], dim=1).detach().cpu()
    attention["time-attention"] = torch.stack(attention["time-attention"], dim=1).detach().cpu()
    latent = torch.stack(latent_list, dim=1)
    return logit, attention, latent, reg_ortho


def source_digest(root: Path) -> str:
    files = sorted(root.rglob("*.py"))
    if not files:
        raise ContractError(f"no Python source under {root}")
    h = hashlib.sha256()
    for path in files:
        h.update(str(path.relative_to(root)).replace("\\", "/").encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_dir(source_root: Path, name: str) -> Path:
    if name not in ("BolT", "STAGIN"):
        raise ContractError("unsupported expert source")
    directory = "BolT" if name == "BolT" else "stagin"
    options = [source_root / "sources" / directory, source_root / directory]
    present = [path for path in options if path.is_dir()]
    if len(present) != 1:
        raise ContractError(f"expected exactly one pinned {name} source directory")
    return present[0]


def architecture(name: str, source_root: Path, roi: int):
    if name == "BolT":
        source = source_dir(source_root, name)
        sys.path.insert(0, str(source))
        from Models.BolT.bolT import BolT
        hp = SimpleNamespace(dim=roi, nOfLayers=4, numHeads=36, headDim=20,
                             windowSize=20, shiftCoeff=.4, fringeCoeff=2,
                             focalRule="expand", mlpRatio=1, attentionBias=True,
                             drop=.1, attnDrop=.1, pooling="cls", lambdaCons=1.)
        model = BolT(hp, SimpleNamespace(nOfClasses=2))

        def forward(z):
            logits, latent = model(z)
            regularizer = ((latent - latent.mean(1, keepdim=True)) ** 2).mean()
            return logits, regularizer, latent.mean(1)
        family, lr = "bold", 2e-4
    elif name == "STAGIN":
        source = source_dir(source_root, name)
        model_module = load_module("frozen_stagin_model", source / "model.py")
        bold_module = load_module("frozen_stagin_bold", source / "util" / "bold.py")
        model = model_module.ModelSTAGIN(roi, 128, 2, 1, 4, 30,
                                        dropout=.5, cls_token="sum", readout="sero")

        def forward(z):
            ts = z.transpose(1, 2)
            adj, points = bold_module.process_dynamic_fc(ts, 50, 3, dynamic_length=None)
            adj = torch.nan_to_num(adj, nan=0., posinf=0., neginf=0.)
            v = torch.eye(roi, device=z.device)[None, None].repeat(z.shape[0], len(points), 1, 1)
            logits, _attention, latent, orthogonality = stable_stagin_forward(
                model, model_module, v, adj, ts.transpose(0, 1), [p + 50 for p in points])
            return logits, 1e-5 * orthogonality, latent.flatten(1)
        family, lr = "dfc", 5e-4
    else:
        raise ContractError("only pinned BolT and STAGIN adapters are implemented")
    return model, forward, family, lr, source


def predict(forward, x: np.ndarray, index: np.ndarray, device: torch.device,
            batch_size: int) -> tuple[np.ndarray, np.ndarray, float]:
    logits, features, losses = [], [], []
    with torch.no_grad():
        for start in range(0, len(index), batch_size):
            block = index[start:start + batch_size]
            z = torch.from_numpy(x[block]).to(device)
            score, reg, latent = forward(z)
            if (score.ndim != 2 or score.shape[1] != 2
                    or not torch.isfinite(score).all()
                    or not torch.isfinite(reg)
                    or not torch.isfinite(latent).all()):
                raise ContractError("nonfinite/invalid expert output")
            logits.append((score[:, 1] - score[:, 0]).cpu().numpy())
            features.append(latent.cpu().numpy())
            losses.append(float(reg))
    return np.concatenate(logits), np.concatenate(features), float(np.mean(losses))


def fit_one(name: str, source_root: Path, x: np.ndarray, y: np.ndarray,
            fit: np.ndarray, checkpoint: np.ndarray, apply_x: np.ndarray,
            apply_rows: np.ndarray, model_dir: Path, *, seed: int, epochs: int,
            device: torch.device) -> tuple[np.ndarray, np.ndarray, dict]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model, forward, family, lr, source = architecture(name, source_root, x.shape[1])
    model.to(device)
    parameter_count = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.)
    batch_size = 8 if name == "BolT" else 3
    cycle = min(30, epochs)
    batch_count = int(np.ceil(len(fit) / batch_size))
    if len(fit) % batch_size == 1 and batch_count > 1:
        batch_count -= 1
    max_lr = 2 * lr
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=max_lr, total_steps=cycle * batch_count,
        pct_start=.3 if name == "BolT" else .2,
        div_factor=max_lr / lr,
        final_div_factor=10 if name == "BolT" else 1000)
    best_loss, best_epoch, best_state = float("inf"), 0, None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = np.random.permutation(fit)
        batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
        if len(batches) > 1 and len(batches[-1]) == 1:
            batches[-2] = np.r_[batches[-2], batches.pop()]
        fit_losses = []
        for rows in batches:
            z = torch.from_numpy(x[rows]).to(device)
            labels = torch.from_numpy(y[rows]).long().to(device)
            opt.zero_grad()
            score, regularizer, _latent = forward(z)
            loss = nn.functional.cross_entropy(score, labels) + regularizer
            if not torch.isfinite(loss):
                raise ContractError(
                    f"nonfinite expert loss at epoch {epoch}: "
                    f"score_finite={bool(torch.isfinite(score).all())}, "
                    f"regularizer_finite={bool(torch.isfinite(regularizer))}")
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 5.,
                                                error_if_nonfinite=True)
            if not torch.isfinite(grad_norm):
                raise ContractError(f"nonfinite gradient norm at epoch {epoch}")
            opt.step()
            if epoch <= cycle:
                scheduler.step()
            fit_losses.append(float(loss.detach()))
        model.eval()
        checkpoint_logit, _, checkpoint_reg = predict(forward, x, checkpoint,
                                                       device, batch_size)
        checkpoint_prob = 1 / (1 + np.exp(-np.clip(checkpoint_logit, -60, 60)))
        ce = float(log_loss(y[checkpoint], checkpoint_prob, labels=[0, 1]))
        auc = float(roc_auc_score(y[checkpoint], checkpoint_prob))
        history.append({"epoch": epoch, "fit_loss": float(np.mean(fit_losses)),
                        "checkpoint_nll": ce, "checkpoint_auc": auc,
                        "checkpoint_regularizer": checkpoint_reg,
                        "learning_rate": opt.param_groups[0]["lr"]})
        if ce < best_loss - 1e-5:
            best_loss, best_epoch = ce, epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch >= 30 and epoch - best_epoch >= 20:
            break
    if best_state is None:
        raise ContractError("no finite expert checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    model_dir.mkdir(parents=True, exist_ok=False)
    torch.save({"state_dict": best_state, "source_sha256": source_digest(source),
                "training_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "epoch": best_epoch, "expert": name}, model_dir / "best.pt")
    (model_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    logit, feature, _ = predict(forward, apply_x, apply_rows, device, batch_size)
    info = {"best_epoch": best_epoch, "stopped_epoch": epoch,
            "stopping_reason": "checkpoint_plateau" if epoch < epochs else "epoch_cap_not_certified_converged",
            "checkpoint_nll": best_loss, "parameters_upstream": parameter_count,
            "feature_dim": int(feature.shape[1]), "fit_n": len(fit),
            "checkpoint_n": len(checkpoint), "apply_n": len(apply_rows)}
    if name == "STAGIN":
        count = getattr(model, "stagin_small_gram_rows", None)
        info["stagin_small_gram_rows"] = int(count.item()) if count is not None else 0
    (model_dir / "SUCCESS.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return logit, feature, info


def train(dataset: Path, source_root: Path, output: Path, *, name: str,
          seed: int = 20260928, epochs: int = 100, smoke: bool = False) -> dict:
    if output.exists():
        raise ContractError(f"output exists; refusing overwrite: {output}")
    if not 2 <= epochs <= 100:
        raise ContractError("epochs must be 2..100")
    if not smoke and (seed, epochs) != (20260928, 100):
        raise ContractError("v1 full expert training freezes seed/epoch cap at 20260928/100")
    dataset_manifest_path = dataset.with_suffix(".json")
    dataset_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    if dataset_manifest.get("outer_fold") not in range(10) or dataset_manifest.get("outer_test_data_exported") is not False or dataset_manifest.get("output_sha256") != hashlib.sha256(dataset.read_bytes()).hexdigest():
        raise ContractError("dataset split/hash manifest mismatch")
    with np.load(dataset, allow_pickle=False) as data:
        ids, y = data["train_ids"].astype(str), data["train_y"].astype(int)
        valid_ids, valid_y = data["valid_ids"].astype(str), data["valid_y"].astype(int)
        fold = data["train_inner_fold"].astype(int)
        x = np.ascontiguousarray(data["train_bold"], dtype=np.float32)
        valid_x = np.ascontiguousarray(data["valid_bold"], dtype=np.float32)
    if x.ndim != 3 or valid_x.ndim != 3 or x.shape[1:] != valid_x.shape[1:]:
        raise ContractError("BOLD shape mismatch")
    if len(ids) != len(y) or len(ids) != len(fold) or len(valid_ids) != len(valid_y):
        raise ContractError("dataset lengths mismatch")
    if not smoke and (len(ids) + len(valid_ids) not in (906, 907, 908)
                      or not 805 <= len(ids) <= 807 or not 100 <= len(valid_ids) <= 101):
        raise ContractError("unexpected ABIDE outer train/validation sizes")
    if len(set(ids)) != len(ids) or len(set(valid_ids)) != len(valid_ids) or set(ids) & set(valid_ids):
        raise ContractError("duplicate/overlapping IDs")
    if set(fold) != set(range(5)) or not np.isfinite(x).all() or not np.isfinite(valid_x).all():
        raise ContractError("invalid folds/nonfinite BOLD")
    source = source_dir(source_root, name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not smoke and device.type != "cuda":
        raise ContractError("full expert training requires CUDA; CPU is smoke-only")
    output.mkdir(parents=True, exist_ok=False)
    logits = np.full(len(ids), np.nan)
    features = None
    records, histories = [], []
    for k in range(5):
        held = np.where(fold == k)[0]
        upstream = np.where(fold != k)[0]
        fit, checkpoint = train_test_split(upstream, test_size=.15,
                                           stratify=y[upstream], random_state=seed + k)
        fold_logit, fold_features, info = fit_one(
            name, source_root, x, y, fit, checkpoint, x, held,
            output / "models" / f"oof_fold_{k}", seed=seed + k,
            epochs=2 if smoke else epochs, device=device)
        logits[held] = fold_logit
        if features is None:
            features = np.full((len(ids), fold_features.shape[1]), np.nan, dtype=np.float32)
        features[held] = fold_features
        records.append({"fold": k, "held_ids": ids[held].tolist(),
                        "fit_ids": ids[fit].tolist(),
                        "checkpoint_ids": ids[checkpoint].tolist(),
                        "preprocess_fit_ids": ids[fit].tolist()})
        histories.append({"fold": k, **info})
    all_rows = np.arange(len(ids))
    fit, checkpoint = train_test_split(all_rows, test_size=.15,
                                       stratify=y, random_state=seed + 100)
    valid_logit, valid_features, info = fit_one(
        name, source_root, x, y, fit, checkpoint, valid_x,
        np.arange(len(valid_ids)), output / "models" / "validation_model",
        seed=seed + 100, epochs=2 if smoke else epochs, device=device)
    histories.append({"fold": "validation_model", **info})
    if not np.isfinite(logits).all() or not np.isfinite(features).all():
        raise ContractError("incomplete expert OOF")
    source_hash = source_digest(source)
    npz = output / f"{name}.npz"
    np.savez_compressed(npz, train_ids=ids, train_y=y, valid_ids=valid_ids,
                        valid_y=valid_y, train_inner_fold=fold,
                        expert_train_logit=logits, expert_valid_logit=valid_logit,
                        expert_train_features=features,
                        expert_valid_features=valid_features)
    manifest = {"name": name, "family": "bold" if name == "BolT" else "dfc",
                "source": str(source), "source_sha256": source_hash,
                "training_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "data_sha256": hashlib.sha256(npz.read_bytes()).hexdigest(),
                "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
                "outer_validation_used_for_score_model_selection": False,
                "outer_test_used": False, "smoke": smoke,
                "oof_folds": records, "validation_fit_ids": ids[fit].tolist(),
                "validation_checkpoint_ids": ids[checkpoint].tolist(),
                "validation_preprocess_fit_ids": ids[fit].tolist(),
                "architecture_adaptation": "author model; CC200/100-point project BOLD; STAGIN Gram zero-denominator clamp; controlled training, not exact paper reproduction",
                "training": histories}
    npz.with_suffix(".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"status": "PASS", "expert": name, "output": str(npz),
            "train_n": len(ids), "validation_n": len(valid_ids),
            "upstream_parameters": info["parameters_upstream"],
            "feature_dim": info["feature_dim"], "smoke": smoke}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--name", choices=["BolT", "STAGIN"], required=True)
    p.add_argument("--seed", type=int, default=20260928)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    print(json.dumps(train(args.dataset, args.source_root, args.output,
                           name=args.name, seed=args.seed, epochs=args.epochs,
                           smoke=args.smoke), indent=2))


if __name__ == "__main__":
    main()
