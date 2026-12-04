"""Trainable representation adapter; labels accepted only for fit/checkpoint roles."""
from __future__ import annotations

import copy
import warnings

import numpy as np
import torch
from sklearn.cross_decomposition import PLSCanonical
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from contracts import BRANCHES, ContractError


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


class Encoders(nn.Module):
    def __init__(self, dims, cfg):
        super().__init__()
        h, q = cfg["encoder_dim"], cfg["projection_dim"]
        self.enc = nn.ModuleDict({b: nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h),
            nn.GELU(), nn.Linear(h, h), nn.LayerNorm(h)) for b, d in dims.items()})
        self.pred = nn.ModuleDict({b: nn.Linear(h, 1) for b in dims})
        self.proj = nn.ModuleDict({b: nn.Linear(h, q, bias=False) for b in dims})

    def forward(self, x):
        h = {b: self.enc[b](x[b]) for b in x}
        return (h, {b: self.pred[b](v).squeeze(1) for b, v in h.items()},
                {b: F.normalize(self.proj[b](v), dim=1) for b, v in h.items()})


def representation_loss(output, y, cfg):
    _, logits, q = output
    bce = torch.stack([F.binary_cross_entropy_with_logits(z, y) for z in logits.values()]).mean()
    aux = [b for b in logits if b != "HARE"]
    align = torch.stack([(1 - (q["HARE"] * q[b]).sum(1)).mean() for b in aux]).mean()
    proto = y.new_tensor(0.)
    if torch.unique(y).numel() == 2:
        terms = []
        for label in (0, 1):
            mask = y == label
            a = F.normalize(q["HARE"][mask].mean(0), dim=0)
            terms.extend([1 - (a * F.normalize(q[b][mask].mean(0), dim=0)).sum() for b in aux])
        proto = torch.stack(terms).mean()
    total = bce + cfg["alignment_weight"] * align + cfg["prototype_weight"] * proto
    return total, {"bce": float(bce.detach()), "alignment": float(align.detach()),
                   "prototype": float(proto.detach())}


class Residual(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, h = 4 * cfg["pls_rank"], cfg["residual_hidden"]
        self.bound = cfg["bound"]
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h), nn.GELU(),
                                 nn.Dropout(.1), nn.Linear(h, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.bound * torch.tanh(self.net(x).squeeze(1) / self.bound)


def committee_bce(member_logits, delta, y):
    z = member_logits + delta[:, None]
    logp = torch.logsumexp(F.logsigmoid(z), dim=1) - np.log(z.shape[1])
    logq = torch.logsumexp(F.logsigmoid(-z), dim=1) - np.log(z.shape[1])
    return -(y * logp + (1-y) * logq).mean()


def train_loop(model, n, loss_batch, evaluate, cfg, *, zero_candidate=False):
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    rng = np.random.default_rng(cfg["seed"])
    model.eval()
    best = float("inf")
    best_epoch, state, history = 0, None, []
    if zero_candidate:
        with torch.no_grad():
            best, details = evaluate()
        state = copy.deepcopy(model.state_dict())
        history.append({"epoch": 0, "checkpoint_objective": best, **details})
    for epoch in range(1, cfg["max_epochs"]+1):
        model.train()
        totals, components, sizes = [], [], []
        for batch in np.array_split(rng.permutation(n), int(np.ceil(n / cfg["batch_size"]))):
            opt.zero_grad()
            loss, detail = loss_batch(batch)
            if not torch.isfinite(loss):
                raise ContractError("nonfinite training loss")
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 5.)
            if not torch.isfinite(norm):
                raise ContractError("nonfinite gradient")
            opt.step()
            totals.append(float(loss.detach()))
            components.append(detail)
            sizes.append(len(batch))
        model.eval()
        with torch.no_grad():
            score, details = evaluate()
        if not np.isfinite(score):
            raise ContractError("nonfinite checkpoint objective")
        row = {"epoch": epoch, "fit_objective": float(np.average(totals, weights=sizes)),
               "checkpoint_objective": score, **details}
        for key in components[0]:
            row[f"fit_{key}"] = float(np.average([v[key] for v in components], weights=sizes))
        history.append(row)
        if score < best - cfg["min_delta"]:
            best, best_epoch, state = score, epoch, copy.deepcopy(model.state_dict())
        if epoch >= cfg["min_epochs"] and epoch - best_epoch >= cfg["patience"]:
            break
    if state is None:
        raise ContractError("no finite checkpoint")
    model.load_state_dict(state)
    model.eval()
    return {"best_epoch": best_epoch, "stopped_epoch": epoch,
            "stop_reason": "cap_not_convergence" if epoch == cfg["max_epochs"] else "patience",
            "best_checkpoint_objective": best, "history": history}


def fit_adapter(fit, checkpoint, cfg):
    """No scale/evidence/development arrays or labels are accepted here."""
    torch.manual_seed(cfg["seed"])
    torch.use_deterministic_algorithms(True)
    pre, xf, xc = {}, {}, {}
    for b in BRANCHES:
        a, c = fit[f"features_{b}"], checkpoint[f"features_{b}"]
        scaler = StandardScaler().fit(a)
        a = scaler.transform(a)
        if np.count_nonzero(np.var(a,axis=0)>1e-12) < cfg["pls_rank"]:
            raise ContractError(f"{b}: insufficient variable-feature rank before PCA")
        pca = PCA(n_components=min(cfg["pca_dim"], a.shape[1], len(a)-1),
                  svd_solver="full").fit(a)
        rank = int(np.sum(pca.explained_variance_ > max(pca.explained_variance_[0] * 1e-10, 1e-12)))
        if rank < cfg["pls_rank"]:
            raise ContractError(f"{b}: insufficient PCA numerical rank")
        pre[b] = (scaler, pca, rank)
        xf[b] = torch.as_tensor(pca.transform(a)[:, :rank], dtype=torch.float32)
        xc[b] = torch.as_tensor(pca.transform(scaler.transform(c))[:, :rank], dtype=torch.float32)
    enc = Encoders({b: x.shape[1] for b, x in xf.items()}, cfg)
    if parameter_count(enc) > cfg["encoder_parameter_cap"]:
        raise ContractError("encoder parameter cap exceeded")
    yf, yc = [torch.as_tensor(r["y"], dtype=torch.float32) for r in (fit, checkpoint)]

    def enc_loss(batch):
        return representation_loss(enc({b: v[batch] for b, v in xf.items()}), yf[batch], cfg)

    def enc_eval():
        _, detail = representation_loss(enc(xc), yc, cfg)
        return detail["bce"], {"checkpoint_"+k: v for k, v in detail.items()}

    history = {"stage1": train_loop(enc, len(yf), enc_loss, enc_eval, cfg)}
    with torch.no_grad():
        hf = {b: v.numpy() for b, v in enc(xf)[0].items()}
        hc = {b: v.numpy() for b, v in enc(xc)[0].items()}
    heads, pairs = {}, {}
    for b in cfg["experts"]:
        sa, sb = StandardScaler().fit(hf["HARE"]), StandardScaler().fit(hf[b])
        a, x = sa.transform(hf["HARE"]), sb.transform(hf[b])
        ranks = [int(np.linalg.matrix_rank(v)) for v in (a, x)]
        if min(ranks) < cfg["pls_rank"]:
            raise ContractError(f"{b}: encoder representation rank too low")
        pls = PLSCanonical(n_components=cfg["pls_rank"], scale=False, max_iter=1000)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            pls.fit(a, x)
        pairs[b] = (sa, sb, pls)
        uf = torch.as_tensor(pair_features(pairs[b], hf["HARE"], hf[b]))
        uc = torch.as_tensor(pair_features(pairs[b], hc["HARE"], hc[b]))
        mf = torch.as_tensor(fit["member_logits"], dtype=torch.float32)
        mc = torch.as_tensor(checkpoint["member_logits"], dtype=torch.float32)
        head = Residual(cfg)
        if parameter_count(head) > cfg["residual_parameter_cap_per_expert"]:
            raise ContractError("residual parameter cap exceeded")
        if not torch.equal(head(uf[:2]), torch.zeros(2)):
            raise ContractError("nonzero initial residual")

        def objective(u, m, y):
            d = head(u)
            bce = committee_bce(m, d, y)
            penalty = d.square().mean()
            return bce + cfg["correction_penalty"] * penalty, {"bce": float(bce.detach()), "penalty": float(penalty.detach())}

        def head_loss(batch):
            return objective(uf[batch], mf[batch], yf[batch])

        def head_eval():
            value, detail = objective(uc, mc, yc)
            return float(value), {"checkpoint_"+k: v for k, v in detail.items()}

        history[b] = train_loop(head, len(yf), head_loss, head_eval, cfg, zero_candidate=True)
        history[b]["representation_ranks"] = ranks
        heads[b] = head
    total = parameter_count(enc) + sum(parameter_count(h) for h in heads.values()) + len(heads)
    if total > cfg["total_supervised_parameter_cap"]:
        raise ContractError("total parameter cap exceeded")
    counts = {"encoder": parameter_count(enc), "heads": {b: parameter_count(h) for b,h in heads.items()},
              "primary_scales": len(heads), "total_primary": total,
              "PCA_PLS_are_fit_transforms_not_in_supervised_count": True}
    transforms = [item for triple in pre.values() for item in triple[:2]]
    transforms += [item for triple in pairs.values() for item in triple]
    counts["fitted_transform_array_scalars_NOT_degrees_of_freedom"] = sum(
        int(value.size) for transform in transforms for value in vars(transform).values()
        if isinstance(value,np.ndarray))
    counts["actual_PCA_ranks"] = {b:rank for b,(_,_,rank) in pre.items()}
    return {"enc": enc, "pre": pre, "pairs": pairs, "heads": heads,
            "history": history, "counts": counts}


def pair_features(pair, a, b):
    sa, sb, pls = pair
    ca, cb = pls.transform(sa.transform(a), sb.transform(b))
    u = np.column_stack([ca, cb, ca*cb, np.abs(ca-cb)]).astype(np.float32)
    if not np.isfinite(u).all():
        raise ContractError("nonfinite PLS interaction")
    return u


def predict_adapter(model, data, experts):
    x = {b: torch.as_tensor(p.transform(s.transform(data[f"features_{b}"]))[:, :rank], dtype=torch.float32)
         for b, (s,p,rank) in model["pre"].items()}
    with torch.no_grad():
        h = {b: v.numpy() for b,v in model["enc"](x)[0].items()}
        return np.column_stack([model["heads"][b](torch.as_tensor(
            pair_features(model["pairs"][b], h["HARE"], h[b]))).numpy() for b in experts])
