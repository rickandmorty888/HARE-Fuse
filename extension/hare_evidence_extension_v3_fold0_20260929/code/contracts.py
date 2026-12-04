"""No legacy OOF re-labelling: packets must declare upstream exposure/coordinates."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROLES = ("fit", "checkpoint", "scale", "evidence", "development")
BRANCHES = ("HARE", "BolT", "STAGIN")


class ContractError(ValueError):
    pass


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def ids(value, name):
    a = np.asarray(value)
    if a.ndim != 1 or a.dtype.kind not in "US" or not len(a):
        raise ContractError(f"{name}: nonempty string vector required")
    a = a.astype(str)
    if len(set(a)) != len(a) or any(not s.strip() for s in a):
        raise ContractError(f"{name}: duplicate/empty ID")
    return a


def is_sha256(value):
    return isinstance(value, str) and len(value)==64 and all(c in "0123456789abcdef" for c in value.lower())


def canonical_roles(sid, y, config):
    rest, ev = train_test_split(np.arange(len(sid)), test_size=config["role_sizes"]["evidence"],
                                stratify=y, random_state=config["seed"])
    rest, scale = train_test_split(rest, test_size=config["role_sizes"]["scale"],
                                   stratify=y[rest], random_state=config["seed"]+1)
    fit, cp = train_test_split(rest, test_size=config["role_sizes"]["checkpoint"],
                              stratify=y[rest], random_state=config["seed"]+2)
    return {r: sid[np.sort(v)] for r,v in (("fit",fit),("checkpoint",cp),("scale",scale),("evidence",ev))}


def labels(value, n):
    a = np.asarray(value)
    if a.shape != (n,) or not np.isfinite(a).all() or not np.isin(a, [0, 1]).all():
        raise ContractError("invalid exact binary labels")
    if min(np.bincount(a.astype(int), minlength=2)) < 2:
        raise ContractError("each role requires at least two subjects per class")
    return a.astype(int)


def load_packet(path, config, *, allow_retrospective=False, synthetic=False):
    path = Path(path)
    meta = read_json(path.with_suffix(".json"))
    if meta.get("schema") != "hare_extension_role_packet_v1":
        raise ContractError("not a role packet; legacy stitched OOF cannot be used")
    if meta.get("npz_sha256") != digest(path):
        raise ContractError("packet hash mismatch")
    mode = meta.get("qualification")
    if mode not in {"isolated_development", "retrospective_development"}:
        raise ContractError("missing input qualification")
    if mode == "retrospective_development" and not allow_retrospective:
        raise ContractError("retrospective input requires explicit acknowledgement")
    if meta.get("outer_test_exported") is not False:
        raise ContractError("outer test must not be exported")
    expected = {f"{r}_{v}" for r in ROLES for v in ("ids", "member_logits")}
    expected |= {f"{r}_features_{b}" for r in ROLES for b in BRANCHES}
    expected |= {f"{r}_expert_logits" for r in ROLES}
    expected |= {f"{r}_y" for r in ROLES if r != "development"}
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != expected:
            raise ContractError(f"packet keys missing/extra: {sorted(set(archive.files) ^ expected)}")
        data = {k: archive[k] for k in archive.files}
    role_ids, seen, dims = {}, set(), {}
    committee_n = None
    for role in ROLES:
        sid = ids(data[f"{role}_ids"], role)
        if seen & set(sid):
            raise ContractError("cross-role subject overlap")
        seen |= set(sid)
        role_ids[role] = set(sid)
        n = len(sid)
        if not synthetic:
            target = config["development_n"] if role == "development" else config["role_sizes"][role]
            if n != target:
                raise ContractError(f"{role}: expected {target}, got {n}")
        if role != "development":
            data[f"{role}_y"] = labels(data[f"{role}_y"], n)
        member = np.asarray(data[f"{role}_member_logits"], float)
        if member.ndim != 2 or member.shape[0] != n or member.shape[1] < 1 or not np.isfinite(member).all():
            raise ContractError("member_logits must be finite N x K")
        if committee_n is None:
            committee_n = member.shape[1]
        if member.shape[1] != committee_n:
            raise ContractError("committee semantics differ across roles")
        expert = data[f"{role}_expert_logits"]
        if expert.shape != (n, 2) or not np.isfinite(expert).all():
            raise ContractError("expert_logits must be finite N x 2 in BolT/STAGIN order")
        for branch in BRANCHES:
            feat = data[f"{role}_features_{branch}"]
            if feat.ndim != 2 or feat.shape[0] != n or feat.shape[1] < config["pls_rank"] or not np.isfinite(feat).all():
                raise ContractError(f"{role}/{branch}: invalid features")
            if branch in dims and dims[branch] != feat.shape[1]:
                raise ContractError("feature dimension drift")
            dims[branch] = feat.shape[1]
    if not synthetic and committee_n != 5:
        raise ContractError("five-member HARE committee required in all roles")
    if meta.get("expert_order") != config["experts"]:
        raise ContractError("expert order mismatch")
    canonical = ids(meta.get("canonical_train_ids", []), "canonical train")
    canonical_dev = ids(meta.get("canonical_development_ids", []), "canonical development")
    if set(canonical) != seen - role_ids["development"]:
        raise ContractError("canonical train805 partition mismatch")
    if not np.array_equal(canonical_dev, data["development_ids"]):
        raise ContractError("canonical development IDs mismatch")
    if not synthetic:
        lookup = {s: yy for r in ROLES[:-1] for s, yy in zip(data[r+"_ids"],data[r+"_y"])}
        expected_roles = canonical_roles(canonical,np.array([lookup[s] for s in canonical]),config)
        for role, expected_ids in expected_roles.items():
            if not np.array_equal(expected_ids,data[role+"_ids"]):
                raise ContractError("role assignment/order differs from fixed canonical seed")
    if not is_sha256(meta.get("split_source_sha256")):
        raise ContractError("canonical split source hash required")
    forbidden = role_ids["scale"] | role_ids["evidence"] | role_ids["development"]
    for branch in BRANCHES:
        lineage = meta.get("upstream", {}).get(branch, {})
        coordinates = lineage.get("coordinate_ids", {})
        if set(coordinates) != set(ROLES) or len(set(coordinates.values())) != 1 or not all(coordinates.values()):
            raise ContractError(f"{branch}: mixed/unknown feature coordinate systems")
        for field in ("fit_ids", "checkpoint_ids", "calibration_ids", "selection_ids", "preprocess_ids"):
            if field not in lineage or not isinstance(lineage[field], list):
                raise ContractError(f"{branch}: missing exhaustive {field}")
            exposure = set(lineage[field])
            if not exposure <= seen - role_ids["development"]:
                raise ContractError(f"{branch}: external/unknown label or preprocessing exposure")
            if mode == "isolated_development" and exposure & forbidden:
                raise ContractError(f"{branch}: upstream {field} contaminated held roles")
        if not lineage["fit_ids"] or not lineage.get("feature_semantics"):
            raise ContractError("upstream fit IDs / feature semantics required")
        if not isinstance(lineage.get("parameters"), int) or lineage["parameters"] < 0:
            raise ContractError("actual frozen upstream parameter count required")
        if not is_sha256(lineage.get("checkpoint_sha256")) or not is_sha256(lineage.get("source_sha256")):
            raise ContractError("upstream model and source hash required")
    return data, meta
