"""Create pre-upstream-fit subject roles from the canonical old baseline bundle.

Does not construct a qualified feature packet or read/export test data.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from contracts import ContractError, canonical_roles, digest, ids, labels, read_json, write_json


def make_roles(baseline, output):
    baseline,output=Path(baseline),Path(output)
    cfg=read_json(Path(__file__).with_name("protocol.json"))
    old=read_json(baseline.with_suffix(".json"))
    if old.get("data_sha256")!=digest(baseline) or old.get("outer_test_used") is not False:
        raise ContractError("old baseline provenance/hash mismatch")
    if output.exists():
        raise ContractError("role output exists")
    with np.load(baseline,allow_pickle=False) as d:
        sid=ids(d["train_ids"],"train")
        y=labels(d["train_y"],len(sid))
        dev=ids(d["valid_ids"],"development")
    if (len(sid),len(dev))!=(805,101) or set(sid)&set(dev):
        raise ContractError("expected canonical disjoint 805/101")
    value={"schema":"hare_v3_upstream_role_request","status":"NEEDS_UPSTREAM_FIT_OR_AUDITED_EXPORT",
           "protocol_sha256":digest(Path(__file__).with_name("protocol.json")),
           "split_source_sha256":digest(baseline),"canonical_train_ids":sid.tolist(),
           "canonical_development_ids":dev.tolist(),
           "roles":{r:v.tolist() for r,v in canonical_roles(sid,y,cfg).items()},
           "outer_test_exported":False,
           "warning":"Existing full805 HARE/gates do NOT qualify as isolated on these new roles."}
    write_json(output,value)
    return value


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    make_roles(a.baseline,a.output)
    print("Roles saved; no model fitted; no qualified packet created")
