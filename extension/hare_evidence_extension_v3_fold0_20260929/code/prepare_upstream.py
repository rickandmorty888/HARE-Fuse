"""Export fixed roles and input-only arrays, separating development labels."""
import argparse
from pathlib import Path

import numpy as np

from contracts import ContractError, digest, read_json, write_json
from make_roles import make_roles

HERE=Path(__file__).resolve().parent


def prepare(root):
    root=Path(root)
    launch=read_json(HERE/"launch_config.json")
    old=Path(launch["legacy_input"])
    dest=root/"input"
    dest.mkdir(parents=True,exist_ok=False)
    roles=make_roles(old/"frozen_HARE.npz",dest/"roles.json")
    dm=read_json(old/"dataset.json")
    if dm.get("output_sha256")!=digest(old/"dataset.npz") or dm.get("outer_test_data_exported") is not False:
        raise ContractError("legacy raw dataset hash/outer-test contract")
    with np.load(old/"dataset.npz",allow_pickle=False) as d:
        tid=d["train_ids"].astype(str);vid=d["valid_ids"].astype(str)
        if tid.tolist()!=roles["canonical_train_ids"] or vid.tolist()!=roles["canonical_development_ids"]:
            raise ContractError("dataset and canonical split order differ")
        sid=np.r_[tid,vid]
        arrays={"ids":sid,"train_y":d["train_y"]}
        for key in ("bold","fc"):
            arrays[key]=np.concatenate([d["train_"+key],d["valid_"+key]]).astype(np.float32)
        np.savez_compressed(dest/"development_labels.npz",ids=vid,y=d["valid_y"])
    # Read raw sMRI storage and export only whitelisted train/dev IDs. Never
    # read sMRI labels or produce predictions for the excluded outer-test IDs.
    smri=Path(launch["snapshot"])/"project_repro/experiments_unified_framework_v2/derived/abide_smri_features.npz"
    with np.load(smri,allow_pickle=True) as s:
        source_ids=np.array([str(v).strip().split('.')[0].zfill(7) for v in s["subject_id"]])
        if len(set(source_ids))!=len(source_ids):raise ContractError("duplicate sMRI IDs")
        lookup={v:i for i,v in enumerate(source_ids)}
        arrays["smri"]=np.asarray(s["X_smri"][[lookup[v] for v in sid]],np.float32)
    for role,values in roles["roles"].items():
        lookup={v:i for i,v in enumerate(sid)}
        arrays[role+"_rows"]=np.array([lookup[v] for v in values])
    arrays["development_rows"]=np.arange(len(tid),len(sid))
    np.savez_compressed(dest/"raw.npz",**arrays)
    meta={"raw_sha256":digest(dest/"raw.npz"),"roles_sha256":digest(dest/"roles.json"),
          "source_sha256":{"dataset":digest(old/"dataset.npz"),"smri":digest(smri)},
          "outer_test_exported":False,"development_labels_separate":True,
          "shapes":{k:list(v.shape) for k,v in arrays.items()}}
    write_json(dest/"raw.json",meta)
    return meta


def load_raw(root):
    root=Path(root)
    meta=read_json(root/"input/raw.json")
    if digest(root/"input/raw.npz")!=meta["raw_sha256"] or digest(root/"input/roles.json")!=meta["roles_sha256"]:
        raise ContractError("raw/role input tampered")
    with np.load(root/"input/raw.npz",allow_pickle=False) as f:
        data={k:f[k] for k in f.files}
    return data,read_json(root/"input/roles.json")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True)
    print(prepare(p.parse_args().root))
