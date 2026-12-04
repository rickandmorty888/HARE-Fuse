"""Matched isolated HARE adaptation. Never reuse full805 gates/weights.

Refits the original nine-expert bank, original V10 R2 training functions,
four-block PLS4/residual16 and original D0, within fit/checkpoint roles only.
Checkpoint81 model-local Platt and anchor selection are an explicit adaptation.
"""
import argparse
import hashlib
import itertools
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import torch
from scipy.special import expit, logit
from sklearn.cross_decomposition import PLSCanonical
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,log_loss,brier_score_loss
from sklearn.model_selection import StratifiedKFold,train_test_split
from torch import nn
from torch.utils.data import DataLoader,TensorDataset

from contracts import ContractError,ROLES,digest,read_json,write_json
from prepare_upstream import load_raw
from upstream_common import definitions,module

HERE=Path(__file__).resolve().parent


def load_original(snapshot,smoke):
    repo=Path(snapshot)/"repo"
    v54path=repo/"experiments/v5_4_1_validation_hpo"
    sys.path[:0]=[str(v54path),str(repo),str(repo/"scripts"),str(Path(snapshot)/"project_repro")]
    sys.modules["backbone"]=module("v3_v54_backbone",v54path/"backbone.py")
    engine=module("v3_original_v54",v54path/"engine.py")
    engine.CONFIG["encoder_epochs"]=2 if smoke else 45
    engine.CONFIG["embedding_dim"]=16
    v10path=repo/"experiments/v9_post_confirmatory_exploratory/run_v10_cross_view_representation.py"
    v10=definitions(v10path,{"ProjectionHead","joint_train"},
        dict(np=np,torch=torch,nn=nn,itertools=itertools,DataLoader=DataLoader,TensorDataset=TensorDataset))
    rpath=repo/"experiments/v6_2_shared_interaction_residual"
    rb=module("v3_old_residual",rpath/"backbone.py")
    rcfg=read_json(rpath/"config.json");rcfg["residual_epochs"]=2 if smoke else 100
    rcfg["residual_hidden_dim"]=16
    residual=definitions(rpath/"run_bound_regularization_audit.py",{"set_seed","train_residual"},
        dict(np=np,torch=torch,random=random,BACKBONE=rb,DEVICE=engine.DEVICE,CONFIG=rcfg))
    dpath=repo/"experiments/v9_post_confirmatory_exploratory/run_v9_d_dynamic_residual_scaling.py"
    gate=definitions(dpath,{"sigmoid","stratified_bootstrap","bootstrap_evidence"},
        dict(np=np,roc_auc_score=roc_auc_score,log_loss=log_loss,brier_score_loss=brier_score_loss,B_BOOT=20 if smoke else 2000))
    source_paths=[v54path/"engine.py",v54path/"backbone.py",v54path/"config.json",v10path,
                  rpath/"backbone.py",rpath/"run_bound_regularization_audit.py",rpath/"config.json",dpath]
    return engine,v10,residual,gate,{str(p):digest(p) for p in source_paths}


def paired(pls,a,b):
    ca,cb=pls.transform(a,b)
    x=np.column_stack([ca,cb,ca*cb,np.abs(ca-cb)]).astype(np.float32)
    if x.shape[1]!=16 or not np.isfinite(x).all():raise ContractError("baseline four-block PLS contract")
    return x


def train(root,smoke=False):
    root=Path(root);cfg=read_json(HERE/"protocol.json");launch=read_json(HERE/"launch_config.json")
    if not torch.cuda.is_available():raise ContractError("GPU allocation required")
    torch.set_num_threads(2)
    data,roles=load_raw(root)
    fit,cp=data["fit_rows"],data["checkpoint_rows"]
    if smoke:
        fit,_=train_test_split(fit,train_size=120,stratify=data["train_y"][fit],random_state=cfg["seed"])
        cp,_=train_test_split(cp,train_size=24,stratify=data["train_y"][cp],random_state=cfg["seed"])
    if np.any(np.r_[fit,cp]>=805):raise ContractError("label exposure outside train")
    y=data["train_y"][fit];cy=data["train_y"][cp]
    # Do not pass the other train labels to any upstream learner/preprocessor.
    small={k:data[k][fit] for k in ("fc","bold","smri")};small["y"]=y
    apply={k:data[k] for k in ("fc","bold","smri")}
    out=root/("smoke" if smoke else "upstream")/"HARE"
    out.mkdir(parents=True,exist_ok=False)
    e,v10,residual,gate,source_hashes=load_original(launch["snapshot"],smoke)
    wrapper=SimpleNamespace(V54=e,FAMILIES=e.FAMILIES)
    seed=cfg["seed"];allrows=np.arange(len(data["ids"]))
    npar=0;members=[];assignment=np.full(len(y),-1)
    for k,(tr,held) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(fit,y)):
        assignment[held]=k
        md=out/f"member_{k}";md.mkdir()
        allprob=np.empty((len(allrows),len(e.EXPERTS)),np.float32)
        for j,(name,family,modality,spec) in enumerate(e.EXPERTS):
            model=e.create_expert(**dict(spec,seed=seed+k*100+j))
            # Internal member hold labels belong to fit483, never the v3 evidence role.
            model.fit(small[modality],y,tr,held)
            allprob[:,j]=e.probability(model,apply[modality])
            joblib.dump(model,md/(name+".joblib"),compress=3)
            print(f"HARE member={k} expert={name} fitted",flush=True)
        raw=e.aggregate_family_scores(allprob)
        calibrators={f:LogisticRegression(C=1,max_iter=2000).fit(raw[f][cp,None],cy) for f in e.FAMILIES}
        calibrated={f:calibrators[f].decision_function(raw[f][:,None]) for f in e.FAMILIES}
        joblib.dump(calibrators,md/"calibrators.joblib")
        pre=e.fit_preprocessor(small,tr,seed+k)
        joblib.dump(pre,md/"preprocessor.joblib")
        train_arrays=e.transform(pre,small,tr)
        all_arrays=e.transform(pre,apply,allrows)
        models,heads={},{}
        for j,family in enumerate(e.FAMILIES):
            values=e.family_values(family,train_arrays)
            models[family]=e.make_encoder(family,values,seed+1000+k*100+j)
            heads[family]=v10["ProjectionHead"](16,8).to(e.DEVICE)
        hist=v10["joint_train"](wrapper,train_arrays,y[tr],models,heads,"R2",.1,seed+70000+k*100)
        write_json(md/"encoder_history.json",hist)
        reps={}
        for family,enc in models.items():
            reps[family]=e.encode(enc,e.family_values(family,all_arrays))
            npar+=sum(p.numel() for p in enc.parameters())+sum(p.numel() for p in heads[family].parameters())
            torch.save({"encoder":enc.state_dict(),"projection":heads[family].state_dict()},md/(family+"_encoder.pt"))
        members.append(dict(raw=raw,cal=calibrated,reps=reps,tr=tr,held=held))
        del models,heads,all_arrays,train_arrays,allprob
        torch.cuda.empty_cache()
    raw_cp={f:np.mean([m["raw"][f][cp] for m in members],axis=0) for f in e.FAMILIES}
    cal_cp={f:logit(np.clip(np.mean([expit(m["cal"][f][cp]) for m in members],axis=0),1e-8,1-1e-8)) for f in e.FAMILIES}
    anchor,trace=e.select_anchor({f:e.metrics(cy,z) for f,z in raw_cp.items()},{f:e.metrics(cy,z) for f,z in cal_cp.items()})
    write_json(out/"anchor_trace.json",trace)
    base_oof=np.empty(len(y))
    for m in members:base_oof[m["held"]]=m["cal"][anchor][fit[m["held"]]]
    corrected=np.column_stack([m["cal"][anchor] for m in members])
    gates={};histories={}
    for ai,aux in enumerate(f for f in e.FAMILIES if f!=anchor):
        oof=np.empty(len(y));deltas=[]
        for k,m in enumerate(members):
            tr,held=m["tr"],m["held"]
            aa,bb=m["reps"][anchor],m["reps"][aux]
            pls=PLSCanonical(n_components=4,scale=True,max_iter=2000,tol=1e-7).fit(aa[fit[tr]],bb[fit[tr]])
            u=paired(pls,aa,bb)
            head,hist=residual["train_residual"](u[fit[tr]],y[tr],base_oof[tr],seed+1000*(k+1),.35,1.)
            head.eval()
            with torch.no_grad():d=head(torch.as_tensor(u,dtype=torch.float32,device=e.DEVICE)).cpu().numpy()
            if not np.isfinite(d).all():raise ContractError("nonfinite HARE residual")
            oof[held]=d[fit[held]];deltas.append(d)
            npar+=sum(p.numel() for p in head.parameters())
            md=out/f"member_{k}"
            joblib.dump(pls,md/(aux+"_pls.joblib"))
            torch.save(head.state_dict(),md/(aux+"_residual.pt"))
            write_json(md/(aux+"_residual_history.json"),hist)
            histories[f"{aux}/{k}"]={"epochs":len(hist),"last_loss":hist[-1]["loss"],"stop_rule":"original_fixed_epochs_not_certified_converged"}
        g=gate["bootstrap_evidence"](y,base_oof,oof,seed+90000+ai)
        gates[aux]=g;corrected+=g["lambda_D0"]*np.column_stack(deltas)
    np.savez_compressed(out/"predictions.npz",ids=data["ids"],member_logits=corrected,features=data["fc"])
    ckhash={str(p.relative_to(out)):digest(p) for p in sorted(out.rglob("*.pt"))}
    ckhash.update({str(p.relative_to(out)):digest(p) for p in sorted(out.rglob("*.joblib"))})
    write_json(out/"checkpoint_manifest.json",ckhash)
    source_hash=hashlib.sha256(str(sorted(source_hashes.items())).encode()).hexdigest()
    lineage={"coordinate_ids":{r:"canonical_static_FC_CC200" for r in ROLES},
        "fit_ids":data["ids"][fit].tolist(),"checkpoint_ids":data["ids"][cp].tolist(),
        "calibration_ids":data["ids"][cp].tolist(),"selection_ids":data["ids"][np.r_[fit,cp]].tolist(),
        "preprocess_ids":data["ids"][fit].tolist(),"parameters":int(npar),
        "parameter_count_scope":"neural_encoders_projection_heads_residuals_only; classical bank separately 45 fitted estimators",
        "classical_bank_estimators":45,"feature_semantics":"canonical raw static FC, NOT old encoder features",
        "checkpoint_sha256":digest(out/"checkpoint_manifest.json"),"source_sha256":source_hash}
    result={"smoke":smoke,"expert":"HARE","upstream":lineage,"anchor":anchor,"gates":gates,
            "recipe":launch["baseline_recipe"],"source_hashes":source_hashes,
            "prediction_sha256":digest(out/"predictions.npz"),"development_labels_used":False,
            "scale_evidence_labels_used":False,"raw_sha256":digest(root/"input/raw.npz"),"residual_histories":histories}
    write_json(out/"SUCCESS.json",result)
    print("ISOLATED_HARE_SUCCESS",anchor,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--smoke",action="store_true")
    a=p.parse_args();train(a.root,a.smoke)
