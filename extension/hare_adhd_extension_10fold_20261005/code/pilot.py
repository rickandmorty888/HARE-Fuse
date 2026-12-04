"""Frozen-HARE extension: one independent encoder per external expert.

Uses the original 805-person five-fold OOF manifest and frozen HARE outputs.
Each BolT/STAGIN fold checkpoint is loaded to extract fit/held/validation
features in the same coordinate system. Original V10 R2/.1, PLS4 four-block,
V6.2 residual16/bound.35/penalty1, and original D0 are reused. The old
baseline, expert weights, and source input archives are never overwritten.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from os import environ as _environ
_MANUSCRIPT_ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'base').is_dir() and (p / 'extension').is_dir())
_SOURCE_ROOT = _MANUSCRIPT_ROOT / 'base'
_WORK_ROOT = Path(_environ.get('HARE_WORK_DIR', _MANUSCRIPT_ROOT / 'runs')).resolve()
_DATA_ROOT = Path(_environ.get('HARE_DATA_DIR', _MANUSCRIPT_ROOT / 'data')).resolve()
_EXTENSION_ROOT = Path(_environ.get('HARE_EXTENSION_DIR', _MANUSCRIPT_ROOT / 'extension')).resolve()
from types import SimpleNamespace

import numpy as np
import torch
from scipy.special import expit
from sklearn.cross_decomposition import PLSCanonical
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

OLD=Path(str(_EXTENSION_ROOT / 'hare_frozen_extension_v1_fold0_20260928'))
STAGIN=Path(str(_EXTENSION_ROOT / 'hare_frozen_extension_stagin_v2_20260929'))
V3=Path(str(_EXTENSION_ROOT / 'hare_evidence_extension_v3_fold0_20260929/code'))
SOURCE=Path(str(_EXTENSION_ROOT / 'external_experts_v6_20260927'))
SNAP=Path(str(_WORK_ROOT / 'hare_scaling_20260926_060147/snapshot'))
sys.path[:0]=[str(V3),str(OLD/'code')]
from train_upstream_hare import load_original,paired
import legacy_train_candidate as legacy


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def metrics(y,p):
    return {'AUROC':float(roc_auc_score(y,p)),
            'AUPRC':float(average_precision_score(y,p)),
            'Brier':float(brier_score_loss(y,p)),
            'NLL':float(log_loss(y,p,labels=[0,1]))}


def bundle(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def pp(fit,held,valid):
    from sklearn.impute import SimpleImputer
    imputer=SimpleImputer(strategy="median",keep_empty_features=True).fit(fit)
    fit,held,valid=[imputer.transform(a) for a in (fit,held,valid)]
    s=StandardScaler().fit(fit)
    sf=s.transform(fit)
    p=PCA(n_components=64,svd_solver='randomized',random_state=8540).fit(sf)
    return tuple(np.asarray(p.transform(s.transform(a)),np.float32) for a in (fit,held,valid))


def external_features(name,fold,train_bold,valid_bold,reference):
    path=(OLD/'runs/BolT' if name=='BolT' else STAGIN/'runs/STAGIN')/'models'/f'oof_fold_{fold}'/'best.pt'
    payload=torch.load(path,map_location='cpu',weights_only=False)
    if payload['expert']!=name:raise RuntimeError('wrong expert checkpoint')
    model,forward,_,_,source=legacy.architecture(name,SOURCE,train_bold.shape[1])
    if payload['source_sha256']!=legacy.source_digest(source):raise RuntimeError('source pin drift')
    model.load_state_dict(payload['state_dict']);model=model.cuda().eval()
    b=8 if name=='BolT' else 3
    train_logit,train_feat,_=legacy.predict(forward,train_bold,np.arange(len(train_bold)),torch.device('cuda'),b)
    valid_logit,valid_feat,_=legacy.predict(forward,valid_bold,np.arange(len(valid_bold)),torch.device('cuda'),b)
    held=np.flatnonzero(reference['train_inner_fold']==fold)
    if np.max(np.abs(train_logit[held]-reference['expert_train_logit'][held]))>1e-3:
        raise RuntimeError('fold held predictions differ from pinned OOF cache')
    if np.max(np.abs(train_feat[held]-reference['expert_train_features'][held]))>1e-3:
        raise RuntimeError('fold held features differ from pinned OOF cache')
    del model,forward
    torch.cuda.empty_cache()
    return train_feat,valid_feat,{'path':str(path),'sha256':digest(path)}


def run(output,smoke=False,outer_fold=0,input_root=None):
    global OLD, STAGIN
    if outer_fold not in range(10):raise RuntimeError('outer fold must be 0..9')
    if input_root is not None:
        OLD=Path(input_root)
        STAGIN=Path(input_root)
    if output.exists():raise RuntimeError('refuse overwrite')
    if not torch.cuda.is_available():raise RuntimeError('GPU required')
    output.mkdir(parents=True)
    torch.set_num_threads(2)
    e,v10,residual,gate,sources=load_original(SNAP,smoke)
    data=bundle(OLD/'input/dataset.npz');base=bundle(OLD/'input/frozen_HARE.npz')
    if not all(np.array_equal(data[k],base[k]) for k in ('train_ids','train_y','valid_ids','valid_y','train_inner_fold')):
        raise RuntimeError('frozen HARE split mismatch')
    y=data['train_y'];vy=data['valid_y'];folds=data['train_inner_fold']
    if not 443<=len(y)<=446 or not 55<=len(vy)<=56 or set(folds)!={0,1,2,3,4}:raise RuntimeError('unexpected split')
    if base['baseline_hare_valid_member_logits'].shape!=(5,len(vy)):raise RuntimeError('committee shape')
    # Preserve old HARE scores exactly; no retraining of its experts/encoders/heads.
    btrain=np.asarray(base['baseline_hare_train_logit'],float)
    bvalid_members=np.asarray(base['baseline_hare_valid_member_logits'],float)
    pbase_valid=expit(bvalid_members).mean(0)
    results={'scope':f'ADHD200_outer{outer_fold}_development_only','test_used':False,
             'frozen_HARE':metrics(vy,pbase_valid),'experts':{},
             'input_sha256':{str(p):digest(p) for p in [OLD/'input/frozen_HARE.npz',OLD/'input/dataset.npz']},
             'original_source_hashes':sources,
             'protocol':{'folds':5,'outer_train':len(y),'development':len(vy),'representation':'V10_R2_K0.1_each_expert_independent_encoder16_projection8',
                         'PCA_fit_only':64,'PLS':4,'interaction_blocks':4,'residual_hidden':16,'bound':.35,
                         'correction_penalty':1.,'D0_draws':2000,'smoke':smoke,
                         'baseline':'frozen historical HARE OOF and five validation members'}}
    candidate_deltas={}
    for j,name in enumerate(('BolT','STAGIN')):
        path=(OLD/'runs/BolT/BolT.npz' if name=='BolT' else STAGIN/'runs/STAGIN/STAGIN.npz')
        ref=bundle(path)
        if not all(np.array_equal(data[k],ref[k]) for k in ('train_ids','train_y','valid_ids','valid_y','train_inner_fold')):
            raise RuntimeError(name+' subject/fold mismatch')
        out=np.full(len(y),np.nan);valid_d=[];records=[]
        for k in range(5):
            fit=np.flatnonzero(folds!=k);held=np.flatnonzero(folds==k)
            features,vfeatures,checkpoint=external_features(name,k,data['train_bold'],data['valid_bold'],ref)
            af,ah,av=pp(data['train_anchor'][fit],data['train_anchor'][held],data['valid_anchor'])
            ef,eh,ev=pp(features[fit],features[held],vfeatures)
            torch.manual_seed(8540+k+j*100)
            enc={'anchor':e.backbone.VectorEncoder(64,16,.1).to(e.DEVICE),
                 'expert':e.backbone.VectorEncoder(64,16,.1).to(e.DEVICE)}
            heads={q:v10['ProjectionHead'](16,8).to(e.DEVICE) for q in enc}
            proxy=SimpleNamespace(V54=SimpleNamespace(DEVICE=e.DEVICE,CONFIG={**e.CONFIG,'encoder_epochs':2 if smoke else 45},
                                                     family_values=lambda q,arrays:arrays[q]),
                                  FAMILIES=('anchor','expert'))
            hist=v10['joint_train'](proxy,{'anchor':af,'expert':ef},y[fit],enc,heads,'R2',.1,8540+k+j*100)
            def embed(q,x):
                with torch.no_grad():return enc[q](torch.as_tensor(x,dtype=torch.float32,device=e.DEVICE))['representation'].cpu().numpy()
            anchor=[embed('anchor',a) for a in (af,ah,av)]
            expert=[embed('expert',a) for a in (ef,eh,ev)]
            pls=PLSCanonical(n_components=4,scale=True,max_iter=2000,tol=1e-7).fit(anchor[0],expert[0])
            uf,uh,uv=[paired(pls,anchor[i],expert[i]) for i in range(3)]
            model,rhist=residual['train_residual'](uf,y[fit],btrain[fit],8540+1000*(k+1)+j,.35,1.)
            model.eval()
            with torch.no_grad():
                out[held]=model(torch.as_tensor(uh,dtype=torch.float32,device=e.DEVICE)).cpu().numpy()
                vd=model(torch.as_tensor(uv,dtype=torch.float32,device=e.DEVICE)).cpu().numpy()
            valid_d.append(vd)
            records.append({'fold':k,'fit_n':len(fit),'held_n':len(held),'upstream_checkpoint':checkpoint,
                            'encoder_epochs':len(hist),'encoder_last':hist[-1],
                            'residual_epochs':len(rhist),'residual_last':rhist[-1],
                            'trainable_encoder_params':sum(p.numel() for m in enc.values() for p in m.parameters()),
                            'trainable_residual_params':sum(p.numel() for p in model.parameters())})
            del features,vfeatures,enc,heads,model
            torch.cuda.empty_cache()
            print(name,'fold',k,'done',flush=True)
        if not np.isfinite(out).all():raise RuntimeError('incomplete OOF correction')
        g=gate['bootstrap_evidence'](y,btrain,out,8540+90000+j)
        lam=float(g['lambda_D0'])
        pvalid=expit(bvalid_members+lam*np.stack(valid_d)).mean(0)
        results['experts'][name]={'OOF_gate':g,'development':metrics(vy,pvalid),
                                  'development_ungated':metrics(vy,expit(bvalid_members+np.stack(valid_d)).mean(0)),
                                  'fold_records':records,'source_npz_sha256':digest(path),
                                  'oof_mean_abs_correction':float(np.mean(np.abs(out)))}
        candidate_deltas[name]=(out,np.stack(valid_d),lam)
        np.savez_compressed(output/(name+'_predictions.npz'),train_ids=data['train_ids'],oof_correction=out,
                            valid_ids=data['valid_ids'],valid_member_correction=np.stack(valid_d))
    joint_train=btrain+sum(v[0]*v[2] for v in candidate_deltas.values())
    joint_valid=expit(bvalid_members+sum(v[1]*v[2] for v in candidate_deltas.values())).mean(0)
    results['joint']={'train_oof':metrics(y,expit(joint_train)),
                      'development':metrics(vy,joint_valid),
                      'rule':'sum of independently OOF-evidenced corrections; no extra fit'}
    result=output/'RESULTS.json'
    result.write_text(json.dumps(results,indent=2),encoding='utf8')
    print('RESULT',json.dumps({'baseline':results['frozen_HARE'],
          'experts':{n:{'gate':v['OOF_gate']['lambda_D0'],'development':v['development']} for n,v in results['experts'].items()},
          'joint':results['joint']},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--smoke',action='store_true')
    p.add_argument('--outer-fold',type=int,default=0);p.add_argument('--input-root',type=Path)
    a=p.parse_args();run(a.output,a.smoke,a.outer_fold,a.input_root)
