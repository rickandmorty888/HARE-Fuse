"""Replay original extension source with save-only instrumentation.

Upstream checkpoints are reused, not retrained. Every downstream correction
must match the historical cache before the exported chain can be used.
"""
import argparse,json,sys,shutil,hashlib
from pathlib import Path

from os import environ as _environ
_MANUSCRIPT_ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'base').is_dir() and (p / 'extension').is_dir())
_SOURCE_ROOT = _MANUSCRIPT_ROOT / 'base'
_WORK_ROOT = Path(_environ.get('HARE_WORK_DIR', _MANUSCRIPT_ROOT / 'runs')).resolve()
_DATA_ROOT = Path(_environ.get('HARE_DATA_DIR', _MANUSCRIPT_ROOT / 'data')).resolve()
_EXTENSION_ROOT = Path(_environ.get('HARE_EXTENSION_DIR', _MANUSCRIPT_ROOT / 'extension')).resolve()
import joblib,numpy as np,torch
from scipy.special import expit
from threadpoolctl import threadpool_limits

ROOT=Path(str(_EXTENSION_ROOT / 'hare_mar_frozen11_v1_20261009'))
B=Path(str(_EXTENSION_ROOT))
EXPERTS=('BolT','STAGIN','ASD_DiagNet')

def paths(ds,k):
    if ds=='ABIDE':
        previous=B/'hare_expert_encoder_v4_10fold_20260930'
        inp=B/'hare_frozen_extension_v1_fold0_20260928/input' if k==0 else previous/f'fold_{k}/input'
        old=B/'hare_expert_encoder_v4_fold0_20260930/full' if k==0 else previous/f'fold_{k}/full'
        sfc=B/'hare_sfc_extension_v5_10fold_20261001'
        result=(B/'hare_sfc_extension_v5_repair_20261002' if k in (3,7) else sfc)/f'fold_{k}'
        return previous,inp,old,sfc/f'fold_{k}',result,previous/'code/pilot.py',B/'hare_sfc_extension_v5_repair_20261002/code/sfc_extension.py'
    previous=B/('hare_adhd_expert_extension_fold0_20261002' if k==0 else 'hare_adhd_extension_10fold_20261005')
    return previous,previous/f'fold_{k}/input',previous/f'fold_{k}/full',previous/f'sfc/fold_{k}',previous/f'sfc/fold_{k}',previous/'code/pilot.py',previous/'code/sfc_extension.py'

def load_ns(source,name,changes=()):
    text=source.read_text()
    for old,new in changes:
        if text.count(old)!=1:raise RuntimeError('instrumentation source mismatch '+old[:80])
        text=text.replace(old,new)
    ns={'__name__':name,'__file__':str(source)}
    exec(compile(text,str(source)+'[save-only]','exec'),ns)
    return ns

def verified_copy(src,dst):
    hashes={str(p.relative_to(src)):hashlib.sha256(p.read_bytes()).hexdigest() for p in src.rglob('*') if p.is_file()}
    shutil.copytree(src,dst)
    for rel,h in hashes.items():
        if hashlib.sha256((dst/rel).read_bytes()).hexdigest()!=h:raise RuntimeError('reuse copy hash mismatch')
    return hashes

def export(ds,k,reuse_root=None):
    previous,inp,old,sfc_ck,sfc_result,pilot_source,sfc_source=paths(ds,k)
    output=ROOT/'chain'/ds/f'fold_{k}'
    reuse=Path(reuse_root)/'chain'/ds/f'fold_{k}' if reuse_root and k==0 else None
    if reuse and (reuse/'SUCCESS.json').exists():
        record=json.loads((reuse/'SUCCESS.json').read_text())
        if record['status']!='PASS' or record['dataset']!=ds or record['fold']!=k:raise RuntimeError('invalid reused chain')
        for p,h in record['sources'].items():
            if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h:raise RuntimeError('reused source drift')
        hashes=verified_copy(reuse,output)
        (output/'REUSED_CHAIN.json').write_text(json.dumps({'source':str(reuse),'files':hashes},indent=2))
        print('REUSED_VERIFIED_CHAIN',ds,k,flush=True);return
    output.mkdir(parents=True,exist_ok=False)
    transforms=[]
    def capture_pp(values):
        transforms.append({q:values[q] for q in ('imputer','s','p') if q in values})
    def save(values,kind):
        member=int(values['k']);name=values['name'] if kind=='pilot' else 'ASD_DiagNet'
        dst=output/'exports'/name/f'member_{member}';dst.mkdir(parents=True,exist_ok=False)
        if len(transforms)<2:raise RuntimeError('preprocessor capture failed')
        for q,t in zip(('anchor','expert'),transforms[-2:]):joblib.dump(t,dst/(q+'_pre.joblib'))
        enc=values['enc'];head=values['model'] if kind=='pilot' else values['head']
        if any(m.training for m in enc.values()):raise RuntimeError('original encoder not deterministic eval mode')
        torch.save({'encoders':{q:m.state_dict() for q,m in enc.items()},'residual':head.state_dict()},dst/'chain.pt')
        joblib.dump(values['pls'],dst/'pls.joblib')
        ah=values['anchor'] if kind=='pilot' else values['ar']
        eh=values['expert'] if kind=='pilot' else values['er']
        fit,held=values['fit'],values['held']
        n=len(values['y']);ha=np.empty((n,16),np.float32);he=ha.copy()
        ha[fit],ha[held]=ah[0],ah[1];he[fit],he[held]=eh[0],eh[1]
        np.savez_compressed(dst/'latents.npz',train_anchor=ha,train_expert=he,valid_anchor=ah[2],valid_expert=eh[2])
        np.savez_compressed(dst/'features.npz',train=values['features'],valid=values['vfeatures'])
        checkpoint=values['checkpoint'] if kind=='pilot' else values['reused']
        (dst/'UPSTREAM.json').write_text(json.dumps(checkpoint,indent=2))
        # Re-encode from the persisted preprocessing contract, including ADHD
        # median imputation, and verify deterministic inference before exporting.
        raw_anchor=values['data'].get('train_anchor',values['data']['train_fc'])
        for q,raw,expected in [('anchor',raw_anchor,ha),('expert',values['features'],he)]:
            t=joblib.load(dst/(q+'_pre.joblib'))
            raw=t['imputer'].transform(raw) if 'imputer' in t else raw
            xx=np.asarray(t['p'].transform(t['s'].transform(raw)),np.float32)
            with torch.no_grad(): actual=enc[q](torch.as_tensor(xx,device=next(enc[q].parameters()).device))['representation'].cpu().numpy()
            if np.max(abs(actual-expected))>1e-5:raise RuntimeError('persisted preprocessor inference mismatch '+q)
        (dst/'IDS.json').write_text(json.dumps({'fit':values['data']['train_ids'][fit].tolist(),'held':values['data']['train_ids'][held].tolist()}))
    ppold="    return tuple(np.asarray(p.transform(s.transform(a)),np.float32) for a in (fit,held,valid))"
    ppnew="    capture_pp(locals())\n"+ppold
    before="            del features,vfeatures,enc,heads,model"
    ns=load_ns(pilot_source,'mar_chain_pilot',[(ppold,ppnew),(before,"            save(locals(),'pilot')\n"+before)])
    ns.update(capture_pp=capture_pp,save=save)
    # Original modules contain train-only seed contracts. Keep their algorithms.
    if reuse and (reuse/'two/RESULTS.json').exists():
        copies={'two':verified_copy(reuse/'two',output/'two')}
        for n in EXPERTS[:2]:copies[n]=verified_copy(reuse/'exports'/n,output/'exports'/n)
        (output/'REUSED_TWO.json').write_text(json.dumps({'source':str(reuse),'files':copies},indent=2))
    else:
        with threadpool_limits(limits=4 if ds=='ABIDE' else 2):
            if ds=='ABIDE' and k==0:ns['run'](output/'two',False,k,None)
            else:ns['run'](output/'two',False,k,inp.parent)
    import types
    fusion=types.ModuleType('pilot');fusion.__dict__.update(ns);sys.modules['pilot']=fusion
    text=sfc_source.read_text()
    # ASD checkpoint restoration skips expert training but leaves downstream seeds intact.
    text=text.replace("inputs = OLD_INPUT if outer == 0 else PREVIOUS / f'fold_{outer}' / 'input'","inputs = MAR_INPUT")
    text=text.replace("inputs = PREVIOUS / f'fold_{outer}' / 'input'","inputs = MAR_INPUT")
    text=text.replace("previous = OLD_RESULT if outer == 0 else PREVIOUS / f'fold_{outer}' / 'full'","previous = MAR_PREVIOUS")
    text=text.replace("previous = PREVIOUS / f'fold_{outer}' / 'full'","previous = MAR_PREVIOUS")
    # Use historic two-expert cache for its independent replay check.
    mark='        del features,vfeatures,enc,heads,head'
    if text.count(mark)!=1:raise RuntimeError('sFC instrumentation drift')
    text=text.replace(mark,"        save(locals(),'sfc')\n"+mark)
    sys.path.insert(0,str(sfc_source.parent))
    sn={'__name__':'mar_chain_sfc','__file__':str(sfc_source)}
    exec(compile(text,str(sfc_source)+'[save-only]','exec'),sn)
    sn.update(save=save,MAR_INPUT=inp,MAR_PREVIOUS=old)
    sn['fusion']=fusion
    # Its interface appends fold_k itself to the supplied checkpoint root.
    with threadpool_limits(limits=2):sn['run'](output/'sfc_replay',k,False,sfc_ck.parent)
    rebuilt_sfc=output/'sfc_replay'/('sfc' if ds=='ADHD200' else '')/f'fold_{k}'
    errors={};valid_d={};original_d={}
    for name in EXPERTS:
        original=old/(name+'_predictions.npz') if name!='ASD_DiagNet' else sfc_result/'predictions.npz'
        replay=output/'two'/(name+'_predictions.npz') if name!='ASD_DiagNet' else rebuilt_sfc/'predictions.npz'
        with np.load(original) as a,np.load(replay) as c:
            for key in ('train_ids','valid_ids'):
                if not np.array_equal(a[key],c[key]):raise RuntimeError('ID replay mismatch')
            errors[name]={key:float(np.max(abs(a[key]-c[key]))) for key in ('oof_correction','valid_member_correction')}
            valid_d[name]=c['valid_member_correction'].copy()
            original_d[name]=a['valid_member_correction'].copy()
        if max(errors[name].values())>1e-3:raise RuntimeError('extension numerical correction replay failed '+str(errors))
    a=json.loads((old/'RESULTS.json').read_text());s=json.loads((sfc_result/'RESULTS.json').read_text())
    metadata=inp/'ADHD_EXPORT_CONTRACT.json'
    anchor=json.loads(metadata.read_text())['anchor'] if metadata.exists() else 'static_fc'
    weights={**{n:a['experts'][n]['OOF_gate']['lambda_D0'] for n in EXPERTS[:2]},'ASD_DiagNet':s['D0']['lambda_D0']}
    with np.load(inp/'frozen_HARE.npz') as frozen:
        replay_prob=expit(frozen['baseline_hare_valid_member_logits']+sum(weights[n]*valid_d[n] for n in EXPERTS)).mean(0)
        original_prob=expit(frozen['baseline_hare_valid_member_logits']+sum(weights[n]*original_d[n] for n in EXPERTS)).mean(0)
        complete=ns['metrics'](frozen['valid_y'],replay_prob)
    probability_error=float(np.max(abs(replay_prob-original_prob)))
    if probability_error>1e-4:raise RuntimeError('complete probability numerical replay mismatch '+str(probability_error))
    metric_error=max(abs(complete[q]-s['HARE_plus_three_experts'][q]) for q in complete)
    if metric_error>5e-5:raise RuntimeError('joint complete metric replay mismatch '+str(metric_error))
    record={'status':'PASS','dataset':ds,'fold':k,'input':str(inp),'anchor_family':anchor,
        'lambda':weights,'D0_policy':'historical fixed; replay D0 is diagnostic only',
        'replay_complete':complete,'complete_metric_error':metric_error,'correction_tolerance':1e-3,
        'complete_probability_error':probability_error,'replay_type':'numerical reconstruction, not bitwise restoration',
        'complete_reference':s['HARE_plus_three_experts'],'replay_errors':errors,
        'sources':{str(p):ns['digest'](p) for p in [pilot_source,sfc_source,old/'RESULTS.json',sfc_result/'RESULTS.json']},
        'upstream_experts_retrained':False,'downstream_seeded_replayed':True,'outer_test_used':False}
    (output/'SUCCESS.json').write_text(json.dumps(record,indent=2));print('CHAIN_REPLAY_PASS',ds,k,errors,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True,choices=['ABIDE','ADHD200']);p.add_argument('--fold',type=int,required=True,choices=range(10));p.add_argument('--reuse-root',type=Path);a=p.parse_args();export(a.dataset,a.fold,a.reuse_root)
