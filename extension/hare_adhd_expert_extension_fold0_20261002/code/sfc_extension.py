"""ASD-DiagNet sFC extension with fixed upstream schedule and original HARE folds."""
import argparse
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

PREVIOUS = Path(str(_EXTENSION_ROOT / 'hare_adhd_expert_extension_fold0_20261002'))
OLD_INPUT = Path(str(_EXTENSION_ROOT / 'hare_adhd_expert_extension_fold0_20261002/fold_0/input'))
OLD_RESULT = Path(str(_EXTENSION_ROOT / 'hare_adhd_expert_extension_fold0_20261002/fold_0/full'))
sys.path.insert(0, str(PREVIOUS / 'code'))
import pilot as fusion
import asd_source_adapter as asd


def fc_matrices(upper):
    if upper.shape[1] != 6670:
        raise RuntimeError('expected AAL116 Fisher-z upper triangle')
    matrix = np.zeros((len(upper), 116, 116), dtype=np.float32)
    row, col = np.triu_indices(116, 1)
    matrix[:, row, col] = upper
    matrix[:, col, row] = upper
    return matrix


def encode_expert(model, x, regions, batch=8):
    scores, representations = [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(x), batch):
            values = torch.as_tensor(x[start:start+batch, regions], device='cuda')
            latent = torch.tanh(model.fc_encoder(values))
            scores.append(model.classifier(latent).flatten().cpu().numpy())
            representations.append(latent.cpu().numpy())
    return np.concatenate(scores), np.concatenate(representations)


def run(root, outer, smoke, checkpoint_root=None):
    output = root / 'sfc' / ('smoke' if smoke else f'fold_{outer}')
    if output.exists():
        raise RuntimeError('refuse overwrite of output')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    output.mkdir(parents=True)
    torch.set_num_threads(2)
    inputs = OLD_INPUT if outer == 0 else PREVIOUS / f'fold_{outer}' / 'input'
    previous = OLD_RESULT if outer == 0 else PREVIOUS / f'fold_{outer}' / 'full'
    data = fusion.bundle(inputs / 'dataset.npz')
    base = fusion.bundle(inputs / 'frozen_HARE.npz')
    for key in ('train_ids', 'train_y', 'valid_ids', 'valid_y', 'train_inner_fold'):
        if not np.array_equal(data[key], base[key]):
            raise RuntimeError(f'baseline identity mismatch: {key}')
    mat = fc_matrices(data['train_fc'])
    x = asd.lower_triangle_features(mat)
    vx = asd.lower_triangle_features(fc_matrices(data['valid_fc']))
    eig = asd.eig_data_for_mats(mat)
    y, vy, assignment = data['train_y'], data['valid_y'], data['train_inner_fold']
    e, v10, residual, gate, source_hashes = fusion.load_original(fusion.SNAP, smoke)
    btrain = base['baseline_hare_train_logit']
    bmembers = base['baseline_hare_valid_member_logits']
    corrections = np.full(len(y), np.nan)
    expert_oof = np.full(len(y), np.nan)
    valid_delta, expert_valid, histories = [], [], []
    for k in range(1 if smoke else 5):
        fit, held = np.flatnonzero(assignment != k), np.flatnonzero(assignment == k)
        seed = 20261001 + k
        asd.set_seed(seed)
        regions = asd.select_regions_train_only(x[fit], x.shape[1] // 4)
        ds = asd.ASDDiagNetDataset(x, y, fit, regions, augmentation=True,
                                  aug_factor=2, num_neighbors=5, eig_data=eig, seed=seed)
        loader = asd.make_loader(ds, 8, True, seed, drop_last=True)
        model = asd.MTAutoEncoder(len(regions), len(regions)//2,
                                 tied=True, use_dropout=False).cuda()
        optimizer = torch.optim.SGD([{'params': model.fc_encoder.parameters(), 'lr': 1e-4},
                                     {'params': model.classifier.parameters(), 'lr': 1e-4}], momentum=.9)
        history = []
        reused = None
        if checkpoint_root is not None:
            path = checkpoint_root / f'fold_{outer}' / f'expert_{k}.pt'
            payload = torch.load(path,map_location='cpu',weights_only=False)
            for key,expected in [('fit_ids',data['train_ids'][fit]),('held_ids',data['train_ids'][held]),('regions',regions)]:
                if not np.array_equal(payload[key],expected):
                    raise RuntimeError(f'reused checkpoint identity mismatch: {key}')
            if payload['epoch']!=25 or payload['selection']!='fixed25_no_checkpoint_selection':
                raise RuntimeError('wrong checkpoint training protocol')
            model.load_state_dict(payload['state_dict'])
            reused={'path':str(path),'sha256':fusion.digest(path),'epoch':25}
            del payload
        for epoch in range(1, (0 if reused else (2 if smoke else 25)) + 1):
            loss = asd.train_one_epoch(model, loader, optimizer,
                                      torch.nn.MSELoss(reduction='sum'),
                                      torch.nn.BCEWithLogitsLoss(), torch.device('cuda'),
                                      'both' if epoch <= 20 else 'clf')
            if not np.isfinite(loss):
                raise RuntimeError('nonfinite ASD-DiagNet training loss')
            history.append({'epoch': epoch, 'fit_objective': float(loss),
                            'phase': 'AE_plus_BCE' if epoch <= 20 else 'BCE'})
            print(f'outer={outer} inner={k} expert_epoch={epoch} loss={loss:.6g}',flush=True)
        train_score, features = encode_expert(model, x, regions)
        valid_score, vfeatures = encode_expert(model, vx, regions)
        expert_oof[held] = train_score[held]
        expert_valid.append(expit(valid_score))
        torch.save({'state_dict': model.state_dict(), 'regions': regions,
                    'fit_ids': data['train_ids'][fit], 'held_ids': data['train_ids'][held],
                    'epoch': 25 if reused else len(history), 'selection': 'fixed25_no_checkpoint_selection'},
                   output / f'expert_{k}.pt')
        parameter_count = sum(p.numel() for p in model.parameters())
        del model, optimizer, loader, ds
        torch.cuda.empty_cache()
        af, ah, av = fusion.pp(data['train_anchor'][fit], data['train_anchor'][held], data['valid_anchor'])
        ef, eh, ev = fusion.pp(features[fit], features[held], vfeatures)
        torch.manual_seed(8540+k+200)
        enc = {q: e.backbone.VectorEncoder(64,16,.1).to(e.DEVICE) for q in ('anchor','expert')}
        heads = {q:v10['ProjectionHead'](16,8).to(e.DEVICE) for q in enc}
        proxy = SimpleNamespace(V54=SimpleNamespace(DEVICE=e.DEVICE,
            CONFIG={**e.CONFIG,'encoder_epochs':2 if smoke else 45},
            family_values=lambda q,arrays:arrays[q]), FAMILIES=('anchor','expert'))
        enc_history = v10['joint_train'](proxy, {'anchor':af,'expert':ef}, y[fit], enc, heads, 'R2', .1,8540+k+200)
        def embed(q, values):
            enc[q].eval()
            with torch.no_grad():
                return enc[q](torch.as_tensor(values,device=e.DEVICE))['representation'].cpu().numpy()
        ar = [embed('anchor', values) for values in (af,ah,av)]
        er = [embed('expert', values) for values in (ef,eh,ev)]
        pls = PLSCanonical(n_components=4,scale=True,max_iter=2000,tol=1e-7).fit(ar[0],er[0])
        uf,uh,uv = [fusion.paired(pls,ar[i],er[i]) for i in range(3)]
        head,rhist = residual['train_residual'](uf,y[fit],btrain[fit],8540+1000*(k+1)+2,.35,1.)
        head.eval()
        with torch.no_grad():
            corrections[held] = head(torch.as_tensor(uh,device=e.DEVICE)).cpu().numpy()
            valid_delta.append(head(torch.as_tensor(uv,device=e.DEVICE)).cpu().numpy())
        histories.append({'inner_fold':k,'expert_history':history,
                          'reused_checkpoint':reused,
                          'expert_parameters':parameter_count,'expert_feature_dim':features.shape[1],
                          'encoder_epochs':len(enc_history),'residual_epochs':len(rhist),
                          'encoder_parameters':sum(p.numel() for m in enc.values() for p in m.parameters()),
                          'residual_parameters':sum(p.numel() for p in head.parameters())})
        del features,vfeatures,enc,heads,head
        torch.cuda.empty_cache()
        print(f'outer={outer} inner={k} complete',flush=True)
    if smoke:
        (output/'SUCCESS.json').write_text(json.dumps({'status':'PASS','records':histories},indent=2))
        return
    if not np.isfinite(corrections).all() or not np.isfinite(expert_oof).all():
        raise RuntimeError('incomplete OOF')
    evidence = gate['bootstrap_evidence'](y,btrain,corrections,8540+90002)
    lam = float(evidence['lambda_D0'])
    valid_delta = np.stack(valid_delta)
    old = json.loads((previous/'RESULTS.json').read_text())
    old_terms = []
    for name in ('BolT','STAGIN'):
        values = fusion.bundle(previous/f'{name}_predictions.npz')
        if not np.array_equal(values['valid_ids'],data['valid_ids']) or not np.array_equal(values['train_ids'],data['train_ids']):
            raise RuntimeError('previous correction ID mismatch')
        old_terms.append(old['experts'][name]['OOF_gate']['lambda_D0'] * values['valid_member_correction'])
    # Match the old pilot's float32 summation before addition to float64 logits.
    old_delta = sum(old_terms)
    replay = fusion.metrics(vy,expit(bmembers+old_delta).mean(0))
    if any(abs(replay[key]-old['joint']['development'][key])>1e-10 for key in replay):
        raise RuntimeError('previous two-expert joint replay mismatch')
    result = {'outer_fold':outer,'test_used':False,'scope':'development_validation',
              'frozen_HARE':fusion.metrics(vy,expit(bmembers).mean(0)),
              'previous_two_experts':replay,
              'HARE_plus_ASD_DiagNet':fusion.metrics(vy,expit(bmembers+lam*valid_delta).mean(0)),
              'HARE_plus_three_experts':fusion.metrics(vy,expit(bmembers+old_delta+lam*valid_delta).mean(0)),
              'ASD_DiagNet_alone':fusion.metrics(vy,np.mean(expert_valid,axis=0)),
              'ASD_DiagNet_oof':fusion.metrics(y,expit(expert_oof)),
              'D0':evidence,'records':histories,'original_source_hashes':source_hashes,
              'extension_code_sha256':fusion.digest(Path(__file__)),
              'adapter_sha256':fusion.digest(Path(asd.__file__)),
              'author_source_sha256':fusion.digest(Path(__file__).parent/'ASD-DiagNet.ipynb'),
              'checkpoint_selection':'fixed25; epoch cap is not evidence of convergence',
              'protocol':'fixed25 expert; train-only feature selection and same-label augmentation; PCA64, encoder16 projection8, V10 R2/.1, PLS4, residual16 bound.35 penalty1 D0/2000'}
    np.savez_compressed(output/'predictions.npz',train_ids=data['train_ids'],valid_ids=data['valid_ids'],
                        expert_oof_logit=expert_oof,oof_correction=corrections,
                        valid_member_correction=valid_delta)
    (output/'RESULTS.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({key:value for key,value in result.items() if key not in ('records','original_source_hashes')},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--fold',type=int,required=True,choices=range(10))
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--checkpoint-root',type=Path)
    args=parser.parse_args()
    run(args.root,args.fold,args.smoke,args.checkpoint_root)
