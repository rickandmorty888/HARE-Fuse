from pathlib import Path

from os import environ as _environ
_MANUSCRIPT_ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'base').is_dir() and (p / 'extension').is_dir())
_SOURCE_ROOT = _MANUSCRIPT_ROOT / 'base'
_WORK_ROOT = Path(_environ.get('HARE_WORK_DIR', _MANUSCRIPT_ROOT / 'runs')).resolve()
_DATA_ROOT = Path(_environ.get('HARE_DATA_DIR', _MANUSCRIPT_ROOT / 'data')).resolve()
_EXTENSION_ROOT = Path(_environ.get('HARE_EXTENSION_DIR', _MANUSCRIPT_ROOT / 'extension')).resolve()
import numpy as np
PROJECT=Path(str(_DATA_ROOT))
def _ids(x): return np.asarray([str(v).strip().split('.')[0].zfill(7) for v in x])
CONFIG={
'ABIDE':dict(fc=PROJECT/'experiments_unified_framework_v2/derived/abide_cpac_cc200_fc_from_roi_qc1009_matched.npz',fc_key='X_fc',bold=PROJECT/'experiments_public_benchmark_v1/data/abide_cc200_bold_t100_qcfunc3ok.npz',bold_key='bold',smri=PROJECT/'experiments_unified_framework_v2/derived/abide_smri_features.npz',smri_key='X_smri'),
'ADHD200':dict(fc=PROJECT/'experiments_unified_framework_v2/derived/adhd200_aal_fc_from_roi.npz',fc_key='X_fc',bold=PROJECT/'experiments_unified_framework_v2/derived/adhd200_aal_timeseries_T76.npz',bold_key='X_ts',smri=PROJECT/'experiments_unified_framework_v2/derived/adhd200_smri_freesurfer6_features.npz',smri_key='X_smri')}
def load_views(dataset):
 c=CONFIG[dataset]; f=np.load(c['fc'],allow_pickle=True); b=np.load(c['bold'],allow_pickle=True); s=np.load(c['smri'],allow_pickle=True)
 sid=_ids(s['subject_id']); fm={x:i for i,x in enumerate(_ids(f['subject_id']))}; bm={x:i for i,x in enumerate(_ids(b['subject_id']))}
 if any(x not in fm or x not in bm for x in sid): raise RuntimeError('canonical input subject mismatch')
 fi=np.asarray([fm[x] for x in sid]);bi=np.asarray([bm[x] for x in sid]);y=np.asarray(s['y'],int)
 if not np.array_equal(y,np.asarray(f['y'])[fi].astype(int)) or not np.array_equal(y,np.asarray(b['y'])[bi].astype(int)):raise RuntimeError('canonical label mismatch')
 return {'subject_id':sid,'y':y,'fc':np.asarray(f[c['fc_key']][fi],np.float32),'bold':np.asarray(b[c['bold_key']][bi],np.float32),'smri':np.asarray(s[c['smri_key']],np.float32),'paths':{k:str(c[k]) for k in ('fc','bold','smri')}}
