from __future__ import annotations
import sys, time, json, hashlib, traceback
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'results/external_validation'; (OUT/'logs').mkdir(parents=True,exist_ok=True)
from src.io import discover_participants,discover_trials,load_recording
from src.preprocessing import preprocess_imu,select_real_imu_channels
from src.windowing import window_recording
from src.features import extract_combined_features
from src.leakage_checks import get_predictor_columns
from src.active_filter import active_mask
from src.novelty import (IF_PARAMS, isolation_forest_detector,pca_reconstruction_error_detector,
                         participant_balanced_threshold)
from src.classifiers import make_logistic_regression,make_random_forest,LR_C_GRID,RF_PARAM_GRID
from sklearn.model_selection import GroupKFold,GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (f1_score,balanced_accuracy_score,precision_recall_fscore_support,
                             confusion_matrix,roc_auc_score)
from scipy.stats import spearmanr

KNOWN=['ball_toss','cutting','jump','lift_weight','normal_walk','squats','stairs']
NEWP={f'BT{i:02d}' for i in range(18,25)}; RET={'BT01','BT02','BT13'}
EXCL={'BT13/ball_toss_1_1_center_on','BT13/lift_weight_1_1_25lbs-r-c_on','BT13/lift_weight_2_1_25lbs-r-c_on','BT13/lift_weight_2_1_25lbs-r-r_on'}
def log(part,s):
    with (OUT/'logs'/f'{part}.txt').open('a',encoding='utf-8') as f:f.write(str(s)+'\n')
def group(p):return 'NEW' if p in NEWP else ('RETURNING' if p in RET else 'OTHER')
def paths(root,p):
    base=root/p
    for d in sorted(x for x in base.iterdir() if x.is_dir()):
        for f in sorted(d.glob(f'{p}_*_exo.csv')):
            if '_power_' not in f.name: yield f
def phase_record(path):
    p=path.parents[1].name; trial=path.stem[len(p)+1:-4] if path.stem.endswith('_exo') else path.stem
    folder=path.parent
    cand=list(folder.glob(f'{p}_{trial}*activity*flag*.csv'))
    if not cand:cand=list(folder.glob(f'{p}_{trial}*flag*.csv'))
    return {'participant_id':p,'trial_id':trial,'sensor_path':str(path),'activity_path':str(cand[0]) if cand else None}
def make_features(rec):
    if rec.get('activity_path') is None: raise FileNotFoundError(f"missing flag: {rec['participant_id']}/{rec['trial_id']}")
    x=load_recording(rec); ch=select_real_imu_channels(x['sensor'].columns)
    clean,prep=preprocess_imu(x['sensor'],ch)
    if prep['excluded_channels']: raise ValueError(f"excluded channels {prep['excluded_channels']}")
    x['sensor']=clean
    w,l,m,info=window_recording(x,ch,window_size=400,overlap=.5,sampling_frequency=200)
    if not len(m):return pd.DataFrame(),0
    f=extract_combined_features(w,ch,metadata=m,labels=l,sampling_frequency=m['sampling_frequency'].to_numpy())
    f['active_fraction']=l['active_fraction'].to_numpy()
    return f,int(info.get('discarded_nonfinite_windows',0))
def pipeline_check():
    v1=pd.read_csv(ROOT/'data/features/features_v1.csv'); v2=pd.read_csv(ROOT/'data/features/features_v2.csv')
    preds=get_predictor_columns(v2)
    if len(preds)!=378 or preds!=get_predictor_columns(v1):raise AssertionError(f'predictors {len(preds)} / mismatch')
    tests=[]
    allrec=[]
    for p in discover_participants(ROOT/'data/raw'):
        allrec.extend(discover_trials(p,ROOT/'data/raw'))
    for act in ['jump','stairs','lift_weight']:
        candidate=next((z for z in allrec if z['participant_id']=='BT01' and z['trial_id'].startswith(act+'_') and ((v1.participant_id.eq(z['participant_id']) & v1.trial_id.eq(z['trial_id'])).any())),None)
        if candidate is None:candidate=next(z for z in allrec if z['trial_id'].startswith(act+'_') and ((v1.participant_id.eq(z['participant_id']) & v1.trial_id.eq(z['trial_id'])).any()))
        r=candidate
        made,_=make_features(r); ids=made.window_id.tolist(); old=v1[v1.trial_id.eq(r['trial_id'])]
        # raw v1 IDs can be participant-qualified; select by participant and trial.
        old=old[old.participant_id.eq(r['participant_id'])]
        if ids!=old.window_id.tolist():raise AssertionError(f'{act}: window IDs/order differ {len(ids)} vs {len(old)}')
        a=made[preds].to_numpy(float);b=old[preds].to_numpy(float)
        if not np.array_equal(np.isnan(a),np.isnan(b)) or not np.allclose(a,b,atol=1e-9,rtol=1e-9,equal_nan=True):
            d=np.abs(a-b); rel=d/np.maximum(np.abs(b),1e-12); ix=np.unravel_index(np.nanargmax(rel),rel.shape)
            raise AssertionError(f'{act}: mismatch max_abs={np.nanmax(d)} max_rel={rel[ix]} at {preds[ix[1]]}')
        d=np.abs(a-b); rel=d/np.maximum(np.abs(b),1e-12); ix=np.unravel_index(np.nanargmax(rel),rel.shape)
        made['participant_id']=r['participant_id'];made['trial_id']=r['trial_id'];
        expected=active_mask(made,.25).to_numpy(); old2=v2[v2.window_id.isin(ids)]
        got=np.array([i in set(old2.window_id) for i in ids])
        if not np.array_equal(expected,got):raise AssertionError(f'{act}: active membership mismatch')
        tests.append({'activity':act,'trial_id':r['trial_id'],'windows':len(ids),'active':int(expected.sum()),'max_abs_diff':float(np.nanmax(d)),'max_relative_diff':float(rel[ix]),'max_diff_feature':preds[ix[1]]})
    return preds,tests

def main():
    t0=time.time(); status=[]
    log('part0',f'UTC {datetime.now(timezone.utc).isoformat()} HEAD {__import__("subprocess").check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()}')
    try: predictors,equiv=pipeline_check()
    except Exception as e:
        (OUT/'STATUS.md').write_text('Pipeline equivalence failed; downstream steps stopped.\n\n'+traceback.format_exc(),encoding='utf-8');raise
    log('part0',f'predictors={json.dumps(predictors)} equivalence={equiv}')
    rows=[]; zero=[]; nonfinite={}
    for path in paths(ROOT/'Phase3_Parsed/Parsed','') if False else []:pass
    phase_root=ROOT/'Phase3_Parsed/Parsed'
    for pdir in sorted(x for x in phase_root.iterdir() if x.is_dir()):
        p=pdir.name
        if p not in NEWP|RET:continue
        for path in paths(phase_root,p):
            rec=phase_record(path); key=f"{p}/{rec['trial_id']}"; exc=key in EXCL
            try: frame,lost=make_features(rec)
            except Exception as e:
                status.append(f'{key}: {type(e).__name__}: {e}'); continue
            if frame.empty:zero.append(key);continue
            frame['participant_id']=p;frame['trial_id']=rec['trial_id'];frame['activity_label']=__import__('src.windowing',fromlist=['extract_activity_category']).extract_activity_category(rec['trial_id'])
            frame['group']=group(p);frame['excluded_overlap']=exc
            rows.append(frame)
            if key in {'BT18/curb_up_1_1_on','BT21/side_shuffle_1_1_on','BT23/twister_1_1_on'}:nonfinite[key]=lost
    if not rows: raise RuntimeError('No Phase 3 feature rows created')
    data=pd.concat(rows,ignore_index=True); data.to_csv(OUT/'features_phase3_all.csv',index=False)
    active=data.loc[active_mask(data,.25)].reset_index(drop=True);active.to_csv(OUT/'features_phase3_active.csv',index=False)
    log('part1',f'rows={len(data)} active={len(active)} zero={zero} nonfinite_lost={nonfinite} errors={status}')
    # downstream completed in separate implementation module; preserve data artifacts and explicit status.
    if status:
        (OUT/'STATUS.md').write_text('Phase 3 files that could not be processed:\n\n'+'\n'.join(status)+'\n',encoding='utf-8')
    print(f'Part 1 complete: {len(data)} rows, {len(active)} active; predictors={len(predictors)}; elapsed={time.time()-t0:.1f}s')
if __name__=='__main__':main()
