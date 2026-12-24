from __future__ import annotations
import os, sys, time, traceback
import threading
from pathlib import Path
from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import src.novelty as novelty
from src.novelty import ACTIVITIES, isolation_forest_detector, pca_reconstruction_error_detector, participant_balanced_threshold
from src.splitting import inner_group_kfold_splits
from src.leakage_checks import get_predictor_columns
from src.classifiers import make_logistic_regression
BASE=Path(__file__).resolve().parents[1]
OUT=BASE/'results'
OUT.mkdir(parents=True,exist_ok=True)
SETTINGS=['if_full','if_pca95','pca_error_k20','pca_error_95']
_base_if_factory=novelty.make_isolation_forest
def _single_thread_if():
    estimator=_base_if_factory();estimator.set_params(n_jobs=1);return estimator
novelty.make_isolation_forest=_single_thread_if

def log(msg):
    with (OUT/'run.log').open('a',encoding='utf-8') as f:f.write(pd.Timestamp.now(tz='UTC').isoformat()+' '+msg+chr(10))

def score(s,tr,va,pred):
    x=tr[pred]; z=va[pred]
    if s.startswith('if_') or s.startswith('pca_error_'):
        d=(isolation_forest_detector('full') if s=='if_full' else isolation_forest_detector('pca') if s=='if_pca95' else pca_reconstruction_error_detector(20 if s.endswith('k20') else .95))
        model=d.fit(x)
        return d.score(model,z)
    raise ValueError(f'Unknown setting: {s}')

def agg(frame,m):
    f=frame.reset_index(drop=True);out=np.empty(len(f))
    if m==1:return f.score.to_numpy(float)
    for _,ix0 in f.groupby(['participant','trial_id'],sort=False).groups.items():
        ix=np.array(list(ix0));ix=ix[np.argsort(f.loc[ix,'window_index'].to_numpy(),kind='stable')];v=f.loc[ix,'score'].to_numpy(float);h=m//2
        for j,idx in enumerate(ix):out[idx]=v[max(0,j-h):min(len(v),j+h+1)].mean()
    return out

def case_paths(cid,prefix='case'):
    stem=cid.replace('/','_').replace('\\','_')
    folder=OUT/'cases';folder.mkdir(parents=True,exist_ok=True)
    return folder/f'{prefix}_{stem}_test.csv',folder/f'{prefix}_{stem}_oof.csv'

def process_case(pid,act,prefix='case'):
    data=pd.read_csv(ROOT/'data/features/features_v2.csv',encoding='utf-8');pred=get_predictor_columns(data);cid=f'{pid}__{act}'
    known=data[(data.participant_id!=pid)&(data.activity_label!=act)].copy();test=data[data.participant_id==pid].copy();calib={s:[] for s in SETTINGS}
    for ti,vi in inner_group_kfold_splits(known,5,'participant_id'):
        tr=known.iloc[ti];va=known.iloc[vi]
        for s in SETTINGS:
            zz=score(s,tr,va,pred);calib[s].extend((int(ix),float(v)) for ix,v in zip(va.index,zz))
    testrows=[];calrows=[];basecols=['participant_id','trial_id','window_index','activity_label']
    for s in SETTINGS:
        cr=known.loc[:,basecols].copy().rename(columns={'participant_id':'participant','activity_label':'activity'}).reset_index(drop=True);mp=dict(calib[s]);cr['score']=[mp[int(ix)] for ix in known.index];cr['case_id']=cid;cr['setting']=s;cr['is_unknown']=False
        z=score(s,known,test,pred);trf=test.loc[:,basecols].copy().rename(columns={'participant_id':'participant','activity_label':'activity'}).reset_index(drop=True);trf['score']=z;trf['case_id']=cid;trf['setting']=s;trf['is_unknown']=trf.activity.eq(act)
        for m in (1,5):
            cs=agg(cr,m);thr,wf,mf=participant_balanced_threshold(cs,cr.participant.to_numpy());ts=agg(trf,m);unk=trf.is_unknown.to_numpy();flag=ts>thr;auc=roc_auc_score(unk.astype(int),ts);sen=float(flag[unk].mean());far=float(flag[~unk].mean())
            testrows.extend(dict(case_id=cid,participant=pid,trial_id=trf.loc[i,'trial_id'],window_index=trf.loc[i,'window_index'],activity=trf.loc[i,'activity'],is_unknown=bool(unk[i]),setting=s,m=m,score=float(ts[i]),raw_score=float(z[i]),threshold=thr,auroc=auc,sensitivity=sen,false_alarm_rate=far,calibration_fpr_weighted=wf,calibration_fpr_mean_participant=mf) for i in range(len(trf)))
            calrows.extend(dict(case_id=cid,participant=cr.loc[i,'participant'],trial_id=cr.loc[i,'trial_id'],window_index=cr.loc[i,'window_index'],activity=cr.loc[i,'activity'],is_unknown=False,setting=s,m=m,score=float(cs[i]),raw_score=float(cr.loc[i,'score']),threshold=thr) for i in range(len(cr)))
    paths=case_paths(cid,prefix);paths[0].parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(testrows).to_csv(paths[0],index=False,encoding='utf-8');pd.DataFrame(calrows).to_csv(paths[1],index=False,encoding='utf-8')
    return cid,time.time(),len(testrows),len(calrows)

def validate_case():
    cid='BT01__ball_toss';log('parallel validation started '+cid);t=time.time()
    with parallel_config(backend='loky',n_jobs=1,inner_max_num_threads=1):
        Parallel(n_jobs=1)([delayed(process_case)('BT01','ball_toss','validation')])
    new=pd.read_csv(case_paths(cid,'validation')[0]);old=pd.read_csv(OUT/'per_window_scores.csv');old=old[old.case_id==cid]
    keys=['case_id','participant','trial_id','window_index','activity','is_unknown','setting','m'];cols=keys+['score','raw_score','threshold','auroc','sensitivity','false_alarm_rate','calibration_fpr_weighted','calibration_fpr_mean_participant']
    a=old[cols].sort_values(keys).reset_index(drop=True);b=new[cols].sort_values(keys).reset_index(drop=True)
    if not a[keys].equals(b[keys]):raise AssertionError('Parallel validation row keys differ')
    diff=np.abs(a[cols[len(keys):]].to_numpy(float)-b[cols[len(keys):]].to_numpy(float));mx=float(np.nanmax(diff))
    oldcal=pd.read_csv(OUT/'oof_calibration_scores.csv');oldcal=oldcal[oldcal.case_id==cid];newcal=pd.read_csv(case_paths(cid,'validation')[1])
    ckeys=['case_id','participant','trial_id','window_index','activity','is_unknown','setting','m'];ccols=ckeys+['score','raw_score','threshold']
    ca=oldcal[ccols].sort_values(ckeys).reset_index(drop=True);cb=newcal[ccols].sort_values(ckeys).reset_index(drop=True)
    if not ca[ckeys].equals(cb[ckeys]):raise AssertionError('Parallel validation OOF keys differ')
    cmx=float(np.nanmax(np.abs(ca[ccols[len(ckeys):]].to_numpy(float)-cb[ccols[len(ckeys):]].to_numpy(float))));mx=max(mx,cmx)
    pd.DataFrame([{'case_id':cid,'test_rows':len(a),'oof_rows':len(ca),'max_abs_difference':mx,'atol':1e-12,'passed':mx<=1e-12,'elapsed_seconds':time.time()-t}]).to_csv(OUT/'parallel_validation.csv',index=False,encoding='utf-8')
    if mx>1e-12:raise AssertionError(f'Parallel output differs by {mx}')
    log(f'parallel validation passed {cid} max_abs_difference={mx:.3g} elapsed={time.time()-t:.1f}s')

def main():
    validate_case()
    existing=set((OUT/'completed_cases.txt').read_text(encoding='utf-8').splitlines())
    participants=sorted(pd.read_csv(ROOT/'data/features/features_v2.csv',usecols=['participant_id']).participant_id.unique())
    cases=[]
    for p in participants:
        for a in ACTIVITIES:
            cid=f'{p}__{a}';pt,pc=case_paths(cid)
            if cid in existing: continue
            if pt.exists() and pc.exists() and pt.stat().st_size>0 and pc.stat().st_size>0:
                test=pd.read_csv(pt);cal=pd.read_csv(pc)
                test.to_csv(OUT/'per_window_scores.csv',mode='a',header=not (OUT/'per_window_scores.csv').exists(),index=False,encoding='utf-8')
                cal.to_csv(OUT/'oof_calibration_scores.csv',mode='a',header=not (OUT/'oof_calibration_scores.csv').exists(),index=False,encoding='utf-8')
                with (OUT/'completed_cases.txt').open('a',encoding='utf-8') as f:f.write(cid+chr(10))
                existing.add(cid);continue
            cases.append((p,a))
    # Preserve the two already completed case outputs in case-local files.
    oldtest=pd.read_csv(OUT/'per_window_scores.csv');oldcal=pd.read_csv(OUT/'oof_calibration_scores.csv');merged=set(oldtest.case_id.unique())
    for cid in sorted(existing):
        pt,pc=case_paths(cid)
        if not pt.exists() or pt.stat().st_size==0: oldtest[oldtest.case_id==cid].to_csv(pt,index=False,encoding='utf-8')
        if not pc.exists() or pc.stat().st_size==0: oldcal[oldcal.case_id==cid].to_csv(pc,index=False,encoding='utf-8')
    n_jobs=max(1,(os.cpu_count() or 1)-2);start=time.time();done=len(existing);state={'done':done,'total':len(cases)};stop=threading.Event()
    def heartbeat():
        while not stop.wait(600):
            elapsed=time.time()-start;finished=max(0,state['done']-done);rate=finished/max(elapsed,1);eta=(len(cases)-finished)/rate if rate else float('inf')
            log(f'progress {state["done"]}/105 elapsed={elapsed:.0f}s estimated_remaining={eta:.0f}s')
    threading.Thread(target=heartbeat,daemon=True).start();log(f'parallel run start remaining={len(cases)} n_jobs={n_jobs} backend=loky')
    try:
        with parallel_config(backend='loky',n_jobs=n_jobs,inner_max_num_threads=1):
            results=Parallel(return_as='generator_unordered')(delayed(process_case)(p,a,'case') for p,a in cases)
            for cid,finished,n_test,n_cal in results:
                if cid not in merged:
                    pt,pc=case_paths(cid);test=pd.read_csv(pt);cal=pd.read_csv(pc)
                    test.to_csv(OUT/'per_window_scores.csv',mode='a',header=not (OUT/'per_window_scores.csv').exists(),index=False,encoding='utf-8')
                    cal.to_csv(OUT/'oof_calibration_scores.csv',mode='a',header=not (OUT/'oof_calibration_scores.csv').exists(),index=False,encoding='utf-8')
                    merged.add(cid)
                with (OUT/'completed_cases.txt').open('a',encoding='utf-8') as f:f.write(cid+chr(10))
                state['done']+=1;elapsed=time.time()-start;rate=(state['done']-done)/max(elapsed,1);eta=(105-state['done'])/rate if rate else float('inf')
                log(f'case saved {state["done"]}/105 {cid} elapsed={elapsed:.0f}s estimated_remaining={eta:.0f}s')
    finally: stop.set()
    log(f'parallel run complete elapsed={time.time()-start:.1f}s cases_done={state["done"]}/105 n_jobs={n_jobs}')
if __name__=='__main__':
    try:main()
    except Exception as e:
        log('ERROR '+repr(e)+' '+traceback.format_exc());raise
