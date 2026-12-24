from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import time, traceback
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from src.novelty import ACTIVITIES, isolation_forest_detector, pca_reconstruction_error_detector, participant_balanced_threshold, evaluate_novelty_case
from src.splitting import inner_group_kfold_splits
from src.leakage_checks import get_predictor_columns
from src.classifiers import make_logistic_regression
BASE=Path(__file__).resolve().parents[1]
REPO=BASE.parents[1]
OUT=BASE/'results'; OUT.mkdir(parents=True,exist_ok=True)
SETTINGS=['if_full','if_pca95','pca_error_k20','pca_error_95']
PRED=[]
def log(s):
 with (OUT/'run.log').open('a',encoding='utf-8') as f:f.write(f'{pd.Timestamp.utcnow().isoformat()}Z {s}'+chr(10))
def score(s,tr,va):
 x=tr[PRED]; z=va[PRED]
 if s.startswith('if_') or s.startswith('pca_error_'):
  if s=='if_full':d=isolation_forest_detector('full')
  elif s=='if_pca95':d=isolation_forest_detector('pca')
  else:d=pca_reconstruction_error_detector(20 if s.endswith('k20') else .95)
  model=d.fit(x); return d.score(model,z)
 raise ValueError(f'Unknown setting: {s}')
def agg(frame, m):
 f=frame.reset_index(drop=True); out=np.empty(len(f));
 if m==1:return f.score.to_numpy(float)
 for _,ix0 in f.groupby(['participant','trial_id'],sort=False).groups.items():
  ix=np.array(list(ix0));ix=ix[np.argsort(f.loc[ix,'window_index'].to_numpy(),kind='stable')];v=f.loc[ix,'score'].to_numpy(float);h=m//2
  for j,idx in enumerate(ix):out[idx]=v[max(0,j-h):min(len(v),j+h+1)].mean()
 return out
def append(path,rows):
 d=pd.DataFrame(rows);d.to_csv(path,index=False,mode='a' if path.exists() else 'w',header=not path.exists(),encoding='utf-8')
def main():
 global PRED
 t0=time.time();data=pd.read_csv(REPO/'data/features/features_v2.csv',encoding='utf-8');pred=get_predictor_columns(data);PRED=pred;reg=[]
 for pid,act,rep,setting,file in [('BT01','jump','full','if_full','novelty_if_full.csv'),('BT06','squats','full','if_full','novelty_if_full.csv'),('BT01','jump','pca','pca_error_95','novelty_pca_error.csv'),('BT06','squats','pca','pca_error_95','novelty_pca_error.csv')]:
  g=evaluate_novelty_case(data,pid,act,rep,pred,pca_reconstruction_error_detector(.95) if setting=='pca_error_95' else None);r=pd.read_csv(REPO/'results/novelty/'+file);r=r[(r.held_out_participant==pid)&(r.unknown_activity==act)];
  if setting=='pca_error_95':r=r[r.pca_k.astype(float)==.95]
  r=r.iloc[0]
  for met in ['auroc','threshold','sensitivity_at_threshold']:
   delta=abs(float(g[met])-float(r[met]));reg.append(dict(participant=pid,activity=act,setting=setting,metric=met,recomputed=g[met],saved=r[met],abs_delta=delta,pass_atol_1e_9=delta<=1e-9));assert delta<=1e-9,(pid,act,setting,met,delta)
 pd.DataFrame(reg).to_csv(OUT/'regression_check.csv',index=False,encoding='utf-8');log('STEP1 regression passed')
 done=set((OUT/'completed_cases.txt').read_text(encoding='utf-8').splitlines()) if (OUT/'completed_cases.txt').exists() else set()
 for pid in sorted(data.participant_id.unique()):
  for act in ACTIVITIES:
   cid=f'{pid}__{act}'
   if cid in done:continue
   ct=time.time();known=data[(data.participant_id!=pid)&(data.activity_label!=act)].copy();test=data[data.participant_id==pid].copy(); calib={s:[] for s in SETTINGS}
   for ti,vi in inner_group_kfold_splits(known,5,'participant_id'):
    tr=known.iloc[ti];va=known.iloc[vi]
    for s in SETTINGS:
     zz=score(s,tr,va)
     calib[s].extend((int(ix),float(v)) for ix,v in zip(va.index,zz))
   testrows=[];calrows=[]
   basecols=['participant_id','trial_id','window_index','activity_label']
   for s in SETTINGS:
    cr=known.loc[:,basecols].copy().rename(columns={'participant_id':'participant','activity_label':'activity'}).reset_index(drop=True); mp=dict(calib[s]);cr['score']=[mp[int(ix)] for ix in known.index];cr['case_id']=cid;cr['setting']=s;cr['is_unknown']=False
    trX=known[pred];teX=test[pred]; # fit final model once per setting
    z=score(s,known,test)
    trf=test.loc[:,basecols].copy().rename(columns={'participant_id':'participant','activity_label':'activity'}).reset_index(drop=True);trf['score']=z;trf['case_id']=cid;trf['setting']=s;trf['is_unknown']=trf.activity.eq(act)
    for m in (1,5):
     cs=agg(cr,m);thr,wf,mf=participant_balanced_threshold(cs,cr.participant.to_numpy());ts=agg(trf,m);unk=trf.is_unknown.to_numpy();flag=ts>thr;auc=roc_auc_score(unk.astype(int),ts);sen=float(flag[unk].mean());far=float(flag[~unk].mean())
     testrows.extend(dict(case_id=cid,participant=pid,trial_id=trf.loc[i,'trial_id'],window_index=trf.loc[i,'window_index'],activity=trf.loc[i,'activity'],is_unknown=bool(unk[i]),setting=s,m=m,score=float(ts[i]),raw_score=float(z[i]),threshold=thr,auroc=auc,sensitivity=sen,false_alarm_rate=far,calibration_fpr_weighted=wf,calibration_fpr_mean_participant=mf) for i in range(len(trf)))
     calrows.extend(dict(case_id=cid,participant=cr.loc[i,'participant'],trial_id=cr.loc[i,'trial_id'],window_index=cr.loc[i,'window_index'],activity=cr.loc[i,'activity'],is_unknown=False,setting=s,m=m,score=float(cs[i]),raw_score=float(cr.loc[i,'score']),threshold=thr) for i in range(len(cr)))
   append(OUT/'per_window_scores.csv',testrows);append(OUT/'oof_calibration_scores.csv',calrows)
   with (OUT/'completed_cases.txt').open('a',encoding='utf-8') as f:f.write(cid+chr(10))
   log(f'STEP2/3 completed {cid} {len(done)+1}/105 elapsed={time.time()-ct:.1f}s')
 log(f'STEP2/3 all complete runtime={time.time()-t0:.1f}s')
if __name__=='__main__':
 try:main()
 except Exception as e:
  log('ERROR '+repr(e)+' '+traceback.format_exc());raise


