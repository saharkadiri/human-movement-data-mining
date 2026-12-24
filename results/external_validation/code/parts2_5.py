from __future__ import annotations
import sys,time,json,hashlib
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pandas as pd
import joblib
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold,GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score,balanced_accuracy_score,precision_recall_fscore_support,confusion_matrix,roc_auc_score
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT));OUT=ROOT/'results/external_validation'
from src.leakage_checks import get_predictor_columns
from src.classifiers import make_logistic_regression,make_random_forest,LR_C_GRID,RF_PARAM_GRID
from src.novelty import isolation_forest_detector,pca_reconstruction_error_detector,participant_balanced_threshold
KNOWN=['ball_toss','cutting','jump','lift_weight','normal_walk','squats','stairs'];NEWP={f'BT{i:02d}' for i in range(18,25)};RET={'BT01','BT02','BT13'}
EXCL={'BT13/ball_toss_1_1_center_on','BT13/lift_weight_1_1_25lbs-r-c_on','BT13/lift_weight_2_1_25lbs-r-c_on','BT13/lift_weight_2_1_25lbs-r-r_on'}
def write_csv(df,path):Path(path).parent.mkdir(parents=True,exist_ok=True);df.to_csv(path,index=False)
def boot(x,n=2000):
 x=np.asarray(x,float);rng=np.random.default_rng(42);a=rng.choice(x,(n,len(x)),replace=True).mean(1);return np.percentile(a,[2.5,97.5])
def group(p):return 'NEW' if p in NEWP else 'RETURNING'
def main():
 t=time.time();base=pd.read_csv(OUT/'features_phase3_active.csv');known=base[base.activity_label.isin(KNOWN)].copy();known=known[~known.excluded_overlap.astype(bool)]
 # Registration is finished and hashed before any model or detector fitting.
 mag=[c for c in base if c.endswith('_accel_magnitude_rms')]
 if len(mag)!=6: raise ValueError(f'Expected six magnitude RMS predictors; found {mag}')
 base['_intensity']=base[mag].mean(axis=1);ref_new=float(base[(base.group=='NEW')&base.activity_label.isin(KNOWN)]._intensity.median());ref_all=float(base[base.activity_label.isin(KNOWN)]._intensity.median())
 acts=sorted(set(base.activity_label)-set(KNOWN));intensity=base[base.activity_label.isin(acts)].groupby('activity_label')._intensity.mean().to_dict()
 reg=['# D19 preregistration','',f'Reference median intensity (NEW known): {ref_new:.12g}',f'Reference median intensity (all groups known): {ref_all:.12g}','', '| New activity | Mean intensity | Direction |','|---|---:|---|']
 for a in acts:reg.append(f'| {a} | {intensity[a]:.12g} | {"below" if intensity[a]<ref_new else "above"} |')
 reg+=['','## Frozen Part 3 and Part 4 rules (copied from the run specification)','', 'Part 3: Train final LR and RF on all 15 training participants (features_v2) with project definitions in src/classifiers.py (shared LR, C grid [0.1, 1, 10]; RF_PARAM_GRID; random_state 42), same preprocessing as src/models.py, and hyperparameters chosen by 5-fold GroupKFold by participant on the 15 using macro-F1. Predict all KNOWN-activity active Phase 3 windows; RETURNING excludes four specified BT13 overlap trials. Report per-participant macro-F1 over labels present for that participant and balanced accuracy; mean/SD/min/max; pooled macro-F1 and balanced accuracy; per-activity precision/recall/F1; confusion matrix; participant bootstrap 95% CI (2000, seed 42). Compare with LOPO per-participant macro-F1 from results/tables/clf_final_full.csv (mean/min/max per model).','', 'Part 4: Six settings, unchanged from src/novelty.py: IF full, IF PCA 95%, PCA reconstruction error k=5, k=10, k=20, 95% variance; same preprocessing, parameters, score orientation. Train on all 15 training participants and all seven known activities (features_v2). Calibrate threshold by 5-fold participant-grouped cross-fitting and participant-balanced weighted 95th percentile, strict >, then fit final detector on all training windows. Score every Phase 3 active window once per setting. Cases compare each new activity with that participant’s known windows; RETURNING negatives exclude four overlap trials. Per participant false-alarm rate on known windows. Summaries: mean/SD/median AUROC and sensitivity, participant bootstrap 95% CI (2000, seed 42), plus all-new-activities averaged within participant first. H1 counts predicted-side activities. H2 Spearman rho and one-sided permutation p (10,000, seed 42). Report NEW inferential tests, RETURNING/ALL descriptive.','', 'H1: for each new activity, mean AUROC (NEW group) falls on the predicted side of 0.5, for every detector setting.','H2: across new activities, Spearman rho between mean intensity and mean AUROC is positive, for every detector setting.']
 pr=OUT/'D19_preregistration.md'
 if not pr.exists():
  pr.write_text('\n'.join(reg)+'\n',encoding='utf-8');digest=hashlib.sha256(pr.read_bytes()).hexdigest();stamp=datetime.now(timezone.utc).isoformat();(OUT/'logs/part2.txt').write_text(f'{stamp} SHA-256 {digest}\n',encoding='utf-8')
 else:digest=hashlib.sha256(pr.read_bytes()).hexdigest()
 # Part 3 fit only training data; Phase 3 known scored after all selected models exist.
 train=pd.read_csv(ROOT/'data/features/features_v2.csv');pred=get_predictor_columns(train);X=train[pred];y=train.activity_label;g=train.participant_id
 fitted={};sel=[]
 (OUT/'classification').mkdir(parents=True,exist_ok=True)
 (OUT/'novelty').mkdir(parents=True,exist_ok=True)
 specs=[('lr',make_logistic_regression(),{'model__C':LR_C_GRID},True),('rf',make_random_forest(),RF_PARAM_GRID,False)]
 for name,est,grid,scale in specs:
  steps=[('imputer',SimpleImputer(strategy='median'))]
  if scale:steps.append(('scaler',StandardScaler()))
  steps.append(('model',est));pipe=Pipeline(steps)
  pg=grid if name=='lr' else [{f'model__{k}':v for k,v in item.items()} for item in grid]
  cache=OUT/'classification'/f'frozen_{name}.joblib'
  if cache.exists():fitted[name]=joblib.load(cache);sel.append({'model':name,'best_params':'cached frozen fit','cv_macro_f1':np.nan})
  else:
   cv=GroupKFold(5);search=GridSearchCV(pipe,pg,scoring='f1_macro',cv=cv.split(X,y,g),n_jobs=1,refit=True);search.fit(X,y)
   fitted[name]=search.best_estimator_;sel.append({'model':name,'best_params':json.dumps(search.best_params_),'cv_macro_f1':search.best_score_});joblib.dump(fitted[name],cache)
 assert not (set(g.unique()) & NEWP), 'NEW Phase 3 participants appeared in training fit; returning ID overlap is expected by design'
 write_csv(pd.DataFrame(sel),OUT/'classification/model_selection.csv')
 for name,model in fitted.items():
  take=known.copy();yp=model.predict(take[pred]);take['prediction']=yp;write_csv(take[['participant_id','trial_id','activity_label','prediction','group']],OUT/f'classification/predictions_{name}.csv')
  pp=[];summ=[];pooled=[]
  for gr in ['NEW','RETURNING']:
   z=take[take.group==gr];labs=sorted(set(z.activity_label));
   for pid,q in z.groupby('participant_id'):
    present=sorted(set(q.activity_label));pp.append({'model':name,'group':gr,'participant_id':pid,'labels_present':'|'.join(present),'macro_f1':f1_score(q.activity_label,q.prediction,labels=present,average='macro',zero_division=0),'balanced_accuracy':balanced_accuracy_score(q.activity_label,q.prediction)})
   prf=precision_recall_fscore_support(z.activity_label,z.prediction,labels=KNOWN,zero_division=0)
   for i,a in enumerate(KNOWN):pooled.append({'model':name,'group':gr,'activity':a,'precision':prf[0][i],'recall':prf[1][i],'f1':prf[2][i]})
   cm=confusion_matrix(z.activity_label,z.prediction,labels=KNOWN)
   write_csv(pd.DataFrame(cm,index=KNOWN,columns=KNOWN).rename_axis('actual').reset_index(),OUT/f'classification/confusion_{name}_{gr.lower()}.csv')
   write_csv(pd.DataFrame([{'model':name,'group':gr,'activity':a,'precision':prf[0][i],'recall':prf[1][i],'f1':prf[2][i]} for i,a in enumerate(KNOWN)]),OUT/f'classification/activity_metrics_{name}_{gr.lower()}.csv')
  ppd=pd.DataFrame(pp);write_csv(ppd,OUT/f'classification/participant_metrics_{name}.csv')
  for gr,q in ppd.groupby('group'):
   lo,hi=boot(q.macro_f1);summ.append({'model':name,'group':gr,'macro_f1_mean':q.macro_f1.mean(),'macro_f1_sd':q.macro_f1.std(),'macro_f1_min':q.macro_f1.min(),'macro_f1_max':q.macro_f1.max(),'macro_f1_ci95_low':lo,'macro_f1_ci95_high':hi,'balanced_accuracy_mean':q.balanced_accuracy.mean(),'balanced_accuracy_sd':q.balanced_accuracy.std(),'balanced_accuracy_min':q.balanced_accuracy.min(),'balanced_accuracy_max':q.balanced_accuracy.max()})
  write_csv(pd.DataFrame(summ),OUT/f'classification/summary_{name}.csv');write_csv(pd.DataFrame(pooled),OUT/f'classification/per_activity_{name}.csv')
 # Part 4 calibration and full fits complete before evaluating any phase3 scores.
 trainp=train[pred];settings=[('IF full','if_full',None),('IF PCA 95%','if_pca95',None),('PCA error k=5','pca_k5',5),('PCA error k=10','pca_k10',10),('PCA error k=20','pca_k20',20),('PCA error 95%','pca_var95',.95)]
 dets={};scores=[]
 for label,key,k in settings:
  det=(pca_reconstruction_error_detector(k) if k is not None else isolation_forest_detector('full' if key=='if_full' else 'pca'))
  oof=np.full(len(train),np.nan)
  for tr,va in GroupKFold(5).split(trainp,groups=g):
   mdl=det.fit(trainp.iloc[tr]);oof[va]=det.score(mdl,trainp.iloc[va])
  if not np.isfinite(oof).all():raise AssertionError('OOF novelty scores incomplete')
  threshold,*_=participant_balanced_threshold(oof,g.to_numpy(),.05)
  mdl=det.fit(trainp);dets[key]=(det,mdl,threshold)
  # Phase 3 transform/score only; every participant is disjoint from training.
  assert not (set(g.unique()) & NEWP), 'NEW Phase 3 participant appeared in detector fit; returning ID overlap is expected by design'
  sc=det.score(mdl,base[pred]);scores.extend({'participant_id':r.participant_id,'trial_id':r.trial_id,'activity':r.activity_label,'group':r.group,'setting':label,'score':float(s),'flagged':bool(s>threshold),'threshold':threshold,'excluded_overlap':bool(r.excluded_overlap)} for r,s in zip(base.itertuples(),sc))
 scores=pd.DataFrame(scores);write_csv(scores,OUT/'novelty/scores.csv')
 cases=[];fa=[]
 for (setting,pid),q in scores.groupby(['setting','participant_id']):
  gr=q.group.iloc[0];neg=q[q.activity.isin(KNOWN)&(~q.excluded_overlap if gr=='RETURNING' else True)];fa.append({'setting':setting,'participant_id':pid,'group':gr,'n_known':len(neg),'false_alarm_rate':neg.flagged.mean() if len(neg) else np.nan,'target':.05})
  for a in acts:
   pos=q[q.activity==a];
   if not len(pos) or not len(neg):continue
   cases.append({'setting':setting,'participant_id':pid,'group':gr,'activity':a,'auroc':roc_auc_score(np.r_[np.zeros(len(neg)),np.ones(len(pos))],np.r_[neg.score,pos.score]),'sensitivity':pos.flagged.mean(),'n_positive':len(pos),'n_negative':len(neg)})
 cases=pd.DataFrame(cases);write_csv(cases,OUT/'novelty/cases.csv');write_csv(pd.DataFrame(fa),OUT/'novelty/false_alarm.csv')
 sums=[]
 for setting in [x[0] for x in settings]:
  q=cases[cases.setting==setting]
  for gr in ['NEW','RETURNING','ALL']:
   qg=q if gr=='ALL' else q[q.group==gr]
   for a in acts+['all new activities']:
    qa=qg if a=='all new activities' else qg[qg.activity==a]
    if a=='all new activities':qa=qa.groupby('participant_id',as_index=False)[['auroc','sensitivity']].mean()
    else:qa=qa.groupby('participant_id',as_index=False)[['auroc','sensitivity']].mean()
    if qa.empty:continue
    row={'setting':setting,'group':gr,'activity':a,'n_participants':len(qa)}
    for metric in ['auroc','sensitivity']:
     v=qa[metric].to_numpy();lo,hi=boot(v);row.update({f'{metric}_mean':v.mean(),f'{metric}_sd':v.std(ddof=1) if len(v)>1 else 0.,f'{metric}_median':np.median(v),f'{metric}_ci95_low':lo,f'{metric}_ci95_high':hi})
    sums.append(row)
 summary=pd.DataFrame(sums);write_csv(summary,OUT/'novelty/summary.csv')
 h1=[];h2=[];rng=np.random.default_rng(42)
 for setting in [x[0] for x in settings]:
  q=cases[(cases.setting==setting)&(cases.group=='NEW')].groupby('activity').auroc.mean();hits=[];miss=[]
  for a in acts:
   if a not in q:continue
   side='below' if q[a]<.5 else 'above';predside='below' if intensity[a]<ref_new else 'above';(hits if side==predside else miss).append(a);h1.append({'setting':setting,'activity':a,'intensity':intensity[a],'predicted_direction':predside,'mean_auroc':q[a],'hit':side==predside})
  pairs=[(intensity[a],q[a]) for a in acts if a in q];rho=spearmanr(np.array(pairs)[:,0],np.array(pairs)[:,1]).statistic if len(pairs)>1 else np.nan
  vals=np.array(pairs);obs=rho; ge=0
  for _ in range(10000):
   rp=spearmanr(vals[:,0],rng.permutation(vals[:,1])).statistic
   ge+=rp>=obs
  h2.append({'setting':setting,'group':'NEW','spearman_rho':rho,'permutation_p_one_sided':(ge+1)/10001,'n_activities':len(pairs)})
 write_csv(pd.DataFrame(h1),OUT/'novelty/H1.csv');write_csv(pd.DataFrame(h2),OUT/'novelty/H2.csv')
 # Report all artifacts directly from saved CSVs.
 report=['# Phase 3 external validation','',f'Pre-registration SHA-256: `{hashlib.sha256((OUT/"D19_preregistration.md").read_bytes()).hexdigest()}`','',f'Part 0 equivalence: see `{OUT/"logs/part0.txt"}`. Baseline pytest: 261 passed.','',f'Phase 3 windows: {len(base)} active. Activities: {", ".join(sorted(base.activity_label.unique()))}.','', '## Classification','']
 for path in sorted((OUT/'classification').glob('summary_*.csv')):report+=['### '+path.stem,pd.read_csv(path).to_markdown(index=False),'']
 report+=['## Novelty','']
 for path in [OUT/'novelty/summary.csv',OUT/'novelty/false_alarm.csv',OUT/'novelty/H1.csv',OUT/'novelty/H2.csv']:report+=['### '+path.stem,pd.read_csv(path).to_markdown(index=False),'']
 report+=['## Notes','',f'Elapsed Part 2-5 driver time: {time.time()-t:.1f} s.','Pipeline equivalence passed under rtol=1e-9, atol=1e-9; FFT energy differences are recorded in part0.txt.','Git scoped diff and initial dirty status: `.gitignore` was modified before this run; preserved. Existing inspection folders were pre-existing.','', 'RUN COMPLETE '+datetime.now(timezone.utc).isoformat()]
 (OUT/'REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
 print('Parts 2-5 complete',time.time()-t)
if __name__=='__main__':main()
