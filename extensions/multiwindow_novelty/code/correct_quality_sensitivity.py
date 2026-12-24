from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
# Provenance only: quality_scan.csv and the full score tables were not kept,
# so this script documents the F2 check but cannot be rerun as is.
OUT = ROOT / 'extensions/multiwindow_novelty/data_quality'

def bootstrap(x, seed=42, n=2000):
    x=np.asarray(x,dtype=float); rng=np.random.default_rng(seed)
    vals=x[rng.integers(0,len(x),(n,len(x)))].mean(axis=1)
    return np.percentile(vals,[2.5,97.5])

def summarize(df, name):
    out=[]
    for keys,g in list(df.groupby(['setting','m','activity'])) + [(('all settings placeholder',0,'all_activities'),None)]:
        if g is None: continue
        for metric in ['auroc','sensitivity','false_alarm_rate']:
            x=g.groupby('participant')[metric].mean().dropna().to_numpy()
            ci=bootstrap(x) if len(x) else [np.nan,np.nan]
            out.append(dict(state=name,setting=keys[0],m=keys[1],activity=keys[2],metric=metric,
                            n_participants=len(x),mean=x.mean() if len(x) else np.nan,ci95_low=ci[0],ci95_high=ci[1]))
    for (setting,m),g in df.groupby(['setting','m']):
        for metric in ['auroc','sensitivity','false_alarm_rate']:
            x=g.groupby('participant')[metric].mean().dropna().to_numpy();ci=bootstrap(x) if len(x) else [np.nan,np.nan]
            out.append(dict(state=name,setting=setting,m=m,activity='all_activities',metric=metric,
                            n_participants=len(x),mean=x.mean() if len(x) else np.nan,ci95_low=ci[0],ci95_high=ci[1]))
    return pd.DataFrame(out)

def clf_metrics(part, labels):
    y=part.activity_label_true; yp=part.activity_label_pred
    pr,re,f1,_=precision_recall_fscore_support(y,yp,labels=labels,average='macro',zero_division=0)
    wf=precision_recall_fscore_support(y,yp,average='weighted',zero_division=0)[2]
    return dict(n_windows=len(part),accuracy=accuracy_score(y,yp),macro_precision=pr,macro_recall=re,macro_f1=f1,weighted_f1=wf,labels=';'.join(labels))

def main():
    q=pd.read_csv(OUT/'quality_scan.csv')
    # A trial belongs to F2 if at least one gyro channel has an absolute mean >100.
    ft=q.groupby(['participant','trial_id','activity'],as_index=False).agg(fault=('absolute_trial_mean',lambda x:bool((x>100).any())))
    f2=set(map(tuple,ft.loc[ft.fault,['participant','trial_id']].to_numpy()))
    # Clipping with normal mean is a sensor-range finding, not a fault.
    q['fault']=q.absolute_trial_mean>100
    clipped=q[(q.saturation_share>.20)&(~q.fault)]
    clip_trials=clipped.groupby(['participant','trial_id','activity'],as_index=False).agg(
        channels=('channel',lambda x:', '.join(sorted(x))),max_saturation=('saturation_share','max'))
    clip_trials['speed_tag']=clip_trials.trial_id.str.extract(r'(?i)(slow|fast|\d[.-]\d)',expand=False).fillna('not encoded')
    clip_trials.to_csv(OUT/'quality_f2_clipped_not_faulty_trials.csv',index=False,encoding='utf-8')
    ft[ft.fault].to_csv(OUT/'quality_f2_fault_trials.csv',index=False,encoding='utf-8')
    feat=pd.read_csv(ROOT/'data/features/features_v2.csv',usecols=['window_id','participant_id','trial_id'])
    fw=feat[feat.apply(lambda r:(r.participant_id,r.trial_id) in f2,axis=1)]
    fw.rename(columns={'participant_id':'participant','window_id':'window_id'})[['window_id','participant','trial_id']].to_csv(OUT/'quality_f2_windows.csv',index=False,encoding='utf-8')

    scores=pd.read_csv(OUT/'per_window_scores.csv')
    cases=[]; after=[]
    for (cid,pid,s,m),g in scores.groupby(['case_id','participant','setting','m'],sort=False):
        unk=g.is_unknown.to_numpy(bool); sc=g.score.to_numpy(float); thr=float(g.threshold.iloc[0]); act=cid.split('__',1)[1]
        cases.append(dict(case_id=cid,participant=pid,activity=act,setting=s,m=m,
            auroc=roc_auc_score(unk.astype(int),sc) if unk.any() and (~unk).any() else np.nan,
            sensitivity=float((sc[unk]>thr).mean()) if unk.any() else np.nan,
            false_alarm_rate=float((sc[~unk]>thr).mean()) if (~unk).any() else np.nan))
        keep=~g.apply(lambda r:(r.participant,r.trial_id) in f2,axis=1).to_numpy(bool)
        gg=g.loc[keep];u=gg.is_unknown.to_numpy(bool);z=gg.score.to_numpy(float)
        after.append(dict(case_id=cid,participant=pid,activity=act,setting=s,m=m,
            auroc=roc_auc_score(u.astype(int),z) if u.any() and (~u).any() else np.nan,
            sensitivity=float((z[u]>thr).mean()) if u.any() else np.nan,
            false_alarm_rate=float((z[~u]>thr).mean()) if (~u).any() else np.nan,
            threshold=thr,n_test_removed=int((~keep).sum()),n_unknown_remaining=int(u.sum()),n_known_remaining=int((~u).sum())))
    before=pd.DataFrame(cases); after=pd.DataFrame(after)
    before.to_csv(OUT/'quality_f2_novelty_case_metrics_before.csv',index=False,encoding='utf-8')
    after.to_csv(OUT/'quality_f2_novelty_case_metrics_after.csv',index=False,encoding='utf-8')
    pd.concat([summarize(before,'before_F2'),summarize(after,'after_F2')]).to_csv(OUT/'quality_f2_novelty_summaries.csv',index=False,encoding='utf-8')
    b=before[before.participant=='BT01'].merge(after[after.participant=='BT01'],on=['case_id','participant','activity','setting','m'],suffixes=('_before','_after'))
    b.to_csv(OUT/'quality_f2_bt01_before_after.csv',index=False,encoding='utf-8')

    rows=[]
    for model,file in [('LR','clf_lr_full_predictions.csv'),('RF','clf_rf_full_predictions.csv')]:
        d=pd.read_csv(ROOT/'results/classification'/file); labs=sorted(d.activity_label_true.unique())
        d['f2']=d.apply(lambda r:(r.participant_id,r.trial_id) in f2,axis=1)
        for scope,sub in [('pooled',d),('BT01',d[d.participant_id=='BT01'])]:
            for state,part in [('before',sub),('after_F2',sub[~sub.f2])]:
                # For BT01 after-F2, use only labels present after removal, as requested.
                labels=sorted(part.activity_label_true.unique()) if scope=='BT01' and state=='after_F2' else labs
                rows.append(dict(model=model,scope=scope,state=state,**clf_metrics(part,labels)))
    pd.DataFrame(rows).to_csv(OUT/'quality_f2_classification_sensitivity.csv',index=False,encoding='utf-8')
    print(f'F2 trials={len(f2)} windows={len(fw)} clipped_nonfault_trials={len(clip_trials)}')
    print(pd.read_csv(OUT/'quality_f2_classification_sensitivity.csv').to_string(index=False))

if __name__=='__main__': main()
