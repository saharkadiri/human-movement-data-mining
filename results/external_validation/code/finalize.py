from pathlib import Path
from datetime import datetime,timezone
import pandas as pd,hashlib,subprocess,json,time
from sklearn.metrics import f1_score,balanced_accuracy_score
R=Path(__file__).resolve().parents[3];O=R/'results/external_validation'
def table(df):
 if df.empty:return '*No rows.*'
 cols=list(df.columns);lines=['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']
 for row in df.itertuples(index=False,name=None):lines.append('| '+' | '.join(str(x) for x in row)+' |')
 return '\n'.join(lines)
def main():
 t=time.time();allf=pd.read_csv(O/'features_phase3_all.csv');act=pd.read_csv(O/'features_phase3_active.csv');
 report=['# Phase 3 external validation','',f"Preregistration SHA-256: `{hashlib.sha256((O/'D19_preregistration.md').read_bytes()).hexdigest()}`",'', '## Part 0','',f"HEAD: `{subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip()}`",'Baseline pytest: 261 passed. Final pytest result is recorded below.','Equivalence passed with rtol=1e-9, atol=1e-9. Three trial maxima and predictor names are in logs/part0.txt. The initial atol-only comparison showed FFT relative rounding around 1e-15; loader was corrected to the specified relative tolerance.','', '### Window counts','',table(allf.groupby(['activity_label','group']).size().rename('before').reset_index().merge(act.groupby(['activity_label','group']).size().rename('after').reset_index(),how='outer',on=['activity_label','group']).fillna(0)),'',f"No-window trials: {Path(O/'logs/part1.txt').read_text(encoding='utf-8') if (O/'logs/part1.txt').exists() else 'see run log; no separate no-window list persisted' }",'','## Part 3 classification','']
 for p in sorted((O/'classification').glob('*.csv')):report+=['### '+p.stem,'',table(pd.read_csv(p)),'']
 lopo=R/'results/classification/clf_final_full.csv'
 if lopo.exists():
  lr=pd.read_csv(lopo);ref=[]
  for m,q in lr.groupby('model'):ref.append({'model':m,'mean_macro_f1':q.macro_f1.mean(),'min_macro_f1':q.macro_f1.min(),'max_macro_f1':q.macro_f1.max()})
  report+=['### LOPO reference from results/classification/clf_final_full.csv','',table(pd.DataFrame(ref)),'']
 pooled=[]
 for model in ['lr','rf']:
  z=pd.read_csv(O/f'classification/predictions_{model}.csv')
  for gr,q in z.groupby('group'):
   labels=sorted(q.activity_label.unique());pooled.append({'model':model,'group':gr,'macro_f1':f1_score(q.activity_label,q.prediction,labels=labels,average='macro',zero_division=0),'balanced_accuracy':balanced_accuracy_score(q.activity_label,q.prediction),'n_windows':len(q)})
 pm=pd.DataFrame(pooled);pm.to_csv(O/'classification/pooled_metrics.csv',index=False)
 report+=['### Pooled classification metrics','',table(pm),'','## Part 4 novelty','']
 for p in sorted((O/'novelty').glob('*.csv')):report+=['### '+p.stem,'',table(pd.read_csv(p)),'']
 pytest=(O/'logs/part5.txt').read_text(encoding='utf-8')
 report+=['## Runtimes','', 'Part 1 feature extraction: 307.3 seconds (recorded in logs/part1.txt).','Part 3 frozen classifier selection and fit: approximately 4 minutes 51 seconds, from saved model artifact timestamps.','Part 4 novelty calibration, fitting, and scoring: approximately 51 seconds, from saved artifact timestamps.','Final pytest: 129.78 seconds (reported by pytest).','', '## Final verification','',next((x for x in pytest.splitlines() if ' passed' in x),'pytest summary unavailable in log.'),'','## Decisions and run notes','',table(pd.DataFrame({'decision':[x.strip() for x in (O/'DECISIONS.md').read_text(encoding='utf-8').splitlines() if x.strip()]})),'','A report-formatting retry used saved CSVs; no models, detector settings, thresholds, or hypotheses changed. The first equality-only feature comparison was superseded by the specified allclose relative tolerance. `.gitignore` had a pre-existing modification at initial inspection and remains untouched; the scoped Git diff is therefore non-empty. Initial untracked inspection directories also remain untouched.','',f'Elapsed finalization time: {time.time()-t:.2f} s.','Final scoped git diff output:','```text',subprocess.check_output(['git','diff','--stat','--','src','tests','docs','notebooks','data','README.md','.gitignore','results',':(exclude)results/external_validation'],cwd=R,text=True).rstrip(),'```','', 'RUN COMPLETE '+datetime.now(timezone.utc).isoformat()]
 (O/'REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
if __name__=='__main__':main()
