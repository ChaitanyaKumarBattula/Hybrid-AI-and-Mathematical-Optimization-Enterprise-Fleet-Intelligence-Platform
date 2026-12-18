from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient
p=Path(__file__).resolve().parent; cells=[]
def md(s):cells.append(nb.v4.new_markdown_cell(s))
def code(s):cells.append(nb.v4.new_code_cell(s))
md('''# Enterprise Logistics Intelligence and Fleet Optimisation Platform
## ML16 — Abnormal Fuel Consumption | Local Outlier Factor
**By CHAITANYA KUMAR BATTULA**

The platform combines predictive intelligence, traditional AI and constrained optimisation for fleet operations. This module identifies unusual observed fuel consumption relative to similar trips. Alerts support inspection, not automatic accusations or diagnosis. Records are programmatically generated, linked to ML04, with controlled fuel perturbations.

## Contents
1. [Algorithm and mathematics](#algorithm)
2. [Dataset and statistics](#data)
3. [Training and tuning](#training)
4. [Held-out evaluation](#evaluation)
5. [Explainability and robustness](#explainability)
6. [Persistence and limitations](#persistence)''')
md(r'''<a id="algorithm"></a>
## 1. Algorithm and mathematics
For observation $p$, let $N_k(p)$ be its nearest neighbors and $d_k(o)$ the k-distance of neighbor $o$. Reachability distance is $\max(d_k(o),d(p,o))$. Local reachability density is the reciprocal of mean reachability distance. LOF compares neighborhood density to the observation's density:
$$LOF_k(p)=\frac{1}{|N_k(p)|}\sum_{o\in N_k(p)}\frac{LRD_k(o)}{LRD_k(p)}.$$
Values near one usually indicate similar density; larger values indicate relative isolation. Novelty mode scores unseen observations only. Imputation and standardisation are fitted on training data; labels are not features. Validation labels select neighborhood size and threshold, so the overall selection procedure is label-informed. Unlike ML06 Isolation Forest, LOF estimates local density rather than random partition depth.''')
code('''import engine as e
import numpy as np,pandas as pd,matplotlib.pyplot as plt,joblib,json
from pathlib import Path
from IPython.display import display,Image
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_curve,precision_recall_curve,ConfusionMatrixDisplay
r=Path('RESULTS/supplied'); meta=json.loads((r/'metrics.json').read_text())
plt.rcParams.update({'figure.dpi':110,'axes.spines.top':False,'axes.spines.right':False})
def show(fig,name):
 fig.tight_layout();f=Path('CHARTS')/(name+'.png');fig.savefig(f,bbox_inches='tight');plt.close(fig);display(Image(filename=str(f)))
fig,ax=plt.subplots(figsize=(10,2));ax.axis('off')
for i,t in enumerate(['Trip fuel rate','Scale features','Nearest neighbors','Density ratio','Alert']):
 ax.text(.1+i*.2,.5,t,ha='center',bbox=dict(boxstyle='round',fc='#dcebea'))
 if i<4:ax.annotate('',(.24+i*.2,.5),(.17+i*.2,.5),arrowprops=dict(arrowstyle='->'))
show(fig,'01_architecture')''')
md('''<a id="data"></a>
## 2. Dataset and statistical investigation
Eight numerical features describe fuel rate and operational context. Trip ID and date are identifiers, not model inputs. Event flags and event types are retained only for evaluation and validation selection. Chronological holdout has a higher injected event prevalence. Statistical tests are descriptive, not evidence of real fleet behavior; observations may be dependent.''')
code('''a,b,c=map(e.read,['train','validation','test']);display(pd.read_csv('DATASETS/DATA_DICTIONARY.csv'));display(a[e.X].describe());display(a.isna().sum());display(pd.DataFrame({'records':[len(a),len(b),len(c)],'event_fraction':[x[e.Y].mean() for x in [a,b,c]]},index=['train','validation','test']))
fig,ax=plt.subplots(figsize=(9,6));im=ax.imshow(a[e.X].corr(method='spearman'),vmin=-1,vmax=1,cmap='coolwarm');ax.set_xticks(range(len(e.X)),e.X,rotation=70,ha='right');ax.set_yticks(range(len(e.X)),e.X);fig.colorbar(im);show(fig,'02_correlation')
fig,ax=plt.subplots(figsize=(8,4));a.boxplot(column=e.X[0],by='event_type',ax=ax,showfliers=False);fig.suptitle('');show(fig,'03_fuel_by_event')
fig,ax=plt.subplots(figsize=(8,4));ax.scatter(a.distance_km,a.fuel_per_100km,c=a[e.Y],s=5,alpha=.25);ax.set(xlabel='Distance km',ylabel='Fuel litres/100km');show(fig,'04_fuel_distance')
for f in e.X:
 x=a.loc[a[e.Y]==1,f].dropna();y=a.loc[a[e.Y]==0,f].dropna();u=mannwhitneyu(x,y);print(f,'p=',u.pvalue,'rank biserial=',2*u.statistic/(len(x)*len(y))-1)''')
md('''<a id="training"></a>
## 3. Training and tuning
Compare 15, 30 and 60 neighbors by validation average precision. Choose threshold by maximum validation F2, emphasizing recall. The baseline uses absolute fuel-rate deviation from training median divided by MAD. No test observations participate in fitting or selection. Run `python engine.py train --source local` to repeat the full training and experiments; the notebook reads supplied evidence by default.''')
code('''t=pd.read_csv(r/'tuning.csv');l=pd.read_csv(r/'learning_curve.csv');h=pd.read_csv(r/'thresholds.csv');display(t);display(l);print('Selected neighbors',meta['neighbors'],'Threshold',meta['threshold'])
for df,x,y,name in [(t,'neighbors','validation_ap','05_tuning'),(l,'records','validation_ap','06_learning'),(h,'threshold','f2','07_threshold')]:
 fig,ax=plt.subplots(figsize=(7,4));ax.plot(df[x],df[y],marker='o');ax.set(xlabel=x,ylabel=y);show(fig,name)''')
md('''<a id="evaluation"></a>
## 4. Independent evaluation
Average precision summarizes the precision–recall ranking; ROC-AUC summarizes ranking discrimination. Threshold metrics evaluate a fixed policy. Scores are not probabilities. Higher test prevalence affects precision.''')
code('''pred=pd.read_csv(r/'predictions.csv');display(pd.DataFrame([meta['test'],meta['baseline']],index=['LOF','MAD']));display(pd.read_csv(r/'event_breakdown.csv'))
fig,ax=plt.subplots(figsize=(6,5));ConfusionMatrixDisplay(np.array(meta['test']['confusion_matrix'])).plot(ax=ax,colorbar=False);show(fig,'08_confusion')
for curve,name in [(roc_curve,'09_roc'),(precision_recall_curve,'10_pr')]:
 fig,ax=plt.subplots(figsize=(7,4));
 for s in ['score','baseline_score']:
  x,y,_=curve(pred[e.Y],pred[s]);ax.plot(x,y,label=s) if curve==roc_curve else ax.plot(y,x,label=s)
 ax.set(xlabel='False positive rate' if curve==roc_curve else 'Recall',ylabel='True positive rate' if curve==roc_curve else 'Precision');ax.legend();show(fig,name)
fig,ax=plt.subplots(figsize=(8,4));
for k,g in pred.groupby('event_type'):ax.hist(g.score,bins=40,alpha=.5,label=k)
ax.axvline(meta['threshold'],ls='--');ax.legend();show(fig,'11_scores')''')
md('''<a id="explainability"></a>
## 5. Explainability and robustness
Permutation importance measures validation AP degradation; ablation refits without one feature. These are not causal effects. The scenario varies observed fuel rate while holding trip context fixed; a non-monotonic response is possible for local density methods.''')
code('''imp=pd.read_csv(r/'importance.csv');ab=pd.read_csv(r/'ablation.csv');display(imp);display(ab)
for df,x,y,name in [(imp,'feature','importance','12_permutation'),(ab,'removed','validation_ap','13_ablation')]:
 fig,ax=plt.subplots(figsize=(8,5));df.set_index(x)[y].sort_values().plot.barh(ax=ax);show(fig,name)
m=joblib.load(e.ROOT/'SAVED_MODELS/ML16/supplied/pipeline.joblib');row=c[e.X].iloc[[0]].copy();grid=pd.concat([row]*21,ignore_index=True);grid[e.X[0]]=row[e.X[0]].iloc[0]*np.linspace(.35,2.1,21);s=e.scores(m,grid);fig,ax=plt.subplots(figsize=(7,4));ax.plot(grid[e.X[0]],s);ax.axhline(meta['threshold'],ls='--');ax.set(xlabel='Fuel litres/100km',ylabel='Anomaly score');show(fig,'14_sensitivity');row['traffic_index']=np.nan;print('Missing traffic score',e.scores(m,row))''')
md('''<a id="persistence"></a>
## 6. Persistence and limitations
The saved pipeline includes fitted imputer, scaler and neighbor reference set. Verify hashes before loading trusted joblib files. Training includes unlabelled injected anomalies; these can form dense groups and escape detection. Alerts are advisory. Real telemetry validation, drift monitoring, contextual residual comparison, Windows execution and production integration are pending.''')
code('''e.verify('supplied');print('Training seconds:',meta['seconds'],'Artifact bytes:',meta['artifact_bytes'])''')
n=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}});NotebookClient(n,timeout=120,resources={'metadata':{'path':str(p)}}).execute();nb.write(n,p/'ML16_Abnormal_Fuel_Consumption.ipynb')
