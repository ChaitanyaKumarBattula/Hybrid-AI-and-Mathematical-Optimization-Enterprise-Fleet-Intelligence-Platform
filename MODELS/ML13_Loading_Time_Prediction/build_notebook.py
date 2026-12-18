from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient
p=Path(__file__).resolve().parent; cells=[]
def md(s):cells.append(nb.v4.new_markdown_cell(s))
def code(s):cells.append(nb.v4.new_code_cell(s))
md('''# Enterprise Logistics Intelligence and Fleet Optimisation Platform
### ML-13 — Loading Time Prediction | Extra Trees Regressor
**By CHAITANYA KUMAR BATTULA**

The project combines predictive intelligence, traditional AI and constrained optimisation for fleet planning. This module estimates depot loading and queue duration before departure, supporting staff allocation and realistic dispatch schedules. Data are programmatically generated operational simulations, not commercial measurements.

## Contents
- [1. Algorithm](#algorithm)
- [2. Data](#data)
- [3. Exploratory analysis](#eda)
- [4. Training and tuning](#training)
- [5. Evaluation](#evaluation)
- [6. Explainability](#explain)
- [7. Persistence](#persistence)''')
md(r'''<a id="algorithm"></a>
## 1. Algorithm and mathematical foundation
Extra Trees constructs an ensemble of highly randomised regression trees. At each node, candidate thresholds are drawn randomly for selected features and the split reducing squared error most is selected. The leaf prediction is the mean of its training targets. The ensemble predicts $\hat y(x)=T^{-1}\sum_{t=1}^T h_t(x)$. Random thresholds reduce correlation among trees, trading bias for variance. Unlike ordinary Random Forest, the default Extra Trees implementation uses the full training set rather than bootstrap samples. Depth and minimum leaf size control complexity; more trees increase inference cost. Predictions are bounded by training target ranges, so extrapolation is limited.''')
code('''import engine as e
import pandas as pd, numpy as np, matplotlib.pyplot as plt, joblib
from scipy.stats import spearmanr,kruskal
from IPython.display import display,Image
from pathlib import Path
plt.rcParams.update({'figure.dpi':110,'axes.spines.top':False,'axes.spines.right':False})
out=Path('CHARTS');out.mkdir(exist_ok=True)
def show(fig,name):
 fig.tight_layout();fig.savefig(out/(name+'.png'),bbox_inches='tight');plt.close(fig);display(Image(filename=str(out/(name+'.png'))))
fig,ax=plt.subplots(figsize=(10,3));ax.axis('off');ax.text(.1,.5,'Inputs + imputation',ha='center',bbox=dict(boxstyle='round',fc='#d9f0ed'))
for y in [.2,.5,.8]:
 ax.annotate('Randomised tree',xy=(.43,y),xytext=(.27,.5),arrowprops=dict(arrowstyle='->'),ha='center');ax.annotate('',xy=(.81,.5),xytext=(.61,y),arrowprops=dict(arrowstyle='->'))
ax.text(.9,.5,'Mean duration',ha='center',bbox=dict(boxstyle='round',fc='#d9f0ed'));show(fig,'architecture')''')
md('''<a id="data"></a>
## 2. Data and variables
20,000 records inherit the chronological ML01 trip partitions. Parcel count and total weight quantify workload, load fraction represents capacity utilisation, staff count represents available labour, queue length represents vehicles ahead, departure hour represents scheduling context, and vehicle, depot and handling types encode operational differences. Target is loading plus waiting minutes, generated using nonlinear workload/staff relationships, depot offsets, handling factors and heteroscedastic noise. Identifiers and timestamps are excluded. Missing inputs are deliberately included and imputed using training-only statistics. The generator needs ML01 but packaged datasets suffice for standalone training.''')
code('''a,b,c=[e.read(k) for k in ['train','validation','test']];display(pd.read_csv(e.D/'DATA_DICTIONARY.csv'));display(a.describe(include='all').T);display(a.isna().sum().rename('missing'))
fig,ax=plt.subplots();a[e.Y].hist(bins=40,ax=ax,color='#197b83');ax.set(xlabel='Loading minutes',ylabel='Count');show(fig,'distribution')''')
md('''<a id="eda"></a>
## 3. Exploratory and statistical analysis
Use training records only for investigation. Spearman coefficients quantify monotonic associations, not causal effects. Kruskal–Wallis compares target distributions by categorical group. P-values are exploratory, unadjusted and influenced by data-generation assumptions. Relationships may be confounded by workload and vehicle type.''')
code('''fig,ax=plt.subplots(figsize=(8,6));corr=a[e.N+[e.Y]].corr(method='spearman');im=ax.imshow(corr,cmap='coolwarm',vmin=-1,vmax=1);ax.set_xticks(range(len(corr)),corr.columns,rotation=45,ha='right');ax.set_yticks(range(len(corr)),corr.columns);fig.colorbar(im);show(fig,'correlation')
fig,axs=plt.subplots(2,3,figsize=(12,7));rows=[]
for f,ax in zip(e.N,axs.flat):
 z=a[[f,e.Y]].dropna();rho,p=spearmanr(z[f],z[e.Y]);rows.append((f,rho,p));ax.scatter(z[f],z[e.Y],s=3,alpha=.15);ax.set(xlabel=f,ylabel='minutes')
show(fig,'numeric_relationships');display(pd.DataFrame(rows,columns=['feature','rho','p']))
fig,axs=plt.subplots(1,3,figsize=(12,4));rows=[]
for f,ax in zip(e.C,axs):
 groups=[g[e.Y].values for _,g in a.groupby(f)];labels=list(a.groupby(f).groups);ax.boxplot(groups,tick_labels=labels,showfliers=False);ax.tick_params(axis='x',rotation=30);ax.set_title(f);rows.append((f,*kruskal(*groups)))
show(fig,'categorical_relationships');display(pd.DataFrame(rows,columns=['feature','statistic','p']))''')
md('''<a id="training"></a>
## 4. Training and tuning
Three bounded configurations are compared on validation MAE. Training sizes are varied to measure adequacy. Set RETRAIN=True for a fresh local run; supplied evidence is shown by default. Baselines are a fixed workload rule and training median. Neither uses test outcomes for fitting.''')
code('''RETRAIN=False
if RETRAIN:e.train('local')
source='local' if RETRAIN else 'supplied';m=e.verify(source);display(pd.DataFrame(m['tuning']));print(m['selected'],m['seconds'])
fig,ax=plt.subplots();l=pd.DataFrame(m['learning']);ax.plot(l.records,l.mae,'o-',color='#197b83');ax.set(xlabel='Training records',ylabel='Validation MAE (min)');show(fig,'learning')
fig,ax=plt.subplots();ax.bar(range(len(m['tuning'])),[x['mae'] for x in m['tuning']],color='#577ab0');ax.set(xlabel='Configuration index',ylabel='Validation MAE');show(fig,'tuning')''')
md('''<a id="evaluation"></a>
## 5. Independent evaluation
MAE measures typical absolute error; RMSE penalises large errors; R² measures explained variance relative to a constant test mean. Bias is predicted minus observed; p90 error describes tail performance. Evaluate the untouched chronological test period after configuration selection.''')
code('''model=joblib.load(e.S/source/'pipeline.joblib');pred=model.predict(c[e.F]);res=pred-c[e.Y];display(pd.DataFrame({k:m[k] for k in ['test','baseline','median_baseline','validation']}))
fig,ax=plt.subplots();ax.scatter(c[e.Y],pred,s=6,alpha=.3);lo=min(c[e.Y].min(),pred.min());hi=max(c[e.Y].max(),pred.max());ax.plot([lo,hi],[lo,hi],'--',color='firebrick');ax.set(xlabel='Observed minutes',ylabel='Predicted minutes');show(fig,'actual_predicted')
fig,axs=plt.subplots(1,2,figsize=(10,4));axs[0].hist(res,bins=40,color='#197b83');axs[0].set_xlabel('Residual minutes');axs[1].scatter(pred,res,s=5,alpha=.25);axs[1].axhline(0,color='firebrick');axs[1].set(xlabel='Predicted minutes',ylabel='Residual');show(fig,'residuals')
fig,ax=plt.subplots();pd.DataFrame({k:{j:m[k][j] for j in ['mae','rmse','p90_abs']} for k in ['baseline','test']}).plot.bar(ax=ax,color=['#a0aec0','#197b83']);ax.set_ylabel('Minutes');show(fig,'baseline')
seg=c.assign(error=abs(res)).groupby('handling_type').error.agg(['mean','count']);display(seg)''')
md('''<a id="explain"></a>
## 6. Explainability and scenarios
Validation permutation importance quantifies predictive dependence; correlated features may share importance. Native impurity importance can favour high-cardinality features. Partial dependence below varies staff count across a validation sample; correlated inputs and unrealistic combinations limit causal interpretation.''')
code('''fig,ax=plt.subplots();pd.DataFrame(m['importance']).set_index('feature').mae_increase.sort_values().plot.barh(ax=ax,color='#197b83');ax.set_xlabel('Validation MAE increase');show(fig,'importance')
fig,ax=plt.subplots();x=b[e.F].sample(250,random_state=13);vals=[]
for n in range(1,7):
 z=x.copy();z['staff_count']=n;vals.append(model.predict(z).mean())
ax.plot(range(1,7),vals,'o-',color='#197b83');ax.set(xlabel='Staff count',ylabel='Average predicted minutes');show(fig,'staff_sensitivity')
x=pd.concat([b[e.F].iloc[[0]]]*3,ignore_index=True);x['staff_count']=[1,3,6];x['queue_length']=[8,4,0];x['predicted_minutes']=model.predict(x[e.F]);display(x)''')
md('''<a id="persistence"></a>
## 7. Persistence and limitations
The saved joblib pipeline includes training-fitted preprocessing and estimator. Verify hashes and metrics before use; load trusted artifacts only. Positive training targets ensure positive tree averages. Commercial validation, unseen-depot evaluation, SHAP, feature ablation, hard training timeout and Windows execution remain pending. Operational simulations cannot establish actual depot performance.''')
code('''print('Saved SHA256:',m['model_sha256']);print('Verified positive held-out predictions:',bool(np.all(pred>0)))''')
n=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}});NotebookClient(n,timeout=120,resources={'metadata':{'path':str(p)}}).execute();nb.write(n,p/'ML13_Loading_Time_Prediction.ipynb')
