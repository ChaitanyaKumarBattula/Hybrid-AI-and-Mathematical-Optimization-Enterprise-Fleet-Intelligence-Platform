from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient
p=Path(__file__).resolve().parent
cells=[]
def md(s):cells.append(nb.v4.new_markdown_cell(s))
def code(s):cells.append(nb.v4.new_code_cell(s))
md('''# Enterprise Logistics Intelligence and Fleet Optimisation Platform
### ML-12 — Traffic Congestion Classification | Support Vector Machine
**By CHAITANYA KUMAR BATTULA**

The platform combines predictive models with traditional AI, routing and constrained optimisation to support fleet planning. This module classifies anticipated downstream congestion into low, moderate and high categories using departure context and upstream observations. The records are programmatically generated for operational simulation, not measured traffic. This is an advisory prototype.

## Contents
- [1. Algorithm](#1.-Algorithm)
- [2. Data and variables](#2.-Data-and-variables)
- [3. Exploratory analysis](#3.-Exploratory-analysis)
- [4. Training and tuning](#4.-Training-and-tuning)
- [5. Held-out evaluation](#5.-Held-out-evaluation)
- [6. Explainability and scenarios](#6.-Explainability-and-scenarios)
- [7. Persistence and limitations](#7.-Persistence-and-limitations)''')
md(r'''## 1. Algorithm
SVM seeks a maximum-margin separating surface. Soft-margin optimisation minimises $\frac12\|w\|^2+C\sum_i\xi_i$ subject to margin constraints. RBF kernel $K(x,z)=\exp(-\gamma\|x-z\|^2)$ enables nonlinear boundaries. SVC uses one-versus-one multiclass classification. Scaling prevents arbitrary units from dominating distance. C controls error penalties; gamma controls locality. Kernel training may scale quadratically or worse, motivating bounded data and cache. Class weighting addresses uneven class frequencies.''')
code('''import engine as e
import pandas as pd, numpy as np, matplotlib.pyplot as plt, joblib, json
from scipy.stats import kruskal
from IPython.display import display, Image
plt.rcParams.update({'figure.dpi':110,'axes.spines.top':False,'axes.spines.right':False})
from pathlib import Path
out=Path('CHARTS'); out.mkdir(exist_ok=True)
def show(fig,name):
 fig.tight_layout(); fig.savefig(out/(name+'.png'),bbox_inches='tight'); plt.close(fig); display(Image(filename=str(out/(name+'.png'))))
fig,ax=plt.subplots(figsize=(10,2)); ax.axis('off')
for i,t in enumerate(['Upstream inputs','Impute + scale','RBF SVC','Congestion class']):
 ax.text(.12+i*.25,.5,t,ha='center',va='center',bbox=dict(boxstyle='round',facecolor='#d9f0ed',edgecolor='#197b83'),transform=ax.transAxes)
 if i<3: ax.annotate('',xy=(.25+i*.25,.5),xytext=(.21+i*.25,.5),xycoords='axes fraction',arrowprops={'arrowstyle':'->'})
show(fig,'architecture')''')
md('''## 2. Data and variables
Departure hour: local hour; historical speed: km/h; upstream occupancy: fraction of sensor time occupied; upstream flow: vehicles/hour; incident and rain indicators: binary; road type: categorical. Target: downstream congestion class, derived from a latent traffic index, incident/weather contributions and noise. Trip IDs and timestamps identify records and splits only. Missing source traffic index is replaced by 0.45 for generation, not used as a predictor. No actual travel time or target-generating traffic index is available to the estimator. Chronological train/validation/test partitions inherit ML01 boundaries. Imputation and encoding are fitted only on training data.''')
code('''a,b,c=[e.read(k) for k in ['train','validation','test']]
display(pd.read_csv(e.D/'DATA_DICTIONARY.csv')); display(a.describe(include='all').T); display(a.isna().sum().rename('missing'))
fig,ax=plt.subplots(); a[e.Y].value_counts().reindex(e.LABELS).plot.bar(ax=ax,color=['#288a82','#dda74b','#c35458']); ax.set_ylabel('Training records'); show(fig,'classes')''')
md('''## 3. Exploratory analysis
Training-only exploration: Spearman correlations describe monotonic X–X associations. Boxplots compare each numeric feature across the target classes. Kruskal–Wallis tests compare distributions (exploratory, unadjusted p-values; dependence and generator design limit inference). Associations do not establish causality.''')
code('''fig,ax=plt.subplots(figsize=(7,5)); corr=a[e.N].corr(method='spearman'); im=ax.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm'); ax.set_xticks(range(len(e.N)),e.N,rotation=45,ha='right'); ax.set_yticks(range(len(e.N)),e.N); fig.colorbar(im); show(fig,'correlation')
fig,axs=plt.subplots(2,3,figsize=(11,6)); rows=[]
for f,ax in zip(e.N,axs.flat):
 groups=[a.loc[a[e.Y]==k,f].dropna() for k in e.LABELS]; ax.boxplot(groups,tick_labels=e.LABELS); ax.set_title(f); stat,p=kruskal(*groups); rows.append((f,stat,p))
show(fig,'feature_target'); display(pd.DataFrame(rows,columns=['feature','H','unadjusted_p']))''')
md('''## 4. Training and tuning
Three configurations are compared on validation macro F1. The learning curve uses fixed random training subsets. Training is provided by the shared engine; set RETRAIN=True for a fresh local run. Saved supplied results are displayed by default. The logistic baseline uses the same preprocessing and balanced class weighting.''')
code('''RETRAIN=False
if RETRAIN: e.train('local')
m=e.verify('local' if RETRAIN else 'supplied'); display(pd.DataFrame(m['tuning'])); print(m['selected'],m['seconds'])
fig,ax=plt.subplots(); l=pd.DataFrame(m['learning']); ax.plot(l.records,l.macro_f1,'o-',color='#197b83'); ax.set(xlabel='Training records',ylabel='Validation macro F1'); show(fig,'learning')''')
md('''## 5. Held-out evaluation
Macro F1 weights classes equally; balanced accuracy averages class recall. Overall accuracy can hide minority-class errors. Confusion matrix rows are actual labels and columns are predicted labels. The test period was not used for hyperparameter selection.''')
code('''display(pd.DataFrame(m['test']['report']).T)
fig,ax=plt.subplots(); z=np.array(m['test']['confusion']); im=ax.imshow(z,cmap='Blues'); ax.set_xticks(range(3),e.LABELS); ax.set_yticks(range(3),e.LABELS); ax.set(xlabel='Predicted',ylabel='Actual');
for i in range(3):
 for j in range(3): ax.text(j,i,z[i,j],ha='center',va='center')
show(fig,'confusion')
fig,ax=plt.subplots(); pd.DataFrame({k:{v:m[k][v] for v in ['accuracy','macro_f1','balanced_accuracy']} for k in ['baseline','test']}).plot.bar(ax=ax,color=['#a0aec0','#197b83']); ax.set_ylim(0,1); show(fig,'baseline')''')
md('''## 6. Explainability and scenarios
Permutation importance on validation measures macro F1 decrease, not causal influence. Negative importance can occur due to sampling variation. Scenario changes illustrate model sensitivity; they do not prove causal effects.''')
code('''fig,ax=plt.subplots(); pd.DataFrame(m['importance']).set_index('feature').f1_drop.sort_values().plot.barh(ax=ax,color='#197b83'); show(fig,'importance')
model=joblib.load(e.S/('local' if RETRAIN else 'supplied')/'pipeline.joblib'); x=pd.concat([b[e.F].iloc[[0]]]*3,ignore_index=True); x['upstream_occupancy']=[.15,.45,.85]; x['upstream_flow']=[450,850,1100]; x['incident_indicator']=[0,0,1]; x['prediction']=model.predict(x[e.F]); display(x)''')
md('''## 7. Persistence and limitations
The saved pipeline includes preprocessing and estimator; use only trusted artifacts. Verification checks hashes and held-out macro F1. This model has no calibrated probabilities and must not drive safety-critical decisions. Real sensor validation, feature ablation, SHAP, road network integration and Windows verification remain pending. The dataset generator requires ML01 as source; packaged datasets allow independent training without regeneration.''')
code('''print('Saved model SHA256:',m['model_sha256']); print('Support vectors:',m['support_vectors']); print('Independent test:',m['test']['macro_f1'])''')
n=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}}); NotebookClient(n,timeout=120,resources={'metadata':{'path':str(p)}}).execute(); nb.write(n,p/'ML12_Traffic_Congestion.ipynb')
