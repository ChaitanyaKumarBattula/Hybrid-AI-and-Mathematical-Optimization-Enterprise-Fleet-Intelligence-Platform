from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient
p=Path(__file__).resolve().parent; cells=[]
def md(s):cells.append(nb.v4.new_markdown_cell(s))
def code(s):cells.append(nb.v4.new_code_cell(s))
md('''# Enterprise Logistics Intelligence and Fleet Optimisation Platform
## ML-14 — Order Cancellation Prediction | LightGBM Classifier
**By CHAITANYA KUMAR BATTULA**

This platform combines predictive intelligence, traditional AI and constrained fleet optimisation. This module estimates the risk of cancellation before dispatch to support capacity planning and proactive order confirmation. Records are programmatically generated operational simulations, not commercial observations.

## Contents
1. [Algorithm and mathematics](#algorithm)
2. [Dataset and variables](#data)
3. [Statistical investigation](#eda)
4. [Training and tuning](#training)
5. [Independent evaluation](#evaluation)
6. [Explainability](#explain)
7. [Scenario testing and persistence](#persistence)''')
md(r'''<a id="algorithm"></a>
## 1. Algorithm and mathematics
LightGBM constructs an additive ensemble of decision trees, using histogram-based candidate splits and leaf-wise growth. For binary outcomes, $p=1/(1+e^{-F(x)})$ with $F(x)=F_0+\eta\sum_t h_t(x)$. Binary cross entropy is $-y\log p-(1-y)\log(1-p)$. Gradients and Hessians guide each new tree; number of leaves, minimum child samples and learning rate limit complexity. Leaf-wise growth can overfit small samples. Logistic regression is a useful simpler comparator. Neither algorithm establishes causality.''')
code('''import engine as e
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from scipy.stats import spearmanr,mannwhitneyu,chi2_contingency
from sklearn.metrics import RocCurveDisplay,PrecisionRecallDisplay,ConfusionMatrixDisplay
from sklearn.calibration import calibration_curve
from IPython.display import display,Image
from pathlib import Path
plt.rcParams.update({'figure.dpi':110,'axes.spines.top':False,'axes.spines.right':False})
def show(fig,name):
 fig.tight_layout();fig.savefig(Path('CHARTS')/(name+'.png'),bbox_inches='tight');plt.close(fig);display(Image(filename=str(Path('CHARTS')/(name+'.png'))))
fig,ax=plt.subplots(figsize=(10,2));ax.axis('off')
for i,s in enumerate(['Order features','Impute / encode','Histogram trees','Logistic probability','Risk threshold']):
 x=.1+i*.2;ax.text(x,.5,s,ha='center',bbox=dict(boxstyle='round',fc='#d9f0ed')); 
 if i<4:ax.annotate('',xy=(x+.13,.5),xytext=(x+.08,.5),arrowprops=dict(arrowstyle='->'))
show(fig,'architecture')''')
md('''<a id="data"></a>
## 2. Dataset and variables
25,000 records in chronological partitions. The target is cancellation before dispatch; the eleven input variables are available at order entry by construction. No actual cancellation time or post-outcome variable enters the features. Order value, quoted wait, historical cancellation proxy, stock availability, distance, order hour, tenure, payment confirmation, intake channel, payment method and priority represent different operational dimensions. The generated outcome includes nonlinear interactions and a final-period shift. Order IDs are independent of previous modules. Missing values are deliberately included. The data dictionary documents units and roles.''')
code('''a,b,c=[e.read(k) for k in ['train','validation','test']];display(pd.read_csv(e.D/'DATA_DICTIONARY.csv'));display(a.describe(include='all').T);display(a.isna().sum().rename('missing'))
fig,ax=plt.subplots();a[e.Y].value_counts().sort_index().plot.bar(ax=ax,color=['#2563eb','#ea580c']);ax.set(xlabel='Cancellation label',ylabel='Count');show(fig,'class_distribution')
fig,ax=plt.subplots();a.groupby(a.order_time.str[:7])[e.Y].mean().plot(ax=ax,marker='o');ax.set(ylabel='Cancellation fraction');show(fig,'monthly_rate')''')
md('''<a id="eda"></a>
## 3. Statistical investigation
Training-only Spearman correlations describe monotonic associations. Mann–Whitney U compares numeric feature distributions by outcome; rank-biserial effect sizes contextualise p-values. Chi-square tests examine categorical associations. These exploratory tests are unadjusted for multiplicity and reflect the data generation assumptions, not causal effects.''')
code('''fig,ax=plt.subplots(figsize=(9,7));corr=a[e.N+[e.Y]].corr(method='spearman');im=ax.imshow(corr,cmap='coolwarm',vmin=-1,vmax=1);ax.set_xticks(range(len(corr)),corr.columns,rotation=45,ha='right');ax.set_yticks(range(len(corr)),corr.columns);fig.colorbar(im);show(fig,'correlation')
rows=[];fig,axs=plt.subplots(2,4,figsize=(15,7))
for f,ax in zip(e.N,axs.flat):
 x=a.loc[a[e.Y]==1,f].dropna();y=a.loc[a[e.Y]==0,f].dropna();u,p=mannwhitneyu(x,y);rows.append((f,u,p,2*u/(len(x)*len(y))-1));ax.boxplot([y,x],showfliers=False);ax.set(title=f,xticks=[1,2],xticklabels=['No','Yes'])
show(fig,'numeric_relationships');display(pd.DataFrame(rows,columns=['feature','U','p','rank_biserial']))
fig,axs=plt.subplots(1,3,figsize=(12,4));rows=[]
for f,ax in zip(e.C,axs):
 tab=pd.crosstab(a[f].fillna('missing'),a[e.Y]);stat,p,_,_=chi2_contingency(tab);rows.append((f,stat,p));a.groupby(f)[e.Y].mean().plot.bar(ax=ax,color='#0d9488');ax.set_title(f)
show(fig,'categorical_relationships');display(pd.DataFrame(rows,columns=['feature','chi_square','p']))''')
md('''<a id="training"></a>
## 4. Training and tuning
The shared engine fits preprocessing only on training data. Three parameter configurations are ranked by validation average precision; threshold maximises validation F1. The independent test is used only for reporting. Learning curves use progressively larger chronological training subsets. Saved evidence is displayed by default; use the optional cell to independently retrain to the local artifact repository.''')
code('''m,meta=e.load_model();r=Path('RESULTS');display(pd.read_csv(r/'tuning.csv'));display(meta['params']);display(meta['threshold'])
for name,x,y in [('learning','records','average_precision'),('thresholds','threshold','f1')]:
 z=pd.read_csv(r/(name+'.csv'));fig,ax=plt.subplots();ax.plot(z[x],z[y],marker='o');ax.set(xlabel=x,ylabel=y);show(fig,name)''')
code('''# Optional independent training; does not overwrite supplied artifacts.
RUN_LOCAL_TRAINING=False
if RUN_LOCAL_TRAINING:e.train('local');e.verify('local')''')
md('''<a id="evaluation"></a>
## 5. Independent evaluation
Accuracy can obscure a minority cancellation class. Review precision, recall, F1, ROC-AUC, average precision, Brier score and confusion counts together. The logistic regression baseline uses the same features and its own validation-selected threshold. Probabilities are not post-hoc calibrated.''')
code('''display(pd.DataFrame([meta['baseline'],meta['test']],index=['Logistic regression','LightGBM']).drop(columns='confusion'));z=pd.read_csv(r/'predictions.csv');y=z[e.Y];p=z.probability
fig,ax=plt.subplots();RocCurveDisplay.from_predictions(y,p,ax=ax,name='LightGBM');RocCurveDisplay.from_predictions(y,z.baseline_probability,ax=ax,name='Logistic');show(fig,'roc')
fig,ax=plt.subplots();PrecisionRecallDisplay.from_predictions(y,p,ax=ax,name='LightGBM');PrecisionRecallDisplay.from_predictions(y,z.baseline_probability,ax=ax,name='Logistic');show(fig,'precision_recall')
fig,ax=plt.subplots();ConfusionMatrixDisplay(np.array(meta['test']['confusion'])).plot(ax=ax,cmap='Blues');show(fig,'confusion')
fig,ax=plt.subplots();f,q=calibration_curve(y,p,n_bins=10);ax.plot(q,f,marker='o');ax.plot([0,1],[0,1],'--');ax.set(xlabel='Predicted probability',ylabel='Observed fraction');show(fig,'calibration')''')
md('''<a id="explain"></a>
## 6. Explainability
Permutation importance measures validation average-precision degradation when a feature is shuffled. Ablation retrains after replacing a feature by a constant; negative scores can occur. Native LightGBM contributions are additive in raw log-odds, not probability units. One-hot features appear separately. Sensitivity is a model response, not a causal estimate.''')
code('''for name in ['importance','ablation']:
 q=pd.read_csv(r/(name+'.csv')).sort_values('validation_ap_drop');fig,ax=plt.subplots(figsize=(8,5));ax.barh(q.feature,q.validation_ap_drop,color='#0d9488');ax.set_xlabel('Validation AP drop');show(fig,name)
pre=m.steps[0][1];model=m.steps[1][1];v=pre.transform(e.inputs(b.iloc[:500]));con=model.booster_.predict(v,pred_contrib=True,num_threads=2);names=pre.get_feature_names_out();q=pd.Series(np.abs(con[:,:-1]).mean(axis=0),index=names).sort_values().tail(12);fig,ax=plt.subplots(figsize=(8,5));q.plot.barh(ax=ax,color='#2563eb');ax.set_xlabel('Mean absolute log-odds contribution');show(fig,'native_contributions');display(pd.Series(con[0,:-1],index=names).sort_values(key=abs,ascending=False).head(8))''')
md('''<a id="persistence"></a>
## 7. Scenario testing and persistence
Compare predicted risk as quoted waiting time changes for one fixed order. This is advisory only; a high score must not automatically cancel orders. Reload the supplied model and verify hashes and holdout metrics. Real order records, future-period validation, cost-sensitive policies and Windows verification remain outstanding.''')
code('''sample=b.iloc[[0]].copy();scenario=pd.concat([sample]*5,ignore_index=True);scenario['promised_wait_hours']=[2,12,24,48,72];scenario['probability']=e.predict(m,scenario);display(scenario[['promised_wait_hours','probability']]);fig,ax=plt.subplots();ax.plot(scenario.promised_wait_hours,scenario.probability,marker='o');ax.set(xlabel='Quoted waiting hours',ylabel='Estimated cancellation risk');show(fig,'scenario');e.verify('supplied')''')
book=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}});NotebookClient(book,timeout=120,kernel_name='python3',resources={'metadata':{'path':str(p)}}).execute();nb.write(book,p/'ML14_Order_Cancellation.ipynb')
