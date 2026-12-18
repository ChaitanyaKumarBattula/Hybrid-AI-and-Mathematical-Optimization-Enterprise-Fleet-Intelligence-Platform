from pathlib import Path
import nbformat as n
from nbclient import NotebookClient
P=Path(__file__).resolve().parent; cells=[]
def md(s): cells.append(n.v4.new_markdown_cell(s))
def code(s): cells.append(n.v4.new_code_cell(s))
md('''# Enterprise Logistics Intelligence and Fleet Optimisation Platform
## ML05 — Vehicle Breakdown Risk | Logistic Regression
**By CHAITANYA KUMAR BATTULA**

This platform combines predictive intelligence, traditional AI and constrained optimisation for logistics planning, dispatch and fleet management. This notebook estimates the probability of a vehicle breakdown within seven days of inspection, supporting maintenance prioritisation and dispatch review. The observations and outcomes are programmatically generated, not actual fleet maintenance records.''')
sections=['Business problem and mathematical foundations','Dataset and variables','Exploratory and statistical investigations','Training and threshold selection','Independent evaluation','Explainability and sensitivity','Operational scenarios and persistence','Limitations and deployment']
md('## Contents\n'+'\n'.join(f'{i}. [{s}](#section-{i})' for i,s in enumerate(sections,1)))
def sec(i): md(f'<a id="section-{i}"></a>\n## {i}. {sections[i-1]}')
sec(1); md(r'''Logistic regression estimates $p=1/(1+e^{-z})$, where $z=\beta_0+\sum_j\beta_jx_j$. The objective combines binary cross-entropy and an L2 penalty on coefficients. C is inverse regularisation strength. Numerical variables are standardised so exponentiated coefficients represent conditional odds multipliers per training standard deviation. The model is interpretable and inexpensive, but assumes additive linear log-odds and cannot guarantee safety. A threshold converts risk into review flags; it is not a maintenance diagnosis.''')
code('''import engine as e
import numpy as np,pandas as pd,matplotlib.pyplot as plt,json,joblib
from scipy import stats
from sklearn.metrics import roc_curve,precision_recall_curve,ConfusionMatrixDisplay
from sklearn.calibration import calibration_curve
from IPython.display import display
plt.rcParams.update({'figure.dpi':110,'axes.spines.top':False,'axes.spines.right':False})
def finish(name):
    plt.tight_layout(); plt.savefig(e.P/'CHARTS'/name,dpi=130,bbox_inches='tight'); plt.show(); plt.close()
z=np.linspace(-8,8,200); plt.plot(z,1/(1+np.exp(-z)),color='#187b85'); plt.xlabel('Linear predictor (log-odds)'); plt.ylabel('Breakdown probability'); plt.title('Logistic link function'); finish('01_sigmoid.png')''')
sec(2); md('500 fictional vehicles, 50 weekly observations each. The split is by complete inspection weeks: 35 training, 7 validation and 8 test. The same vehicles recur in each partition; this estimates future-period performance on a known fleet, not performance on unseen vehicles. Inspection date and vehicle identifier are not features. Outcomes are generated from pre-inspection variables, unobserved vehicle effects and random variation. Missing sensor readings remain in inputs for training-only imputation.')
code('''tr,va,te=[e.load(k) for k in ('train','validation','test')]; display(pd.read_csv(e.D/'DATA_DICTIONARY.csv')); display(tr.head()); display(tr.isna().sum().rename('missing')); print('Duplicate inspections:',tr.duplicated(['vehicle_id','inspection_date']).sum()); display(pd.DataFrame({'split':['train','validation','test'],'records':[len(d) for d in (tr,va,te)],'vehicles':[d.vehicle_id.nunique() for d in (tr,va,te)],'prevalence':[d[e.Y].mean() for d in (tr,va,te)],'start':[d.inspection_date.min() for d in (tr,va,te)],'end':[d.inspection_date.max() for d in (tr,va,te)]}))''')
sec(3); md('EDA is restricted to training observations. Repeated vehicle measurements are dependent: row-level tests are descriptive, not population inference. For a more defensible illustrative statistical test, aggregate each vehicle to a single observation, then measure rank association between mean sensor readings and its breakdown frequency. No causal interpretation is warranted.')
code('''display(tr[e.NUM].describe().T); tr[e.NUM].hist(figsize=(12,7),color='#258b92',bins=25); finish('02_distributions.png')
c=tr[e.NUM+[e.Y]].corr(method='spearman'); fig,ax=plt.subplots(figsize=(9,7)); im=ax.imshow(c,vmin=-1,vmax=1,cmap='coolwarm'); ax.set_xticks(range(len(c)),c.columns,rotation=75); ax.set_yticks(range(len(c)),c.columns); fig.colorbar(im); finish('03_correlations.png')
agg=tr.groupby('vehicle_id')[e.NUM+[e.Y]].mean(); rows=[]
for f in e.NUM:
    d=tr[[f,e.Y]].dropna(); a=agg[[f,e.Y]].dropna(); s=stats.spearmanr(a[f],a[e.Y]); rows.append([f,stats.pointbiserialr(d[e.Y],d[f]).statistic,s.statistic,s.pvalue])
display(pd.DataFrame(rows,columns=['feature','row point-biserial','vehicle-level Spearman','unadjusted p-value (exploratory)']))
fig,axs=plt.subplots(2,4,figsize=(13,6))
for ax,f in zip(axs.flat,e.NUM): tr.boxplot(column=f,by=e.Y,ax=ax); ax.set_title(f); ax.set_xlabel('Next-week breakdown')
plt.suptitle(''); finish('04_xy.png')
tr.groupby('vehicle_type')[e.Y].mean().plot.bar(color='#258b92'); plt.ylabel('Observed breakdown fraction'); finish('05_type.png')
tr.groupby('inspection_date')[e.Y].mean().plot(figsize=(10,3)); plt.ylabel('Breakdown fraction'); finish('06_weekly.png')''')
sec(4); md('Numerical medians and scaling, categorical imputation and encoding are fitted on training only. Four C values are compared using validation Brier loss. The decision threshold is selected separately by validation F1, not by financial loss or a safety requirement. The learning curve samples within the training partition; it does not measure transfer to new fleets. Set RUN_FRESH to True for independent local retraining; supplied artifacts remain unchanged.')
code('''RUN_FRESH=False
if RUN_FRESH: e.train('local'); e.verify('local')
r=e.P/'RESULTS'/'supplied'; m=json.loads((r/'metrics.json').read_text()); t=pd.read_csv(r/'tuning.csv'); l=pd.read_csv(r/'learning_curve.csv'); th=pd.read_csv(r/'thresholds.csv'); display(t); display(l)
t.plot(x='C',y='validation_brier',logx=True,marker='o'); finish('07_tuning.png')
l.plot(x='records',y=['train_brier','validation_brier'],marker='o'); finish('08_learning.png')
th.plot(x='threshold',y='f1'); plt.axvline(m['threshold'],ls='--'); finish('09_threshold.png')''')
sec(5); md('ROC-AUC measures ranking; average precision summarises precision-recall performance; Brier loss measures squared probability error. Precision, recall and F1 depend on the frozen validation threshold. Baseline is the training prevalence as a constant probability and a 0.5 flag threshold; it is a weak comparator, not a tuned maintenance rule. Calibration is assessed but not corrected.')
code('''p=pd.read_csv(r/'predictions.csv'); y=p[e.Y]; q=p.probability; display(pd.DataFrame({'logistic':{k:v for k,v in m['test'].items() if k!='confusion_matrix'},'constant':{k:v for k,v in m['baseline'].items() if k!='confusion_matrix'}}))
ConfusionMatrixDisplay(np.array(m['test']['confusion_matrix']),display_labels=['No breakdown','Breakdown']).plot(cmap='Blues'); finish('10_confusion.png')
fpr,tpr,_=roc_curve(y,q); plt.plot(fpr,tpr,label='Logistic'); plt.plot([0,1],[0,1],'--',label='Chance'); plt.xlabel('False positive rate'); plt.ylabel('True positive rate'); plt.legend(); finish('11_roc.png')
pr,re,_=precision_recall_curve(y,q); plt.plot(re,pr); plt.axhline(y.mean(),ls='--'); plt.xlabel('Recall'); plt.ylabel('Precision'); finish('12_pr.png')
a,b=calibration_curve(y,q,n_bins=10,strategy='quantile'); plt.plot(b,a,'o-'); plt.plot([0,1],[0,1],'--'); plt.xlabel('Predicted probability'); plt.ylabel('Observed frequency'); finish('13_calibration.png')
print('Mean predicted risk:',q.mean(),'Observed:',y.mean()); p['error']=q-y; display(p.groupby('inspection_date').error.agg(['count','mean']))''')
sec(6); md('Coefficients are conditional on other features and can be unstable with correlated odometer and age. Permutation importance measures validation average precision loss; ablation retrains without one feature. Partial dependence averages predictions over validation observations and is not a causal effect.')
code('''c=pd.read_csv(r/'coefficients.csv'); i=pd.read_csv(r/'importance.csv'); a=pd.read_csv(r/'ablation.csv'); d=pd.read_csv(r/'partial_dependence.csv'); display(c); display(i); display(a)
c.sort_values('coefficient').plot.barh(x='feature',y='coefficient',legend=False,color='#258b92'); finish('14_coefficients.png')
i.sort_values('importance').plot.barh(x='feature',y='importance',legend=False); finish('15_importance.png')
a.plot.bar(x='removed',y='validation_brier',legend=False); plt.axhline(m['validation_brier'],ls='--'); finish('16_ablation.png')
d.plot(x='days_since_service',y='risk',legend=False); finish('17_dependence.png')''')
sec(7); code('''e.verify('supplied'); model=joblib.load(e.ROOT/'SAVED_MODELS'/'ML05'/'supplied'/'pipeline.joblib'); row=tr[e.X].iloc[[0]].copy(); scenarios=pd.concat([row.assign(days_since_service=s,engine_temp_c=t,vibration_mm_s=v) for s,t,v in [(10,85,1.5),(70,95,3),(110,105,5)]],ignore_index=True); scenarios['risk']=model.predict_proba(scenarios[e.X])[:,1]; scenarios['review_flag']=scenarios.risk>=m['threshold']; display(scenarios); missing=row.copy(); missing['battery_voltage']=np.nan; print('Missing sensor risk:',model.predict_proba(missing)[0,1]); print('Model hash:',m['artifact_sha256'])''')
sec(8); md('The final period has increased breakdown prevalence. False negatives are a serious operational limitation: never use a low model score as evidence of roadworthiness. Required inspections and safety rules supersede the model. Generated outcomes do not establish commercial accuracy; external fleet validation, cost-sensitive threshold selection, probability recalibration, unseen-vehicle tests and drift monitoring are needed. Vehicle IDs are not linked to the earlier trip modules. SHAP and Windows execution remain pending. Only load trusted serialized artifacts. AI-assisted development; author attribution as requested.')
nb=n.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}}); NotebookClient(nb,timeout=120,resources={'metadata':{'path':str(P)}}).execute(); n.write(nb,P/'ML05_Vehicle_Breakdown_Risk.ipynb'); print('Notebook executed:',len(cells),'cells')
