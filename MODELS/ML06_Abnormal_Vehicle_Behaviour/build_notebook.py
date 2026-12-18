from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient
P=Path(__file__).resolve().parent; cells=[]
def md(s): cells.append(nb.v4.new_markdown_cell(s))
def code(s): cells.append(nb.v4.new_code_cell(s))
sections=['Business problem','Algorithm and mathematics','Data and variables','Exploratory analysis','Feature relationships','Training and tuning','Independent evaluation','Explainability and ablation','Operational scenarios','Persistence and limitations']
md('# Enterprise Logistics Intelligence and Fleet Optimisation Platform\n## ML-06 — Abnormal Vehicle Behaviour Detection\n### Isolation Forest\n**By CHAITANYA KUMAR BATTULA**\n\nThis platform combines predictive analytics, traditional AI and fleet optimisation. This module identifies unusual telemetry for investigation, not automatic safety clearance. AI-assisted engineering; independent review recommended.\n\n## Contents\n'+'\n'.join(f'- [{i+1:02d}. {s}](#section-{i+1})' for i,s in enumerate(sections)))
def section(i,body): md(f'<a id="section-{i}"></a>\n## {i:02d}. {sections[i-1]}\n'+body)
section(1,'Fleet managers need early warning of unusual driving, electrical or mechanical signals. The output is an anomaly score and an alert threshold, not a breakdown probability. ML05 predicts breakdown risk; this module detects unusual present behaviour.')
section(2,r'Isolation Forest recursively chooses random features and split points. Unusual observations often require fewer splits to isolate. The theoretical score is $s(x,n)=2^{-E[h(x)]/c(n)}$, with $c(n)=2H(n-1)-2(n-1)/n$. We use the negative scikit-learn score_samples so higher means more unusual. Number of trees controls ensemble stability; max_samples controls subsample size and path lengths. Labels are excluded from fitting; validation labels select configuration and F2 threshold. A robust median/MAD maximum deviation baseline is a legitimate alternative. Neither approach establishes causation.')
code('''from engine import *
import matplotlib.pyplot as plt
from IPython.display import display
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_curve,precision_recall_curve
plt.style.use('seaborn-v0_8-whitegrid')
def show(name):
    plt.tight_layout(); plt.savefig(P/'CHARTS'/f'{name}.png',dpi=130,bbox_inches='tight'); plt.show(); plt.close()
fig,ax=plt.subplots(figsize=(8,3)); ax.axis('off')
for x,y,t in [(0.1,.7,'Telemetry'),(.38,.7,'Random splits'),(.65,.7,'Short path'),(.65,.2,'Long path'),(.9,.7,'Alert'),(.9,.2,'Normal')]: ax.text(x,y,t,ha='center',bbox=dict(boxstyle='round',fc='#dbeafe'))
for a,b in [((.19,.7),(.29,.7)),((.47,.7),(.57,.7)),((.47,.65),(.57,.25)),((.73,.7),(.83,.7)),((.73,.2),(.83,.2))]: ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->'))
show('01_architecture')''')
section(3,'20,000 generated observations, 500 fictional vehicles over 40 weeks, linked to ML05. The five injected anomaly families provide controlled evaluation labels, not measured fault diagnoses. Chronological train/validation/test splits use 28/6/6 weeks; same vehicles across splits. Median imputation fitted on training only. No event labels, vehicle IDs or dates enter the estimator.')
code('''tr,va,te=[load(n) for n in ('train','validation','test')]; out=P/'RESULTS'/'supplied'; meta=json.loads((out/'metrics.json').read_text()); pred=pd.read_csv(out/'predictions.csv')
display(pd.read_csv(D/'DATA_DICTIONARY.csv')); display(pd.DataFrame([{'split':n,'rows':len(d),'events':int(d[Y].sum()),'start':d.inspection_date.min(),'end':d.inspection_date.max()} for n,d in [('train',tr),('validation',va),('test',te)]]))''')
section(4,'Examine missingness and distributions on training records before inspecting holdout results. Extreme measurements may represent operational events rather than data errors.')
code('''display(tr[X].describe().T); display(tr[X].isna().sum()); tr[X].hist(figsize=(11,7),color='#147d92'); show('02_distributions'); tr[X].isna().mean().mul(100).plot.bar(color='#d97706',ylabel='Missing (%)'); show('03_missingness')''')
section(5,'X–X correlations identify redundant signals. X–Y comparisons use injected event labels for analysis only. Mann–Whitney U is illustrative: repeated vehicles violate independent-observation assumptions, so nominal p-values are not treated as confirmatory evidence. Rank-biserial effect sizes quantify separation; no causal claim.')
code('''fig,ax=plt.subplots(figsize=(9,6)); c=tr[X].corr(method='spearman'); im=ax.imshow(c,vmin=-1,vmax=1,cmap='coolwarm'); ax.set_xticks(range(len(X)),X,rotation=45,ha='right'); ax.set_yticks(range(len(X)),X); fig.colorbar(im); show('04_spearman')
rows=[]
for f in X:
    a=tr.loc[tr[Y]==1,f].dropna(); b=tr.loc[tr[Y]==0,f].dropna(); u,p=mannwhitneyu(a,b); rows.append([f,2*u/(len(a)*len(b))-1,p])
display(pd.DataFrame(rows,columns=['feature','rank_biserial','nominal_p'])); tr.boxplot(column=['engine_temp_c'],by=Y); show('05_event_temperature')''')
section(6,'Training code resides in engine.py. The notebook reads executed supplied experiments by default; uncomment the local training call to reproduce independently without replacing supplied artifacts. Configuration is selected by validation AP; threshold maximises F2, which weights recall more heavily. Learning curves use nested random samples of training period observations; validation period stays fixed.')
code('''# train('local')  # optional independent retraining
for name in ['tuning','thresholds','learning_curve']:
    d=pd.read_csv(out/f'{name}.csv'); display(d.head());
    if name=='tuning': d.plot.bar(x='max_samples',y='validation_ap',color='#147d92')
    elif name=='thresholds': d.plot(x='threshold',y='f2',color='#147d92')
    else: d.plot(x='records',y=['train_ap','validation_ap'],marker='o')
    show(name)''')
section(7,'Frozen configuration and threshold evaluated on final six weeks. AP and ROC-AUC measure ranking; precision and recall measure operational alerts. False alarm rate divides false positives by normal observations. Baseline uses maximum absolute median deviation scaled by MAD, with its own validation-selected F2 threshold.')
code('''display(pd.DataFrame([meta['test'],meta['baseline']],index=['Isolation Forest','Median/MAD']))
for name,fun in [('roc',roc_curve),('pr',precision_recall_curve)]:
    for col,label in [('score','Isolation Forest'),('baseline_score','Median/MAD')]:
        a,b,_=fun(pred[Y],pred[col]); plt.plot(a,b,label=label) if name=='roc' else plt.plot(b,a,label=label)
    plt.xlabel('False positive rate' if name=='roc' else 'Recall'); plt.ylabel('Recall' if name=='roc' else 'Precision'); plt.legend(); show(name)
cm=np.array(meta['test']['confusion_matrix']); plt.imshow(cm,cmap='Blues'); plt.xticks([0,1],['Normal','Alert']); plt.yticks([0,1],['Normal','Event']);
for i in range(2):
    for j in range(2): plt.text(j,i,cm[i,j],ha='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
show('confusion'); pred.groupby(Y).score.plot.hist(alpha=.55,legend=True); show('score_distribution')''')
section(8,'Permutation importance measures validation AP degradation when a feature is shuffled; ablation refits without that feature. These are global sensitivity measures, not causal or individual SHAP explanations.')
code('''for name,col in [('importance','importance'),('ablation','validation_ap')]:
    d=pd.read_csv(out/f'{name}.csv'); display(d); d.set_index(d.columns[0])[col].sort_values().plot.barh(color='#147d92'); show(name)''')
section(9,'Compare detection by injected event family. Test a representative median observation, hotter engine, stronger vibration, low battery and missing value. Scores are not calibrated probabilities and do not diagnose faults.')
code('''d=pd.read_csv(out/'event_breakdown.csv'); display(d); d.plot.bar(x='event_type',y='alert_rate',color='#d97706'); show('event_recall')
m=joblib.load(ROOT/'SAVED_MODELS/ML06/supplied/pipeline.joblib'); row=tr[X].median().to_dict(); cases=[row.copy() for _ in range(5)]; cases[1]['engine_temp_c']+=30; cases[2]['vibration_mm_s']+=6; cases[3]['battery_voltage']-=2; cases[4]['battery_voltage']=np.nan
sc=scores(m,pd.DataFrame(cases)); display(pd.DataFrame({'scenario':['median','hot engine','vibration','low battery','missing battery'],'score':sc,'alert':sc>=meta['threshold']}))''')
section(10,'Supplied artifact is stored centrally with feature schema, threshold and checksum. Only load trusted serialized artifacts. The median/MAD baseline outperforms Isolation Forest in AP, precision and F2 on this generated evaluation; the latter detects slightly more events. Do not promote Isolation Forest as the default operational alert engine without further realistic validation. Same-fleet evaluation, injected events, missingness and lack of external validation limit applicability. Windows and SHAP remain unverified/not implemented.')
code("verify('supplied'); print('Saved pipeline and recorded scores verified.')")
n=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}}); NotebookClient(n,timeout=180,resources={'metadata':{'path':str(P)}}).execute(); nb.write(n,P/'ML06_Abnormal_Vehicle_Behaviour.ipynb')
