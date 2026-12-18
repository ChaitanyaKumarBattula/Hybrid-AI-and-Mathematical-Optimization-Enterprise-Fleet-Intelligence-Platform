from pathlib import Path
import nbformat as n
from nbclient import NotebookClient
here=Path(__file__).resolve().parent
nb=n.v4.new_notebook(); cells=[]
def md(t): cells.append(n.v4.new_markdown_cell(t))
def code(t): cells.append(n.v4.new_code_cell(t))
sections=['Business objective','Algorithm and mathematical foundation','Dataset and variables','Data quality and distribution','Feature relationships and statistical tests','Preprocessing and temporal holdout','Training and threshold tuning','Learning curves','Independent evaluation','Explainability and sensitivity','Robustness and persistence','Conclusions and limitations']
md('# Enterprise Logistics Intelligence and Fleet Optimisation Platform\n## ML02 — Late Delivery Risk | XGBoost Classifier\n### By CHAITANYA KUMAR BATTULA\n\n**Project overview:** A planned enterprise decision-intelligence platform integrating 16 ML models, graph search, constrained routing and operational planning. This second module estimates deadline risk before dispatch.\n\n**Data provenance:** Programmatically generated operational simulation; not commercial observations.\n\nAI-assisted engineering; independent candidate review and reproduction recommended.\n\n## Contents\n'+'\n'.join(f'{i+1}. [{s}](#section-{i+1})' for i,s in enumerate(sections)))
def sec(i): md(f'<a id="section-{i}"></a>\n## {i:02d}. {sections[i-1]}')
sec(1); md('Predict the probability that a scheduled delivery will miss its deadline, allowing a dispatcher to prioritise review. False negatives miss risks; false positives consume planning resources. Risk flags are recommendations, not automatic dispatch instructions. The threshold maximises validation F1 as a provisional equal-weight proxy, not an economic optimum.')
sec(2); md(r'''XGBoost builds an additive ensemble of trees: $f(x)=\sum_{k=1}^K t_k(x)$, $p(x)=1/(1+e^{-f(x)})$. Binary log loss is $-y\log p-(1-y)\log(1-p)$. Each new tree approximates the loss gradient using first and second derivatives, with regularisation on leaves. Depth controls interaction complexity; learning rate shrinks updates; tree count governs capacity. Histogram splitting and two workers bound CPU demand. Logistic regression is a stronger simple comparator than majority guessing. Neither model guarantees calibrated probabilities or causal explanations.''')
code('''import engine as e
import numpy as np, pandas as pd, matplotlib.pyplot as plt, json, joblib
from scipy.stats import mannwhitneyu, chi2_contingency, spearmanr
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay, ConfusionMatrixDisplay
from sklearn.calibration import CalibrationDisplay
from IPython.display import display
plt.rcParams.update({'figure.dpi':110,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.16})
chart=e.HERE/'CHARTS'
def show(name):
    plt.tight_layout(); plt.savefig(chart/(name+'.png'),dpi=150,bbox_inches='tight'); plt.show(); plt.close()
tr,va,te=e.load(); out=e.RESULTS/'supplied'; meta=json.loads((out/'metrics.json').read_text()); pred=pd.read_csv(out/'predictions.csv')
fig,ax=plt.subplots(figsize=(9,2.4)); ax.axis('off')
for i,s in enumerate(['Dispatch features','Tree 1 + Tree 2 + ...','Logistic transform','Late-risk flag']):
    ax.text(.12+i*.25,.5,s,ha='center',va='center',fontsize=10,bbox=dict(boxstyle='round,pad=.6',fc='#D9EAF0',ec='#176B87'))
    if i<3: ax.annotate('',xy=(.29+i*.25,.5),xytext=(.22+i*.25,.5),arrowprops=dict(arrowstyle='->'))
show('01_architecture')''')
sec(3); md('''The records reuse ML01 trip IDs, preserving consistent journeys. Schedule and outcome fields are generated separately. All input features are available at dispatch. Outcome fields must never enter X.

| Variable | Meaning / units |
|---|---|
| distance_km | planned distance, km |
| traffic_index | pre-dispatch congestion, 0–1 |
| historical_speed_kph | historical reference speed, km/h |
| departure_hour | hour of dispatch, 0–23 |
| load_fraction | payload fraction, 0–1 |
| available_minutes | time remaining to deadline, minutes |
| stops_before | planned preceding stops |
| loading_delay_minutes | known delay accumulated before dispatch, minutes |
| vehicle_type | vehicle category |
| weather | observed weather category |
| road_type | route category |
| late (Y) | 1 when actual elapsed minutes exceed available minutes |
| actual_elapsed_minutes, travel_minutes | outcome-only fields; excluded from predictors |
| trip_id, departure_time | identity and chronological split; not predictors |

Missing values are intentionally introduced in selected inputs. Generated relationships and rates are design assumptions, not empirical estimates.''')
code('display(tr.head()); display(pd.DataFrame({"train":tr.dtypes.astype(str),"missing":tr.isna().sum()})); display(tr[e.NUM].describe().T)')
sec(4); code('''fig,axs=plt.subplots(1,2,figsize=(10,3.5)); tr[e.Y].value_counts().sort_index().plot.bar(ax=axs[0],color=['#378A70','#E39335'],title='Training class counts'); tr[e.NUM].isna().sum().plot.bar(ax=axs[1],color='#176B87',title='Missing numeric values'); show('02_quality')
tr[e.NUM].hist(figsize=(10,7),color='#176B87',bins=25); show('03_distributions')''')
sec(5); md('Exploratory tests use training data only. Mann–Whitney tests compare rank distributions by outcome; rank-biserial effect estimates indicate practical separation. Chi-square tests assess categorical association. P-values are exploratory, unadjusted for multiple comparisons; generated dependencies and temporal dependence limit inference. Association is not causation.')
code('''corr=tr[e.NUM+[e.Y]].corr(method='spearman'); fig,ax=plt.subplots(figsize=(8,6)); im=ax.imshow(corr,vmin=-1,vmax=1,cmap='RdBu_r'); ax.set_xticks(range(len(corr)),corr.columns,rotation=75,ha='right'); ax.set_yticks(range(len(corr)),corr.columns); fig.colorbar(im); show('04_spearman')
rows=[]
for f in e.NUM:
    a=tr.loc[tr.late==1,f].dropna(); b=tr.loc[tr.late==0,f].dropna(); u,p=mannwhitneyu(a,b); rows.append((f,p,2*u/(len(a)*len(b))-1))
display(pd.DataFrame(rows,columns=['feature','p_value','rank_biserial']))
for f in e.CAT:
    t=pd.crosstab(tr[f],tr.late); chi,p,_,_=chi2_contingency(t); print(f,'chi-square',round(chi,2),'p',p)
fig,axs=plt.subplots(2,2,figsize=(10,6))
for f,ax in zip(['distance_km','traffic_index','available_minutes','loading_delay_minutes'],axs.flat): tr.boxplot(column=f,by='late',ax=ax,showfliers=False); ax.set_title(f)
plt.suptitle('Feature distributions by outcome'); show('05_xy')
fig,axs=plt.subplots(1,3,figsize=(12,3.5))
for f,ax in zip(e.CAT,axs): tr.groupby(f).late.mean().plot.bar(ax=ax,color='#E39335',title=f)
show('06_category_risk')''')
sec(6); md('Chronological 70/15/15 partitions are disjoint. Imputation, numeric scaling and categorical encoding are fitted on training only. Validation selects the tree configuration and classification threshold. The final test is used for reporting, not selection. Missing deadline, distance or reference speed are rejected by the manual prediction interface.')
code('''assert not set(tr.trip_id)&set(va.trip_id) and not set(va.trip_id)&set(te.trip_id)
assert not {'actual_elapsed_minutes','travel_minutes','late'}&set(e.X)
for name,d in [('train',tr),('validation',va),('test',te)]: print(name,len(d),d.departure_time.min(),d.departure_time.max(),d.late.mean())''')
sec(7); md('Saved results are displayed by default to preserve the supplied artifact. For an independent fresh training run, execute `python engine.py train --source local` from this folder (or use the root CMD). Three bounded candidate configurations are ranked by validation average precision. Threshold selection uses validation F1 for both the proposed and baseline models.')
code('''display(pd.read_csv(out/'tuning.csv')); print(meta['params'],meta['threshold']); t=pd.read_csv(out/'thresholds.csv'); t.plot(x='threshold',y=['f1','precision','recall'],figsize=(8,4)); show('07_thresholds')''')
sec(8); code('''c=pd.read_csv(out/'learning_curve.csv'); display(c); c.plot(x='records',y=['train_ap','validation_ap'],marker='o',figsize=(8,4)); plt.ylabel('Average precision'); show('08_learning')''')
sec(9); md('Average precision summarises precision–recall performance. ROC-AUC measures ranking across thresholds. Brier score and log loss assess probability error; smaller is better. Accuracy can mask missed late deliveries, so precision, recall, F1 and MCC are included. Reliability curves are diagnostic, not post-hoc calibration.')
code('''display(pd.DataFrame({'XGBoost':meta['test_metrics'],'Logistic regression':meta['baseline_test_metrics']})); display(pd.DataFrame(meta['segment_metrics']).T)
fig,ax=plt.subplots(figsize=(6,4)); ConfusionMatrixDisplay(np.array(meta['test_metrics']['confusion_matrix']),display_labels=['On time','Late']).plot(ax=ax,cmap='Blues',colorbar=False); show('09_confusion')
fig,axs=plt.subplots(1,2,figsize=(10,4))
for name,col in [('XGBoost','probability'),('Logistic','baseline_probability')]:
    RocCurveDisplay.from_predictions(pred.late,pred[col],name=name,ax=axs[0]); PrecisionRecallDisplay.from_predictions(pred.late,pred[col],name=name,ax=axs[1])
show('10_roc_pr')
fig,ax=plt.subplots(figsize=(6,4)); CalibrationDisplay.from_predictions(pred.late,pred.probability,n_bins=10,ax=ax); show('11_calibration')''')
sec(10); md('Permutation importance uses validation average precision; correlated features may share importance. Ablation retrains with selected features removed. Partial dependence varies traffic while holding other inputs fixed; combinations may be unrealistic. These are descriptive model behaviours, not causal effects.')
code('''i=pd.read_csv(out/'importance.csv').sort_values('ap_decrease'); i.plot.barh(x='feature',y='ap_decrease',xerr='std',legend=False,color='#378A70',figsize=(8,5)); show('12_importance'); display(pd.read_csv(out/'ablation.csv')); pd.read_csv(out/'partial_dependence.csv').plot(x='traffic_index',y='mean_probability',figsize=(7,4)); show('13_dependence')''')
sec(11); code('''e.verify(); example=te[e.X].iloc[0].to_dict(); example={k:None if pd.isna(v) else v for k,v in example.items()}; print('Base',e.predict(example)); print('Heavy traffic',e.predict({**example,'traffic_index':.95})); print('Missing optional load',e.predict({**example,'load_fraction':None})); print('Unseen weather',e.predict({**example,'weather':'unknown'}))
try: e.predict({**example,'distance_km':-1})
except ValueError as ex: print('Invalid distance rejected:',ex)''')
sec(12); md('The supplied pipeline includes all preprocessing and the trained classifier. Threshold and hashes are recorded in metadata. Only load trusted joblib files. Model results describe a generated operational environment, not real fleet accuracy. Review false negatives, class prevalence and probability calibration before any real deployment. No live dispatch or web integration is claimed. Windows execution remains subject to verification.')
nb.cells=cells; nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}}
p=here/'ML02_Late_Delivery_Risk.ipynb'; NotebookClient(nb,timeout=120,resources={'metadata':{'path':str(here)}}).execute(); n.write(nb,p)
