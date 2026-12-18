from pathlib import Path
import nbformat as n
from nbclient import NotebookClient
P=Path(__file__).resolve().parent
cells=[]
def md(s): cells.append(n.v4.new_markdown_cell(s))
def code(s): cells.append(n.v4.new_code_cell(s))
md('''# Enterprise Logistics Intelligence and Fleet Optimisation Platform
## ML04 — Fuel Consumption Prediction | Gradient Boosting Regressor
**By CHAITANYA KUMAR BATTULA**

The platform is designed to combine predictive intelligence, traditional AI and constrained optimisation for logistics planning, dispatch and fleet management. This notebook develops a dispatch-time estimate of trip fuel use, in litres, to support vehicle selection and operating cost estimates. It uses programmatically generated operational records, not measured commercial fuel data.''')
sections=['Business and algorithm','Data and variables','Exploratory and statistical analysis','Training and selection','Independent evaluation','Explainability','Scenarios and verification','Limitations and deployment']
md('## Contents\n'+'\n'.join(f'{i}. [{s}](#section-{i})' for i,s in enumerate(sections,1)))
def sec(i,s): md(f'<a id="section-{i}"></a>\n## {i}. {s}')
sec(1,sections[0]); md(r'''Gradient boosting fits successive shallow decision trees to residuals of the current ensemble. Here the model fits log fuel litres and exponentiates predictions to guarantee positive estimates. In log-target space, for squared loss, the negative gradient is $y_i-F_{m-1}(x_i)$ and the update is $F_m(x)=F_{m-1}(x)+\eta h_m(x)$. Depth governs interactions, tree count and learning rate govern capacity, and minimum leaf size limits overfitting. Unlike a linear fuel-rate rule, boosting can learn nonlinear speed, load and congestion interactions; extrapolation is weak and causality is not established.''')
code('''import engine as e
import numpy as np, pandas as pd, matplotlib.pyplot as plt, json, joblib
from scipy import stats
from IPython.display import display
from pathlib import Path
plt.rcParams.update({'figure.dpi':110,'axes.spines.top':False,'axes.spines.right':False})
def finish(name):
    plt.tight_layout(); plt.savefig(e.P/'CHARTS'/name,dpi=140,bbox_inches='tight'); plt.show(); plt.close()
fig,ax=plt.subplots(figsize=(9,2)); ax.axis('off')
for i,label in enumerate(['Dispatch features','Initial estimate','Residual tree 1','Residual tree 2','Fuel estimate']):
    ax.text(.09+i*.205,.5,label,ha='center',va='center',bbox=dict(boxstyle='round',fc='#d9edf0',ec='#187b85'),fontsize=9,transform=ax.transAxes)
    if i<4: ax.annotate('',xy=(.19+i*.205,.5),xytext=(.15+i*.205,.5),xycoords='axes fraction',arrowprops={'arrowstyle':'->'})
finish('01_algorithm.png')''')
sec(2,sections[1]); md('The target is fuel litres. Trip ID and departure timestamp identify records and establish chronology; neither is a model input. No actual arrival or actual travel time enters the feature set. Missing predictor values are imputed inside the training pipeline. Fuel outcomes are generated using fixed assumptions documented in the dataset manifest.'); code('''tr,va,te=[e.load(k) for k in ('train','validation','test')]
display(pd.read_csv(e.D/'DATA_DICTIONARY.csv')); display(pd.DataFrame({'split':['train','validation','test'],'n':[len(tr),len(va),len(te)],'start':[d.departure_time.min() for d in (tr,va,te)],'end':[d.departure_time.max() for d in (tr,va,te)]})); display(tr.head()); display(tr.isna().sum().rename('missing')); print('Duplicates:',tr.trip_id.duplicated().sum())''')
sec(3,sections[2]); md('EDA uses the training partition only. Pearson and Spearman quantify associations, not causal effects. Kruskal–Wallis tests group differences, with group medians as descriptive effect summaries. Generated observations do not support population-level commercial inference.'); code('''display(tr[e.NUM+[e.Y]].describe().T)
display(tr[e.NUM+[e.Y]].skew().rename('skew'))
tr[e.NUM+[e.Y]].hist(figsize=(12,8),bins=25,color='#258b92'); finish('02_distributions.png')
c=tr[e.NUM+[e.Y]].corr(method='spearman'); fig,ax=plt.subplots(figsize=(9,7)); im=ax.imshow(c,vmin=-1,vmax=1,cmap='coolwarm'); ax.set_xticks(range(len(c)),c.columns,rotation=70); ax.set_yticks(range(len(c)),c.columns); fig.colorbar(im); finish('03_correlation.png')
rows=[]
for f in e.NUM:
    d=tr[[f,e.Y]].dropna(); rows.append([f,stats.pearsonr(d[f],d[e.Y]).statistic,stats.spearmanr(d[f],d[e.Y]).statistic])
display(pd.DataFrame(rows,columns=['feature','Pearson','Spearman']))
fig,axs=plt.subplots(2,4,figsize=(14,6)); sample=tr.sample(1500,random_state=42)
for ax,f in zip(axs.flat,e.NUM): ax.scatter(sample[f],sample[e.Y],s=5,alpha=.3,color='#227c9d'); ax.set(xlabel=f,ylabel='litres')
axs.flat[-1].axis('off'); finish('04_xy.png')
for f in e.CAT:
    g=tr.groupby(f)[e.Y]; print(f,stats.kruskal(*[v for _,v in g])); display(g.agg(['count','median','mean']))
fig,axs=plt.subplots(1,3,figsize=(13,4))
for ax,f in zip(axs,e.CAT): tr.boxplot(column=e.Y,by=f,ax=ax,rot=25); ax.set_ylabel('litres')
plt.suptitle(''); finish('05_categories.png')''')
sec(4,sections[3]); md('The positive-target log transformation is inverted at prediction time. The pipeline fits median and most-frequent imputers and one-hot encoding only on training records. Three bounded configurations are compared using validation MAE. The fixed test period is used after selection. Training sizes are sampled within the training period. To reproduce training independently, set RUN_FRESH to True; local artifacts never overwrite supplied ones.'); code('''RUN_FRESH=False
if RUN_FRESH: e.train('local'); e.verify('local')
r=e.P/'RESULTS'/'supplied'; m=json.loads((r/'metrics.json').read_text()); t=pd.read_csv(r/'tuning.csv'); l=pd.read_csv(r/'learning_curve.csv'); display(t); display(l)
t.validation_mae.plot.bar(color='#258b92'); plt.ylabel('Validation MAE (L)'); finish('06_tuning.png')
l.plot(x='records',y=['train_mae','validation_mae'],marker='o'); plt.ylabel('MAE (L)'); finish('07_learning.png')''')
sec(5,sections[4]); md('MAE is typical absolute error, RMSE penalises large errors, R² compares squared error with a constant mean, bias is predicted minus actual, and p90 describes tail error. Baseline is distance multiplied by class-specific nominal fuel rate; it does not adjust for load or road conditions.'); code('''p=pd.read_csv(r/'predictions.csv'); display(pd.DataFrame({'boosting':m['test'],'nominal baseline':m['baseline']})); p['error']=p.prediction-p.fuel_litres; display(p.groupby('vehicle_type').error.agg(['count','mean',lambda x:abs(x).mean()]))
plt.scatter(p.fuel_litres,p.prediction,s=8,alpha=.3); lim=max(p.fuel_litres.max(),p.prediction.max()); plt.plot([0,lim],[0,lim],'--'); plt.xlabel('Generated actual litres'); plt.ylabel('Predicted litres'); finish('08_actual_predicted.png')
fig,axs=plt.subplots(1,2,figsize=(10,4)); axs[0].hist(p.error,bins=35,color='#258b92'); axs[0].set_xlabel('Residual (prediction − actual)'); axs[1].scatter(p.prediction,p.error,s=6,alpha=.3); axs[1].axhline(0,ls='--'); axs[1].set(xlabel='Prediction',ylabel='Residual'); finish('09_residuals.png')
pd.DataFrame({'boosting':m['test'],'baseline':m['baseline']}).loc[['mae','rmse']].plot.bar(); plt.ylabel('Litres'); finish('10_baseline.png')''')
sec(6,sections[5]); md('Permutation importance measures validation error increase after shuffling a feature; correlated features can share importance. Ablation retrains without a feature. Partial dependence describes average model response, not a causal intervention.'); code('''i=pd.read_csv(r/'importance.csv'); a=pd.read_csv(r/'ablation.csv'); d=pd.read_csv(r/'partial_dependence.csv'); display(i); display(a)
i.sort_values('importance').plot.barh(x='feature',y='importance',legend=False,color='#258b92'); plt.xlabel('Increase in validation MAE'); finish('11_importance.png')
a.plot.bar(x='removed',y='validation_mae',legend=False); plt.axhline(m['validation_mae'],ls='--'); finish('12_ablation.png')
d.plot(x='load_fraction',y='predicted_litres',legend=False); finish('13_dependence.png')''')
sec(7,sections[6]); code('''e.verify('supplied'); model=joblib.load(e.ROOT/'SAVED_MODELS'/'ML04'/'supplied'/'pipeline.joblib'); row=tr[e.X].iloc[[0]].copy(); scenarios=pd.concat([row.assign(load_fraction=v,traffic_index=t) for v,t in [(0.2,.2),(.9,.2),(.9,.8)]],ignore_index=True); scenarios['estimated_litres']=model.predict(scenarios[e.X]); display(scenarios); missing=row.copy(); missing['traffic_index']=np.nan; print('Missing traffic prediction:',model.predict(missing)[0]); print('Artifact hash:',m['artifact_sha256'])''')
sec(8,sections[7]); md('Fuel estimates can inform route costs without double-counting fuel in per-kilometre costs. The dataset shares ML01 trip IDs but vehicle age and gradient are generated per trip, not linked to persistent vehicle maintenance records. Nominal rates are illustrative; real fuel records and a stronger calibrated physical baseline are needed before commercial deployment. Model outputs are not a guarantee of actual fuel consumption. SHAP, external validation and Windows execution remain pending. Only load trusted serialized artifacts. AI-assisted development; author attribution as requested.')
nb=n.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}}); NotebookClient(nb,timeout=120,resources={'metadata':{'path':str(P)}}).execute(); n.write(nb,P/'ML04_Fuel_Consumption.ipynb'); print('Notebook executed:',len(cells),'cells')
