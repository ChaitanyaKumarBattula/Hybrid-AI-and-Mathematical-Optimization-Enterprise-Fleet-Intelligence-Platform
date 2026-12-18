from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient
p=Path(__file__).resolve().parent; cells=[]
def md(s):cells.append(nb.v4.new_markdown_cell(s))
def code(s):cells.append(nb.v4.new_code_cell(s))
md('''# Enterprise Logistics Intelligence and Fleet Optimisation Platform
## ML-15 — Depot Workload Forecasting | Holt-Winters
**By CHAITANYA KUMAR BATTULA**

The platform integrates predictive intelligence, traditional AI and constrained optimisation to support fleet planning, dispatch and operational decisions. This module forecasts daily depot order counts for staffing and loading-bay planning. The records are programmatically generated allocations of ML03 network totals, not commercial observations.

## Contents
1. [Algorithm and mathematics](#algorithm)
2. [Data and variables](#data)
3. [Statistical investigation](#eda)
4. [Training and tuning](#training)
5. [Evaluation](#evaluation)
6. [Interpretation and operational scenarios](#interpretation)
7. [Persistence and limitations](#persistence)''')
md(r'''<a id="algorithm"></a>
## 1. Algorithm and mathematics
Holt-Winters decomposes a series into level, trend and seasonal components. For additive seasonality of period $m=7$, level $l_t=\alpha(y_t-s_{t-m})+(1-\alpha)(l_{t-1}+b_{t-1})$, trend $b_t=\beta(l_t-l_{t-1})+(1-\beta)b_{t-1}$, seasonal component $s_t=\gamma(y_t-l_t)+(1-\gamma)s_{t-m}$. The forecast combines level, extrapolated trend and the matching seasonal component. Multiplicative seasonality scales with the series level; damped trend limits long-horizon extrapolation. Smoothing parameters are fitted by minimising squared errors. The weekly naive comparator repeats the last seven observations.''')
code('''import engine as e
import pandas as pd,numpy as np,matplotlib.pyplot as plt
from IPython.display import display,Image
from statsmodels.tsa.seasonal import STL
from statsmodels.graphics.tsaplots import plot_acf,plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller
from scipy.stats import kruskal
from pathlib import Path
plt.rcParams.update({'figure.dpi':110,'axes.spines.top':False,'axes.spines.right':False})
def show(fig,name):
 fig.tight_layout(); f=Path('CHARTS')/(name+'.png');fig.savefig(f,bbox_inches='tight');plt.close(fig);display(Image(filename=str(f)))
fig,ax=plt.subplots(figsize=(10,2));ax.axis('off')
for i,t in enumerate(['Daily orders','Level','Trend','Weekly season','Forecast']):
 ax.text(.1+i*.2,.5,t,ha='center',bbox=dict(boxstyle='round',fc='#cce6e5')); 
 if i<4:ax.annotate('',(.24+i*.2,.5),(.17+i*.2,.5),arrowprops=dict(arrowstyle='->'))
show(fig,'01_architecture')''')
md('''<a id="data"></a>
## 2. Data and variables
Date determines chronological order; depot ID identifies the independent forecast series; daily orders is the nonnegative count target. No external explanatory features are used by Holt-Winters. Lag relationships are investigated rather than forcing supervised X–Y analysis. Three depot counts sum to the ML03 total for each date. Training, validation and test dates are disjoint; no future counts are used at a rolling forecast origin.''')
code('''a=e.read('train'); b=e.read('validation'); c=e.read('test'); full=e.read('operational_records');display(full.head());display(a.groupby('depot_id').orders.describe());display(full.isna().sum());display(pd.DataFrame({'records':[len(a),len(b),len(c)]},index=['train','validation','test']))
fig,ax=plt.subplots(figsize=(10,4));a.pivot(index='date',columns='depot_id',values='orders').rolling(28).mean().plot(ax=ax);ax.set_title('Training history: 28-day mean');ax.set_ylabel('Orders/day');show(fig,'02_history')
fig,ax=plt.subplots(figsize=(9,4));a.boxplot(column='orders',by='depot_id',ax=ax);ax.set_title('Training workload by depot');fig.suptitle('');show(fig,'03_distribution')''')
md('''<a id="eda"></a>
## 3. Statistical investigation
Seasonal decomposition, ACF/PACF, lag correlations and weekday group comparisons illuminate temporal dependence. ADF tests the unit-root null; weekday Kruskal–Wallis results are descriptive because serial dependence violates independent-sample assumptions. Correlation does not establish causality.''')
code('''for d in e.DEPOTS:
 y=e.series('train',d);print(d,'ADF p-value',adfuller(y)[1],'weekday descriptive p-value',kruskal(*[y[y.index.dayofweek==i] for i in range(7)]).pvalue)
y=e.series('train','D01');show(STL(y,period=7,robust=True).fit().plot(),'04_decomposition')
fig,axs=plt.subplots(1,2,figsize=(10,4));plot_acf(y,lags=35,ax=axs[0]);plot_pacf(y,lags=35,ax=axs[1],method='ywm');show(fig,'05_acf_pacf')
fig,ax=plt.subplots(figsize=(8,4));pd.DataFrame({d:[e.series('train',d).autocorr(i) for i in range(1,15)] for d in e.DEPOTS},index=range(1,15)).plot(ax=ax,marker='o');ax.set_xlabel('Lag days');show(fig,'06_lags')
fig,ax=plt.subplots(figsize=(8,4));a.assign(weekday=a.date.dt.dayofweek).groupby(['weekday','depot_id']).orders.mean().unstack().plot(ax=ax,marker='o');ax.set_ylabel('Orders/day');show(fig,'07_weekdays')''')
md('''<a id="training"></a>
## 4. Training and tuning
Four configurations per depot are compared on four validation origins. The full supplied training routine can be reproduced with `python engine.py train --source local`; the notebook reads the actual saved experiment results by default to avoid overwriting supplied evidence. The validation history-size experiment uses one seven-day origin and should not be treated as a definitive learning curve.''')
code('''t=pd.read_csv('RESULTS/tuning.csv');l=pd.read_csv('RESULTS/learning.csv');display(t);display(l)
fig,ax=plt.subplots(figsize=(10,4));t.pivot(index='configuration',columns='depot',values='validation_mae').plot.bar(ax=ax);ax.set_ylabel('Validation MAE');show(fig,'08_tuning')
fig,ax=plt.subplots(figsize=(8,4));l.pivot(index='training_days',columns='depot',values='validation_mae').plot(ax=ax,marker='o');ax.set_ylabel('Validation MAE');show(fig,'09_history_size')''')
md('''<a id="evaluation"></a>
## 5. Independent rolling evaluation
Configuration selection uses validation only. Test forecasts are generated in seven-day blocks, refitting on observations available before each origin. Later origins can use earlier observed test counts. MAE and RMSE are in orders per depot per day; sMAPE is a symmetric percentage error. Bias is forecast minus observed. Deployment fits are trained on all known dates after evaluation and are distinct from the rolling evaluation fits.''')
code('''import json
m=json.loads(Path('RESULTS/metrics.json').read_text());display(pd.DataFrame([m['baseline'],m['model']],index=['weekly naive','Holt-Winters']));display(pd.DataFrame(m['per_depot']).T)
r=pd.read_csv('RESULTS/predictions.csv',parse_dates=['date']);fig,axs=plt.subplots(3,1,figsize=(10,8),sharex=True)
for d,ax in zip(e.DEPOTS,axs):
 q=r.query('depot_id==@d');ax.plot(q.date,q.actual,label='Observed',alpha=.7);ax.plot(q.date,q.prediction,label='Forecast');ax.set_title(d);ax.legend()
show(fig,'10_holdout')
r['error']=r.prediction-r.actual;fig,ax=plt.subplots(figsize=(8,4));r.boxplot(column='error',by='depot_id',ax=ax);ax.axhline(0,color='gray');fig.suptitle('');show(fig,'11_residuals')
for d in e.DEPOTS:print(d,acorr_ljungbox(r.query('depot_id==@d').error,lags=[7,14],return_df=True))''')
md('''<a id="interpretation"></a>
## 6. Interpretation and business scenarios
Level, trend and seasonal components are the natural interpretability mechanism for this univariate algorithm; SHAP feature attribution is not necessary. Forecast counts can be translated into illustrative staffing demand using a declared capacity assumption of 20 orders per worker per day. This is not a staffing optimisation or a verified productivity rate.''')
code('''models,meta=e.load_model();display(pd.DataFrame({d:{k:v for k,v in model.params.items() if np.isscalar(v)} for d,model in models.items()}).T)
future=pd.DataFrame({d:e.forecast(model,28) for d,model in models.items()},index=pd.date_range(full.date.max()+pd.Timedelta(days=1),periods=28));display(np.ceil(future.head(7)/20).astype(int));fig,ax=plt.subplots(figsize=(9,4));future.plot(ax=ax);ax.set_ylabel('Forecast orders/day');show(fig,'12_future')
fig,ax=plt.subplots(figsize=(9,4));forbidden=None
for d,model in models.items():ax.plot(np.asarray(model.season)[-7:],marker='o',label=d)
ax.legend();ax.set_title('Last weekly seasonal component (different units for multiplicative model)');show(fig,'13_seasonal_components')''')
md('''<a id="persistence"></a>
## 7. Persistence and limitations
Trusted supplied models are stored in SAVED_MODELS/ML15/supplied; local retraining writes to a separate folder. Reload checks validate hash, depot coverage and nonnegative finite forecasts. Generated allocation data cannot establish actual commercial accuracy. Weekly seasonality does not explicitly model annual holidays, forecast intervals are not implemented and 28-day forecasts are not independently evaluated. Forecast totals are not constrained to match ML03 predictions; only historical counts reconcile.''')
code('''e.verify(); print('All supplied depot models verified.')''')
n=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}});NotebookClient(n,timeout=180,resources={'metadata':{'path':str(p)}}).execute();nb.write(n,p/'ML15_Depot_Workload.ipynb')
