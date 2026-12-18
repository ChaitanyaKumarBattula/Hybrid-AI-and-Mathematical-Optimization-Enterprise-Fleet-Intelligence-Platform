from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient
P=Path(__file__).resolve().parent
m=nb.v4.new_markdown_cell;c=nb.v4.new_code_cell
cells=[m('''# Enterprise Logistics Intelligence and Fleet Optimisation Platform
## ML22 — Dynamic Fleet Dispatch | Tabular Q-Learning
**By CHAITANYA KUMAR BATTULA**

The platform combines 22 specialised models across 12 practical categories. This module learns how many vehicles to dispatch each shift, balancing service, costs and backlog in a programmatically generated environment.

[Environment](#environment) · [Training](#training) · [Evaluation](#evaluation) · [Robustness](#robustness) · [Policy](#policy) · [Reproduction](#reproduction)'''),m('''<a id="environment"></a>
## 1. Environment and theory
An agent observes backlog (0–12), demand regime (3 levels) and traffic (2 levels). It chooses 0–3 vehicles. Each vehicle provides 4 service slots in normal traffic or 3 in heavy traffic, with a stochastic one-slot capacity shock. New orders arrive after service. Overflow is lost; the backlog is capped at 12. Each episode is 24 shifts.

Reward = 4 × served − 5.5 × vehicles − 1.5 × unserved existing orders − 6 × overflow. These are designed utility points, not rupees. The state omits time-to-go; the stationary policy approximates a finite-horizon task.

Q-learning updates an action value towards the observed reward plus the discounted best next action value: $Q(s,a) \\leftarrow Q(s,a)+\\alpha[r+\\gamma\\max_{a'}Q(s',a')-Q(s,a)]$. Terminal transitions omit the next-state term. Epsilon-greedy exploration decays from 1 to 0.05. No neural network or GPU is required.'''),c('''import engine as e
import numpy as np, pandas as pd, matplotlib.pyplot as plt, json
from pathlib import Path
from IPython.display import display
plt.rcParams.update({'figure.figsize':(8,3.8),'axes.spines.top':False,'axes.spines.right':False})
metrics=json.loads((e.R/'metrics.json').read_text()); hist=pd.read_csv(e.R/'training_history.csv'); model=json.loads((e.ROOT/'SAVED_MODELS/ML22/supplied/model.json').read_text()); q=np.array(model['q']); visits=np.array(model['visits']); charts=e.P/'CHARTS'; charts.mkdir(exist_ok=True)
def show(name):
    plt.tight_layout(); plt.savefig(charts/(name+'.png'),dpi=160,bbox_inches='tight'); plt.show(); plt.close()
print('States:',np.prod(q.shape[:-1]),'Actions:',q.shape[-1]); print('Training runs:',metrics['runs'],'Episodes/run:',e.N,'Total transitions:',metrics['runs']*e.N*e.H)
print('Independent scenarios: validation 300, test 500, stress 500')
for split in ['validation','test','stress']:
    d,t,a,s,b=e.load(split); print(split,'mean arrivals',a.mean(),'heavy traffic share',t[:,:-1].mean())
fig,ax=plt.subplots(); ax.hist(e.load('test')[2].ravel(),bins=np.arange(0,22)-.5,color='#2563eb',alpha=.8); ax.set(xlabel='Orders arriving per shift',ylabel='Frequency',title='Held-out demand distribution'); show('01_demand')'''),m('''<a id="training"></a>
## 2. Training records and tuning
Three learning-rate/discount combinations, five seeds each, 2,000 episodes per run. Validation mean reward determines the configuration; the best validation seed is persisted. Test and stress scenarios are not used for tuning. Learning curves show 100-episode rolling averages, not fabricated or interpolated convergence.'''),c('''display(pd.DataFrame(metrics['tuning']))
b=metrics['configuration']; chosen=hist[(hist.alpha==b['alpha'])&(hist.gamma==b['gamma'])]; wide=chosen.pivot(index='episode',columns='seed',values='reward'); smooth=wide.rolling(100,min_periods=100).mean()
fig,ax=plt.subplots();
for seed in smooth: ax.plot(smooth.index,smooth[seed],alpha=.75,label=str(seed))
ax.set(title='Training rewards across five seeds (100-episode rolling mean)',xlabel='Episode',ylabel='Reward points'); ax.legend(ncol=3); show('02_seed_curves')
fig,ax=plt.subplots(); ax.plot(smooth.index,smooth.mean(axis=1),color='#008000',label='Seed mean'); ax.fill_between(smooth.index,smooth.min(axis=1),smooth.max(axis=1),alpha=.2,color='#008000',label='Seed range'); ax.set(title='Training stability across seeds',xlabel='Episode',ylabel='Reward points'); ax.legend(); show('03_seed_band')
fig,ax=plt.subplots();
for (a,g),group in hist.groupby(['alpha','gamma']):
    series=group.groupby('episode').reward.mean().rolling(100).mean(); ax.plot(series.index,series,label=f'alpha={a}, gamma={g}')
ax.set(title='Hyperparameter learning curves',xlabel='Episode',ylabel='Mean reward'); ax.legend(); show('04_tuning')
print('First 100 vs last 100 episode mean rewards by seed:'); display(pd.DataFrame({'first100':wide.head(100).mean(),'last100':wide.tail(100).mean()}))
fig,ax=plt.subplots(); ax.plot(wide.index,np.maximum(.05,1-wide.index.to_numpy()/ (e.N*.75)),color='#a21caf'); ax.set(title='Exploration schedule',xlabel='Episode',ylabel='Epsilon'); show('05_epsilon')'''),m('''<a id="evaluation"></a>
## 3. Independent policy evaluation
All policies receive identical exogenous arrivals, traffic and shocks. Reward is a utility, not accuracy; service and overflow metrics must also be inspected. The greedy baseline dispatches enough vehicles to cover existing backlog (up to three), ignoring future uncertainty.'''),c('''test=pd.DataFrame(metrics['test']).T; display(test.round(3)); fig,ax=plt.subplots(); test.reward.plot.bar(ax=ax,color=['#64748b']* (len(test)-1)+['#008000']); ax.set(title='Held-out episode reward',ylabel='Mean reward points'); plt.xticks(rotation=20); show('06_policy_reward')
fig,ax=plt.subplots(); test[['lost','waiting','fleet_shifts']].plot.bar(ax=ax); ax.set(title='Service and resource trade-offs',ylabel='Mean per episode'); plt.xticks(rotation=20); show('07_operations')
paired=e.evaluate(q,e.load('test')).reward-e.evaluate('greedy',e.load('test')).reward; print('Paired Q minus greedy:',paired.mean(),'approximate 95% CI:',(paired.mean()-1.96*paired.sem(),paired.mean()+1.96*paired.sem()))
fig,ax=plt.subplots(); ax.hist(paired,bins=30,color='#0d9488'); ax.axvline(0,color='#dc2626'); ax.set(title='Paired reward difference versus greedy',xlabel='Q-learning minus greedy',ylabel='Episodes'); show('08_paired')'''),m('''<a id="robustness"></a>
## 4. Stress and seed robustness
Stress increases arrivals by two per shift and fixes heavy traffic. This tests a distribution shift, not live fleet performance. All five independently trained seeds are evaluated on the same test scenarios.'''),c('''stress=pd.DataFrame(metrics['stress']).T; display(stress.round(3)); fig,ax=plt.subplots(); pd.DataFrame({'Normal':test.reward,'Stress':stress.reward}).plot.bar(ax=ax,color=['#2563eb','#ea580c']); ax.set(title='Stress performance versus ordinary test',ylabel='Mean reward'); plt.xticks(rotation=20); show('09_stress')
seeds=pd.DataFrame(metrics['seed_test']); display(seeds.round(3)); fig,ax=plt.subplots(); ax.bar(seeds.seed.astype(str),seeds.reward,color='#008000'); ax.axhline(test.loc['Greedy backlog','reward'],color='#ea580c',linestyle='--',label='Greedy'); ax.set(title='Held-out reward by independently trained seed',xlabel='Seed',ylabel='Mean reward'); ax.legend(); show('10_seed_test')'''),m('''<a id="policy"></a>
## 5. Policy interpretation
The table selects the action with maximum Q-value. Inspect the dispatch decisions and state-action visits to identify poorly explored situations.'''),c('''fig,axs=plt.subplots(1,2,figsize=(9,4));
for t,ax in enumerate(axs):
    im=ax.imshow(q[:,:,t,:].argmax(axis=-1).T,aspect='auto',vmin=0,vmax=3,cmap='viridis'); ax.set(title=['Normal traffic','Heavy traffic'][t],xlabel='Backlog',ylabel='Demand regime',yticks=[0,1,2],xticks=range(13))
fig.colorbar(im,ax=axs,ticks=range(4),label='Vehicles'); plt.savefig(charts/'11_policy.png',dpi=160,bbox_inches='tight'); plt.show(); plt.close()
fig,ax=plt.subplots(); ax.hist(visits.ravel(),bins=30,color='#7c3aed'); ax.set(title='State-action visit distribution',xlabel='Visits',ylabel='Count'); show('12_visits'); print('Visited',np.count_nonzero(visits),'of',visits.size,'state-action pairs')'''),m('''<a id="reproduction"></a>
## 6. Reproduction and limitations
The supplied model is a small JSON Q-table. Training can be repeated using root menu option 91; option 90 verifies the supplied model. The simulator is deliberately simplified: no vehicle identities, route geometry, driver hours, real costs or live integration. Constant learning rate and a finite training budget do not prove convergence. The selected seed is validation-selected and may overfit that set. Operational adoption requires real data and a constrained fleet environment.'''),c("e.verify('supplied')")]
book=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}}); path=P/'ML22_Dynamic_Fleet_Dispatch.ipynb'; nb.write(book,path); NotebookClient(book,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(P)}}).execute(); nb.write(book,path)
