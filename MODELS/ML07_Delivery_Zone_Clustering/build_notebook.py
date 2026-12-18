from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient
P=Path(__file__).resolve().parent
sections=[]
def md(s): sections.append(nb.v4.new_markdown_cell(s))
def code(s): sections.append(nb.v4.new_code_cell(s))
md('# Enterprise Logistics Intelligence and Fleet Optimisation Platform\n**By CHAITANYA KUMAR BATTULA**\n\n## ML-07 — Delivery Zone Clustering | DBSCAN\nThe planned platform combines predictive ML with search, routing and constrained optimisation. This module discovers geographic delivery zones for dispatcher review; zones are not vehicle routes.')
names=['Business problem','Mathematical foundations','Data and variables','Exploratory analysis','Spatial relationships','Parameter selection','Dataset adequacy','Independent evaluation','Explainability and scenarios','Persistence and limitations']
md('## Contents\n'+'\n'.join(f'{i}. [{n}](#s{i})' for i,n in enumerate(names,1)))
def head(i,body): md(f'<a id="s{i}"></a>\n## {i:02d}. {names[i-1]}\n{body}')
head(1,'Discover dense areas of delivery activity without specifying the number of clusters in advance. Flag isolated stops for manual allocation. Capacity and road connectivity belong to the downstream routing engine.')
head(2,r'DBSCAN defines a core point by at least $m$ observations (including itself) in its $\epsilon$ neighbourhood. Density-connected core points form clusters; reachable border points join them. Remaining points receive label −1. Haversine distance is $2R\arcsin\sqrt{\sin^2(\Delta\phi/2)+\cos\phi_1\cos\phi_2\sin^2(\Delta\lambda/2)}$. Angles are radians, R = 6371.0088 km. Unlike K-means, DBSCAN can leave points unassigned. Ball-tree queries accelerate neighbourhood search; dense cases can still consume quadratic memory.')
code('''from engine import *
import matplotlib.pyplot as plt
from IPython.display import display
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors
plt.rcParams.update({'figure.dpi':110,'axes.spines.top':False,'axes.spines.right':False})
def show(name):
    plt.tight_layout(); plt.savefig(P/'CHARTS'/f'{name}.png',dpi=140,bbox_inches='tight'); plt.show(); plt.close()
tr,va,te=[load(n) for n in ('train','validation','test')]
folder=ROOT/'SAVED_MODELS'/'ML07'/'supplied'; meta=json.loads((folder/'metadata.json').read_text()); model=joblib.load(folder/'pipeline.joblib')
fig,ax=plt.subplots(figsize=(6,3)); ax.add_patch(plt.Circle((0,0),1,fill=False,color='teal',ls='--')); ax.scatter([0,.2,-.4,.3,2],[0,.3,.2,-.4,.5],c=['navy']*4+['orange']); ax.set(xlim=(-1.5,2.5),ylim=(-1.3,1.3),aspect='equal',title='Conceptual epsilon neighbourhood'); show('01_algorithm')''')
head(3,'Latitude and longitude in degrees are the only model inputs. Reference zones are generator labels, used exclusively for evaluation. Records are programmatically generated fictional locations, with six designed centers and dispersed background stops. No measured delivery addresses. Independent draws, not geographic transfer.')
code('''display(pd.read_csv(D/'DATA_DICTIONARY.csv')); display(tr[X].describe()); display(pd.DataFrame({'rows':[len(tr),len(va),len(te)],'missing':[tr[X].isna().sum().sum(),va[X].isna().sum().sum(),te[X].isna().sum().sum()]},index=['train','validation','test']))
print('Duplicate training IDs:',tr.location_id.duplicated().sum())''')
head(4,'Inspect geographic spread and marginal distributions using training data. The map is a coordinate scatter, not a road map.')
code('''plt.figure(figsize=(7,5)); plt.scatter(tr.longitude,tr.latitude,s=5,alpha=.45); plt.xlabel('Longitude'); plt.ylabel('Latitude'); plt.title('Training delivery locations'); show('02_locations')
tr[X].hist(figsize=(8,3),bins=35,color='teal'); show('03_distributions')''')
head(5,'No supervised Y exists. Spatial neighbourhoods are the relevant relationship; simple latitude-longitude correlation is descriptive only and does not establish causality. The k-distance curve helps examine density variation.')
code('''print('Spearman latitude/longitude:',spearmanr(tr.latitude,tr.longitude).statistic)
for k in (5,10,20):
    distances=NearestNeighbors(n_neighbors=k,metric='haversine',algorithm='ball_tree').fit(coords(tr)).kneighbors(coords(tr))[0][:,-1]*R
    plt.plot(np.sort(distances),label=f'k={k}')
plt.ylim(0,4); plt.ylabel('Neighbour distance (km)'); plt.xlabel('Sorted training locations'); plt.legend(); show('04_k_distance')''')
head(6,'Fifteen parameter combinations evaluated on validation locations. Maximise non-noise silhouette with coverage at least 80% and at least two clusters. Reference labels are not used for selection. Silhouette alone can favour discarding ambiguous points.')
code('''t=pd.read_csv(P/'RESULTS'/'tuning.csv'); display(t); print('Selected:',meta['eps_km'],meta['min_samples'])
for n,g in t.groupby('min_samples'): plt.plot(g.eps_km,g.silhouette_nonnoise,marker='o',label=f'min={n}')
plt.xlabel('Epsilon (km)'); plt.ylabel('Validation silhouette'); plt.legend(); show('05_tuning')
for n,g in t.groupby('min_samples'): plt.plot(g.eps_km,g.coverage,marker='o',label=f'min={n}')
plt.axhline(.8,ls='--'); plt.ylabel('Coverage'); plt.xlabel('Epsilon (km)'); plt.legend(); show('06_coverage')''')
head(7,'Fixed parameters, progressively larger training subsets. This is a density sensitivity experiment, not a supervised learning curve. Cluster topology may change as more points are added.')
code('''l=pd.read_csv(P/'RESULTS'/'learning.csv'); display(l); plt.plot(l.records,l.coverage,marker='o',label='Coverage'); plt.plot(l.records,l.ari,marker='s',label='Reference ARI'); plt.legend(); plt.xlabel('Training points'); show('07_adequacy')''')
head(8,'Compare with six-cluster K-means (given the generator cluster count, hence an informed baseline). ARI is permutation invariant. Silhouette excludes DBSCAN noise; therefore its value is not a fully like-for-like comparison with K-means. Noise precision and recall compare against generated background labels, which may overlap dense areas.')
code('''pred=assign(model,te); display(pd.DataFrame({'DBSCAN':meta['test'],'KMeans':meta['baseline_kmeans']})); print('Test records:',len(te))
for z in sorted(set(pred)):
    q=te[pred==z]; plt.scatter(q.longitude,q.latitude,s=9,label=str(z),alpha=.7,c='gray' if z==-1 else None)
plt.xlabel('Longitude'); plt.ylabel('Latitude'); plt.legend(ncol=2); plt.title('Held-out zone assignments'); show('08_clusters')
pd.Series(pred).value_counts().sort_index().plot.bar(color='teal'); plt.xlabel('Zone (-1 = unassigned)'); plt.ylabel('Stops'); show('09_zone_sizes')
display(pd.crosstab(te.reference_zone,pred))''')
head(9,'Assignment uses nearest training core point within epsilon; DBSCAN itself has no native predict method. This does not discover new zones in streaming data. Distances to the nearest core provide a transparent explanation; ambiguous boundaries need review.')
code('''samples=pd.DataFrame([[12.94,77.52],[13.10,77.57],[12.76,77.34]],columns=X); dist,_=BallTree(model.components_,metric='haversine').query(coords(samples),k=1); display(samples.assign(zone=assign(model,samples),nearest_core_km=dist[:,0]*R))
print('Core points:',len(model.core_sample_indices_),'of',len(tr)); plt.hist(dist[:,0]*R,bins=10); plt.xlabel('Scenario nearest core distance (km)'); show('10_scenario')''')
head(10,'The stored estimator contains core points and training labels. Reload with matching library versions; only load trusted artifacts. Independent local training is available via engine.py train --source local. No actual customer data, road-network constraints, unseen-region validation or production deployment. Zone IDs are arbitrary and may change after retraining.')
code('verify("supplied")')
n=nb.v4.new_notebook(cells=sections,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}}); NotebookClient(n,timeout=120,resources={'metadata':{'path':str(P)}}).execute(); nb.write(n,P/'ML07_Delivery_Zone_Clustering.ipynb')
