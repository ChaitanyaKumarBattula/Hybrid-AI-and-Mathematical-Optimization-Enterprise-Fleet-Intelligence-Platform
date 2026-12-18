"""CPU FP-growth and Apriori, bounded to itemsets of at most three categories."""
import argparse,csv,json,hashlib,math,time,random,itertools
from pathlib import Path
from collections import Counter,defaultdict
P=Path(__file__).resolve().parent; ROOT=P.parents[1]; DATA=P/'DATASETS'; RESULTS=P/'RESULTS'
ITEMS=['Electronics','Accessories','Books','Stationery','Apparel','Footwear','Homeware','Kitchenware','Personal care','Cleaning','Sports','Toys']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x): p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
def generate():
 r=random.Random(1701); DATA.mkdir(exist_ok=True)
 with (DATA/'shipments.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.writer(f);w.writerow(['shipment_id','period','split','items'])
  for i in range(12000):
   group=r.randrange(6); b={ITEMS[group*2]};
   if r.random()<(.72 if i<10200 else .60):b.add(ITEMS[group*2+1])
   for item in ITEMS:
    if r.random()<.10:b.add(item)
   w.writerow([f'SH{i+1:05}',i//100,'train' if i<8400 else 'validation' if i<10200 else 'test','|'.join(sorted(b))])
 dump(DATA/'manifest.json',{'provenance':'Programmatically generated shipment baskets; no commercial records; later period changes pair propensity.','files':{'shipments.csv':sha(DATA/'shipments.csv')}})
def load():
 d=defaultdict(list)
 with (DATA/'shipments.csv').open(encoding='utf-8') as f:
  for row in csv.DictReader(f):d[row['split']].append(frozenset(row['items'].split('|')))
 return d
class Node:
 def __init__(self,item=None,parent=None):self.item=item;self.parent=parent;self.count=0;self.children={}
def tree(paths,minimum):
 counts=Counter()
 for items,w in paths:
  for x in items:counts[x]+=w
 freq={x:c for x,c in counts.items() if c>=minimum}; root=Node(); header=defaultdict(list)
 for items,w in paths:
  cur=root
  for x in sorted((x for x in items if x in freq),key=lambda x:(-freq[x],x)):
   if x not in cur.children:
    cur.children[x]=Node(x,cur);header[x].append(cur.children[x])
   cur=cur.children[x];cur.count+=w
 return freq,header
def fp_growth(baskets,min_support,max_len=3):
 minimum=math.ceil(min_support*len(baskets)); out={}
 def mine(paths,prefix):
  freq,header=tree(paths,minimum)
  for x in sorted(freq,key=lambda x:(freq[x],x)):
   k=tuple(sorted(prefix+(x,)));out[k]=freq[x]
   if len(k)>=max_len:continue
   conditional=[]
   for node in header[x]:
    cur=node.parent;path=[]
    while cur.item is not None:path.append(cur.item);cur=cur.parent
    if path:conditional.append((path,node.count))
   mine(conditional,prefix+(x,))
 mine([(b,1) for b in baskets],());return out
def apriori(baskets,min_support,max_len=3):
 minimum=math.ceil(min_support*len(baskets));out={};prev=set()
 for k in range(1,max_len+1):
  c=Counter()
  for b in baskets:
   for t in itertools.combinations(sorted(b),k):
    if k==1 or all(s in prev for s in itertools.combinations(t,k-1)):c[t]+=1
  prev={t for t,n in c.items() if n>=minimum};out.update({t:c[t] for t in prev})
 return out
def measure(baskets,a,b):
 a=set(a);b=set(b);n=len(baskets); pa=sum(a<=x for x in baskets)/n;pb=sum(b<=x for x in baskets)/n;pab=sum(a|b<=x for x in baskets)/n
 conf=pab/pa if pa else 0
 return dict(support=pab,confidence=conf,lift=conf/pb if pb else 0,leverage=pab-pa*pb,conviction=(1-pb)/(1-conf) if conf<1 else None,antecedent_count=round(pa*n))
def rules(counts,n,confidence=.35):
 out=[]
 for t,c in sorted(counts.items()):
  if len(t)<2:continue
  for k in range(1,len(t)):
   for a in itertools.combinations(t,k):
    b=tuple(x for x in t if x not in a);pa=counts[a]/n;pb=counts[b]/n;ps=c/n;cf=ps/pa;lift=cf/pb
    if cf>=confidence and lift>1:out.append(dict(a=list(a),b=list(b),support=ps,confidence=cf,lift=lift,leverage=ps-pa*pb,conviction=(1-pb)/(1-cf) if cf<1 else None))
 return out
def train(source):
 d=load();tr=d['train'];va=d['validation'];te=d['test'];start=time.perf_counter(); trials=[]; candidates=[]
 for s in [.02,.04,.06]:
  t=time.perf_counter();f=fp_growth(tr,s);fp_sec=time.perf_counter()-t;t=time.perf_counter();a=apriori(tr,s);ap_sec=time.perf_counter()-t;assert f==a
  rs=rules(f,len(tr));v=[measure(va,r['a'],r['b']) for r in rs]; stable=sum(m['confidence']>=.35 and m['lift']>1 and m['support']>=s for m in v); frac=stable/len(rs) if rs else 0
  trials.append(dict(support=s,itemsets=len(f),rules=len(rs),stable=stable,stable_fraction=frac,fp_seconds=fp_sec,apriori_seconds=ap_sec));candidates.append((frac,stable,s,rs,f))
 _,_,s,rs,f=max(candidates,key=lambda x:(x[0],x[1],x[2])); evaluations=[]
 for r in rs:evaluations.append(dict(rule=r,validation=measure(va,r['a'],r['b']),test=measure(te,r['a'],r['b'])))
 stable=sum(z['test']['confidence']>=.35 and z['test']['lift']>1 and z['test']['support']>=s for z in evaluations)
 artifact={'support':s,'confidence':.35,'max_len':3,'itemsets':[{'items':list(k),'count':v} for k,v in sorted(f.items())],'rules':rs}; dest=ROOT/'SAVED_MODELS'/'ML17'/source;dest.mkdir(parents=True,exist_ok=True);dump(dest/'rules.json',artifact)
 learning=[{'records':n,'itemsets':len(fp_growth(tr[:n],s)),'rules':len(rules(fp_growth(tr[:n],s),n))} for n in [1000,3000,6000,8400]]
 result={'counts':{k:len(v) for k,v in d.items()},'trials':trials,'selected_support':s,'rules':len(rs),'itemsets':len(f),'test_stable':stable,'test_stability':stable/len(rs) if rs else 0,'test_coverage':sum(any(set(r['a'])<=b for r in rs) for b in te)/len(te),'learning':learning,'evaluations':evaluations,'runtime_seconds':time.perf_counter()-start,'artifact_bytes':(dest/'rules.json').stat().st_size,'artifact_sha256':sha(dest/'rules.json')}
 dump(dest/'metadata.json',{'dataset_hash':sha(DATA/'shipments.csv'),'artifact_hash':result['artifact_sha256'],'test_stable':stable});dump(RESULTS/f'{source}_metrics.json',result);print(json.dumps({k:v for k,v in result.items() if k!='evaluations'},indent=2));return result
def verify(source):
 dest=ROOT/'SAVED_MODELS'/'ML17'/source;m=json.loads((dest/'metadata.json').read_text());a=json.loads((dest/'rules.json').read_text());assert sha(dest/'rules.json')==m['artifact_hash'];assert sha(DATA/'shipments.csv')==m['dataset_hash'];d=load();assert fp_growth(d['train'],a['support'])=={tuple(x['items']):x['count'] for x in a['itemsets']};z=[measure(d['test'],r['a'],r['b']) for r in a['rules']];assert sum(x['confidence']>=.35 and x['lift']>1 and x['support']>=a['support'] for x in z)==m['test_stable'];print('ML17 verification PASS')
def recommend(items,source='supplied'):
 if not items or not set(items)<=set(ITEMS):raise ValueError('Provide known nonempty item categories')
 a=json.loads((ROOT/'SAVED_MODELS'/'ML17'/source/'rules.json').read_text());return sorted([r for r in a['rules'] if set(r['a'])<=set(items) and not set(r['b'])&set(items)],key=lambda r:(-r['lift'],-r['confidence']))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['generate','train','verify']);p.add_argument('--source',choices=['supplied','local'],default='supplied');a=p.parse_args();{'generate':lambda:generate(),'train':lambda:train(a.source),'verify':lambda:verify(a.source)}[a.action]()
