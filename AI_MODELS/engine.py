"""Deterministic, bounded classical AI demonstrations; no training or external services."""
import heapq, math, random, itertools
from collections import deque

NODES={'Depot':(0,0),'A':(2,1),'B':(1,3),'C':(4,2),'D':(4,4),'E':(6,3)}
EDGES=[('Depot','A',3),('Depot','B',4),('A','B',3),('A','C',3),('B','D',4),('C','D',2),('C','E',3),('D','E',3)]
CATALOG=[('Intelligent Route Finding','A* Search','Heuristic search'),('Shortest Delivery Path','Dijkstra','Weighted graph search'),('Alternative Route Discovery','Bidirectional Search','Unweighted graph search'),('Fleet Operational Decisions','Rule-Based Expert System','Knowledge-based AI'),('Shipment Prioritisation','Fuzzy Logic','Approximate reasoning'),('Driver and Vehicle Assignment','Constraint Satisfaction','Constraint-based AI'),('Multi-Stage Delivery Planning','STRIPS Planning','Automated planning'),('Logistics Disruption Management','Case-Based Reasoning','Similarity reasoning'),('Fleet Resource Allocation','Genetic Algorithm','Evolutionary computation'),('Multi-Stop Delivery Optimisation','Ant Colony Optimisation','Swarm intelligence'),('Dynamic Scheduling','Simulated Annealing','Metaheuristic search'),('Cooperative Fleet Coordination','Multi-Agent System','Distributed AI')]
def field(name,default,lo=None,hi=None,choices=None):
 return dict(name=name,default=default,**({'choices':choices} if choices else {'min':lo,'max':hi}))
def schema(n):
 if n<=3:return [field('origin','Depot',choices=list(NODES)),field('destination','E',choices=list(NODES)),field('closed_road','None',choices=['None']+[a+'-'+b for a,b,_ in EDGES])]
 return {4:[field('battery_percent',65,0,100),field('engine_temp_c',105,0,150),field('brake_fault','No',choices=['No','Yes'])],5:[field('hours_to_deadline',3,0,24),field('cargo_value_score',80,0,100)],6:[field('jobs',3,1,4),field('heavy_jobs',1,0,4)],7:[field('vehicle_ready','No',choices=['No','Yes']),field('cargo_loaded','No',choices=['No','Yes'])],8:[field('delay_minutes',45,0,180),field('vehicle_failure','No',choices=['No','Yes']),field('road_closed','Yes',choices=['No','Yes'])],9:[field('vehicles',8,3,12),field('demand_a',8,1,30),field('demand_b',12,1,30),field('demand_c',5,1,30)],10:[field('stops',5,2,5)],11:[field('jobs',5,2,7)],12:[field('agents',3,1,5),field('jobs',5,1,8)]}[n]
def validated(n,data):
 spec=schema(n)
 if set(data)!= {f['name'] for f in spec}:raise ValueError('Provide exactly the listed fields.')
 for f in spec:
  v=data[f['name']]
  if 'choices' in f:
   if v not in f['choices']:raise ValueError('Invalid '+f['name'])
  elif type(v) is not int or not f['min']<=v<=f['max']:raise ValueError('Invalid integer '+f['name'])
 return data

def graph(closed):
 g={k:{} for k in NODES}
 for a,b,w in EDGES:
  if closed!=a+'-'+b:g[a][b]=w;g[b][a]=w
 return g
def distance(a,b):return math.dist(NODES[a],NODES[b])
def search(n,d):
 g=graph(d['closed_road']);s,t=d['origin'],d['destination'];expanded=0
 if n==3:
  # Expand complete BFS layers from both ends, then choose minimum combined depth.
  def bfs(start):
   paths={start:[start]};q=deque([start]);seen=0
   while q:
    a=q.popleft();seen+=1
    for b in g[a]:
     if b not in paths:paths[b]=paths[a]+[b];q.append(b)
   return paths,seen
  # Bidirectional layer expansion with a meeting point; stop when frontiers intersect.
  p={s:[s]};r={t:[t]};front={s};back={t};meet=set(p)&set(r)
  while front and back and not meet:
   new=set()
   for a in sorted(front):
    expanded+=1
    for b in g[a]:
     if b not in p:p[b]=p[a]+[b];new.add(b)
   front=new;meet=set(p)&set(r)
   if meet:break
   new=set()
   for a in sorted(back):
    expanded+=1
    for b in g[a]:
     if b not in r:r[b]=r[a]+[b];new.add(b)
   back=new;meet=set(p)&set(r)
  path=[] if not meet else min((p[x]+r[x][-2::-1] for x in meet),key=lambda x:(len(x),x))
 else:
  q=[(distance(s,t) if n==1 else 0,0,s,[s])];best={s:0};path=[]
  while q:
   _,cost,a,p=heapq.heappop(q)
   if cost!=best[a]:continue
   expanded+=1
   if a==t:path=p;break
   for b,w in g[a].items():
    new=cost+w
    if new<best.get(b,math.inf):best[b]=new;heapq.heappush(q,(new+(distance(b,t) if n==1 else 0),new,b,p+[b]))
 return {'path':path,'cost':sum(g[a][b] for a,b in zip(path,path[1:])) if path else None,'hops':len(path)-1 if path else None,'expanded_nodes':expanded,'objective':'minimum hops' if n==3 else 'minimum weighted cost','roads':[{'from':a,'to':b,'cost':w} for a,b,w in EDGES if b in g[a]]}

def run(n,data):
 d=validated(n,data);rng=random.Random(42)
 if n<=3:return search(n,d)
 if n==4:
  rules=[]
  if d['brake_fault']=='Yes':rules.append('Brake fault: prohibit dispatch')
  if d['engine_temp_c']>=100:rules.append('High engine temperature: prohibit dispatch')
  if d['battery_percent']<25:rules.append('Low battery: recharge before dispatch')
  return {'decision':'HOLD' if rules else 'ELIGIBLE','fired_rules':rules or ['No hold rule fired'],'limitation':'Illustrative rules; not certified safety thresholds'}
 if n==5:
  u=max(0,1-d['hours_to_deadline']/12);v=d['cargo_value_score']/100
  strengths=[min(u,v),min(u,1-v),min(1-u,v),min(1-u,1-v)];score=sum(a*b for a,b in zip(strengths,[100,80,55,15]))/sum(strengths)
  return {'priority_score':round(score,3),'memberships':{'urgent':u,'high_value':v},'rule_strengths':dict(zip(['urgent_high','urgent_low','relaxed_high','relaxed_low'],strengths)),'method':'Min conjunction, weighted singleton defuzzification'}
 if n==6:
  if d['heavy_jobs']>d['jobs']:raise ValueError('Heavy jobs cannot exceed total jobs')
  # two heavy-capable vehicles, four drivers/vehicles with unique assignments
  checks=0
  for p in itertools.permutations(range(4),d['jobs']):
   checks+=1
   if all(p[j]<2 for j in range(d['heavy_jobs'])):return {'status':'FEASIBLE','assignments':[{'job':j+1,'driver':v+1,'vehicle':v+1,'heavy':j<d['heavy_jobs']} for j,v in enumerate(p)],'candidates_checked':checks}
  return {'status':'INFEASIBLE','assignments':[],'candidates_checked':checks}
 if n==7:
  start=frozenset(k for k,v in [('ready',d['vehicle_ready']),('loaded',d['cargo_loaded'])] if v=='Yes');actions=[('Prepare vehicle',set(),{'ready'},set()),('Load cargo',{'ready'},{'loaded'},set()),('Dispatch',{'ready','loaded'},{'enroute'},set()),('Deliver',{'enroute'},{'delivered'},{'enroute','loaded'})];q=deque([(start,[])]);seen={start}
  while q:
   state,plan=q.popleft()
   if 'delivered' in state:return {'plan':plan,'goal_reached':True,'states_discovered':len(seen)}
   for name,pre,add,delete in actions:
    if pre<=state:
     nxt=frozenset((state-delete)|add)
     if nxt not in seen:seen.add(nxt);q.append((nxt,plan+[name]))
  return {'goal_reached':False,'plan':[]}
 if n==8:
  cases=[(20,0,0,'Notify customer'),(60,0,1,'Reroute'),(90,1,0,'Assign replacement vehicle'),(120,1,1,'Replace vehicle and reroute')];x=(d['delay_minutes'],int(d['vehicle_failure']=='Yes'),int(d['road_closed']=='Yes'));rank=sorted([{'action':a,'distance':round(abs(x[0]-t)/180+abs(x[1]-f)+abs(x[2]-c),4)} for t,f,c,a in cases],key=lambda z:z['distance']);return {'recommendation':rank[0]['action'],'retrieved_cases':rank,'limitation':'Four illustrative cases; operator review required'}
 if n==9:
  total=d['vehicles'];dem=[d['demand_a'],d['demand_b'],d['demand_c']]
  def cost(p):return sum(max(0,x-3*p.count(i))**2 for i,x in enumerate(dem))
  pop=[[rng.randrange(3) for _ in range(total)] for _ in range(40)];baseline=cost([i%3 for i in range(total)]);history=[]
  for _ in range(50):
   pop.sort(key=cost);history.append(cost(pop[0]));elite=pop[:10];new=elite[:]
   while len(new)<40:
    a,b=rng.sample(elite,2);k=rng.randrange(1,total);p=a[:k]+b[k:];p[rng.randrange(total)]=rng.randrange(3);new.append(p)
   pop=new
  best=min(pop,key=cost);exact=min(sum(max(0,x-3*v)**2 for x,v in zip(dem,[a,b,total-a-b])) for a in range(total+1) for b in range(total-a+1));return {'allocation':dict(zip('ABC',[best.count(i) for i in range(3)])),'objective':cost(best),'round_robin_baseline':baseline,'exact_reference':exact,'best_history':history,'seed':42}
 if n==10:
  stops=list(NODES)[1:1+d['stops']];nodes=['Depot']+stops;pher={(a,b):1.0 for a in nodes for b in nodes if a!=b}
  def cost(p):return sum(distance(a,b) for a,b in zip(['Depot']+p,p+['Depot']))
  best=stops[:];history=[]
  for _ in range(40):
   tours=[]
   for _ in range(12):
    p=[];remain=stops[:];a='Depot'
    while remain:
     b=rng.choices(remain,weights=[pher[a,z]/distance(a,z)**2 for z in remain])[0];p.append(b);remain.remove(b);a=b
    tours.append(p)
   best=min([best]+tours,key=cost);history.append(round(cost(best),5))
   for k in pher:pher[k]=max(.001,pher[k]*.8)
   for p in tours:
    for a,b in zip(['Depot']+p,p+['Depot']):pher[a,b]+=1/cost(p)
  return {'tour':['Depot']+best+['Depot'],'objective':cost(best),'input_order_baseline':cost(stops),'exact_reference':min(cost(list(p)) for p in itertools.permutations(stops)),'best_history':history,'seed':42,'units':'Euclidean map units'}
 if n==11:
  jobs=list(range(d['jobs']));duration=[4,2,7,3,6,2,5];deadline=[5,8,10,12,13,15,17];weight=[2,1,3,1,4,2,3]
  def cost(p):
   t=0;c=0
   for j in p:t+=duration[j];c+=weight[j]*max(0,t-deadline[j])
   return c
  p=jobs[:];best=p[:];history=[]
  for i in range(400):
   a,b=rng.sample(range(len(p)),2);q=p[:];q[a],q[b]=q[b],q[a];delta=cost(q)-cost(p);temp=max(.05,20*.985**i)
   if delta<=0 or rng.random()<math.exp(-delta/temp):p=q
   if cost(p)<cost(best):best=p[:]
   if i%10==0:history.append(cost(best))
  return {'schedule':[j+1 for j in best],'weighted_tardiness':cost(best),'input_order_baseline':cost(jobs),'exact_reference':min(cost(q) for q in itertools.permutations(jobs)),'best_history':history,'seed':42}
 if n==12:
  agents=[{'id':i+1,'available':0,'position':'Depot'} for i in range(d['agents'])];assign=[]
  for j in range(d['jobs']):
   dest=list(NODES)[1+j%5];bids=[a['available']+distance(a['position'],dest)+1 for a in agents];winner=min(range(len(agents)),key=lambda i:(bids[i],i));a=agents[winner];a['available']=bids[winner];a['position']=dest;assign.append({'job':j+1,'destination':dest,'winner':a['id'],'bids':[round(x,3) for x in bids],'completion':round(a['available'],3)})
  return {'assignments':assign,'makespan':round(max(a['available'] for a in agents),3),'protocol':'Central auction coordinator with independent vehicle bid calculations','limitation':'Simulated agents; not distributed processes'}
