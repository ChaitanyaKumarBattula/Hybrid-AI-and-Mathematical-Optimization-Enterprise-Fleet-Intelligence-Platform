"""Hybrid route planning on generated operational fixtures. No training."""
import heapq, math, time, random
from functools import lru_cache
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from WEB_APP import models as ml
CASES=[('01','Normal delivery','Three corridors; compare minimum predicted travel time with Dijkstra.'),('02','Depot departure','Different origin; verify feasible route.'),('03','Equal alternatives','Symmetric branches with identical features; either optimum acceptable.'),('04','One-way restriction','Directed roads; no reverse traversal.'),('05','Regional network','1,000 nodes; compare reference cost and expansions.'),('06','Peak traffic','Higher congestion on central corridor; compare off-peak result.'),('07','Heavy truck','12-tonne truck cannot cross 8-tonne bridge.'),('08','Large network','10,000 nodes; measure actual inference and search time.'),('09','Road closure','Close central connection; search for legal detour.'),('10','Isolated destination','Remove all incoming roads; report no route.'),('11','Same location','Zero travel and fuel; no road traversal.'),('12','Invalid road data','Negative distance must be rejected before inference.')]
DEFAULT=dict(vehicle_weight=12,load_fraction=.65,vehicle_type='truck',weather='clear',departure_hour=9,vehicle_age_years=4,deadline=90)
def config(case):
 if case not in {x[0] for x in CASES}:raise ValueError('Unknown scenario')
 d=dict(DEFAULT)
 if case in ('01','02','03','04','05','06','08','09','10','11','12'):d['vehicle_weight']=7
 if case in ('06','07'):d['departure_hour']=17
 if case in ('05','08'):d['deadline']=2000
 return d

def fixture(case):
 if case in ('05','08'):
  w,h=(40,25) if case=='05' else (100,100); nodes={str(y*w+x):(x*4.,y*4.) for y in range(h) for x in range(w)}; pairs=[]
  for y in range(h):
   for x in range(w):
    a=str(y*w+x)
    if x+1<w:pairs.append((a,str(y*w+x+1)))
    if y+1<h:pairs.append((a,str((y+1)*w+x)))
  pairs += [(b,a) for a,b in pairs]; s,t='0',str(w*h-1)
 else:
  nodes={'A':(0,0),'B':(8,8),'C':(16,8),'D':(8,0),'E':(16,0),'F':(24,0),'G':(8,-8),'H':(16,-8)}
  pairs=[('A','B'),('B','C'),('C','F'),('A','D'),('D','E'),('E','F'),('A','G'),('G','H'),('H','F')]
  if case!='04':pairs += [(b,a) for a,b in pairs]
  s,t=('B' if case=='02' else 'A'),('A' if case=='11' else 'F')
  if case=='03':pairs=[(a,b) for a,b in pairs if a not in ('D','E') and b not in ('D','E')]
  if case=='10':pairs=[(a,b) for a,b in pairs if b!='F']
 edges=[];rng=random.Random(42)
 for a,b in pairs:
  dist=math.dist(nodes[a],nodes[b]); central={a,b}=={'D','E'}
  traffic=.35 if case=='03' else (.99 if case in ('06','07') and (a in ('D','E') or b in ('D','E')) else .15 if central else .20)
  if case in ('05','08'):traffic=rng.uniform(.15,.75)
  edges.append(dict(a=a,b=b,distance_km=-1 if case=='12' and not edges else dist,traffic_index=traffic,historical_speed_kph=55 if case=='03' else 65 if central else 50,road_type='urban',gradient_pct=1.0,weight_limit=8 if {a,b}=={'B','C'} else 40,closed=case=='09' and central,upstream_occupancy=.12+.65*traffic,upstream_flow=350+1700*traffic-1000*traffic**2,incident_indicator=0))
 return nodes,edges,s,t

def validate(d):
 if set(d)!=set(DEFAULT):raise ValueError('Supply exactly the business inputs')
 for k,lo,hi in [('vehicle_weight',1,40),('load_fraction',0,1),('departure_hour',0,23),('vehicle_age_years',1,12),('deadline',1,10000)]:
  v=d[k]
  if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError('Invalid '+k)
 if int(d['departure_hour'])!=d['departure_hour'] or d['vehicle_type'] not in ('truck','light_truck','van') or d['weather'] not in ('clear','rain','fog'):raise ValueError('Invalid vehicle, weather or departure hour')

def search(nodes,edges,s,t,heuristic=True):
 adj={n:[] for n in nodes}; ratio=min((e['minutes']/e['distance_km'] for e in edges),default=0) if heuristic else 0
 for e in edges:adj[e['a']].append(e)
 def h(a):return ratio*math.dist(nodes[a],nodes[t])
 q=[(h(s),0,s)]; best={s:0};prev={};expanded=0
 while q:
  _,g,a=heapq.heappop(q)
  if g!=best[a]:continue
  expanded+=1
  if a==t:
   path=[t]
   while path[-1]!=s:path.append(prev[path[-1]])
   return list(reversed(path)),g,expanded,ratio
  for e in adj[a]:
   b=e['b'];v=g+e['minutes']
   if v<best.get(b,math.inf):best[b]=v;prev[b]=a;heapq.heappush(q,(v+h(b),v,b))
 return [],None,expanded,ratio

def constraints(case):
 config(case);nodes,roads,s,t=fixture(case)
 return {'origin':s,'destination':t,'total_roads':len(roads),'roads':roads if len(nodes)<=100 else [],'bridge_editable':any({e['a'],e['b']}=={'B','C'} for e in roads)}

def execute(case,d):
 config(case)
 d=dict(d);override=d.pop('bridge_weight_limit',None)
 validate(d);nodes,roads,s,t=fixture(case)
 if override is not None:
  if type(override) not in (int,float) or not math.isfinite(override) or not 1<=override<=40:raise ValueError('Invalid bridge weight limit')
  if not any({e['a'],e['b']}=={'B','C'} for e in roads):raise ValueError('Scenario has no editable bridge')
  for e in roads:
   if {e['a'],e['b']}=={'B','C'}:e['weight_limit']=override

 if any(not math.isfinite(e['distance_km']) or e['distance_km']<=0 for e in roads):raise ValueError('Invalid road distance: must be positive and finite')
 legal=[dict(e) for e in roads if not e['closed'] and e['weight_limit']>=d['vehicle_weight']];start=time.perf_counter()
 if legal and s!=t:
  features=[];fuel=[];traffic=[]
  for e in legal:
   x={k:e[k] for k in ('distance_km','traffic_index','historical_speed_kph','road_type')};x.update({k:d[k] for k in ('departure_hour','load_fraction','vehicle_type','weather')});features.append(x);fuel.append(dict(x,vehicle_age_years=d['vehicle_age_years'],gradient_pct=e['gradient_pct']));traffic.append({**{k:e[k] for k in ('historical_speed_kph','road_type','upstream_occupancy','upstream_flow','incident_indicator')},'departure_hour':d['departure_hour'],'rain_indicator':int(d['weather']=='rain')})
  # Validate unique rows rather than thousands of duplicate rows; exact same model schema.
  def infer(n,rows):
   frame=pd.DataFrame(rows); unique=frame.drop_duplicates(); cols=[f['name'] for f in ml.schema(n)]
   for x in unique.to_dict('records'):ml.validate(n,x)
   return ml.artifact(n).predict(frame[cols])
  times=infer(1,features); fuels=infer(4,fuel); classes=infer(12,traffic)
  for e,m,f,c in zip(legal,times,fuels,classes):
   if not math.isfinite(m) or m<=0 or not math.isfinite(f) or f<0:raise RuntimeError('Nonphysical model output; no recommendation')
   e.update(minutes=float(m),fuel_litres=float(f),congestion_class=str(c))
 elif s==t:legal=[]
 infer_ms=(time.perf_counter()-start)*1000;start=time.perf_counter();path,cost,expanded,ratio=search(nodes,legal,s,t);astar_ms=(time.perf_counter()-start)*1000
 start=time.perf_counter();_,ref,ref_exp,_=search(nodes,legal,s,t,False);dijkstra_ms=(time.perf_counter()-start)*1000
 # Independent SciPy weighted-graph reference.
 index={n:i for i,n in enumerate(nodes)};matrix=csr_matrix(([e['minutes'] for e in legal],([index[e['a']] for e in legal],[index[e['b']] for e in legal])),shape=(len(nodes),len(nodes)));oracle=float(dijkstra(matrix,directed=True,indices=index[s])[index[t]]);oracle=None if not math.isfinite(oracle) else oracle
 match=(cost is None and oracle is None) or (cost is not None and oracle is not None and math.isclose(cost,oracle,rel_tol=1e-9,abs_tol=1e-8));
 if not match:raise RuntimeError('Reference mismatch; no recommendation')
 lookup={(e['a'],e['b']):e for e in legal};selected=[lookup[a,b] for a,b in zip(path,path[1:])];fuel_total=sum(e['fuel_litres'] for e in selected) if path else None
 rejections=[dict(a=e['a'],b=e['b'],reason='; '.join((["Road closed"] if e['closed'] else [])+(["Gross vehicle weight exceeds limit"] if e['weight_limit']<d['vehicle_weight'] else []))) for e in roads if e['closed'] or e['weight_limit']<d['vehicle_weight']]
 return dict(case=case,inputs=d,bridge_weight_limit_override=override,road_predictions=legal if len(nodes)<=100 else [],road_rejections=rejections[:100],origin=s,destination=t,status='UNREACHABLE' if not path else 'DEADLINE_MET' if cost<=d['deadline'] else 'DEADLINE_MISSED',path=path,travel_minutes=cost,fuel_litres=fuel_total,deadline_margin=None if cost is None else d['deadline']-cost,network_nodes=len(nodes),network_edges=len(roads),excluded_edges=sum(e['closed'] or e['weight_limit']<d['vehicle_weight'] for e in roads),astar_expanded=expanded,dijkstra_expanded=ref_exp,dijkstra_cost=ref,scipy_cost=oracle,reference_match=match,heuristic_minutes_per_km=ratio,inference_ms=infer_ms,astar_ms=astar_ms,dijkstra_ms=dijkstra_ms,selected_edges=selected,graph_nodes=nodes if len(nodes)<=100 else {n:nodes[n] for n in path},graph_edges=roads if len(nodes)<=100 else [],models={'ML01':'Travel time: additive search cost','ML04':'Fuel: advisory total along selected path','ML12':'Congestion class: advisory per selected edge'},limitations='Generated road data; trip-trained models applied to road legs within input bounds, not validated for real segment-level or multi-leg predictions. Frozen traffic snapshot; fuel and congestion do not affect the time objective. No live routing.')
