"""Read-only operational dashboards and explicit-input ML advisory."""
from collections import Counter
from importlib.metadata import version, PackageNotFoundError
import platform
from fastapi import APIRouter, Request, HTTPException, Body
from .operations import db, templates
from . import models
router=APIRouter()
@router.get('/command-centre')
@router.get('/analytics-centre')
def page(request:Request):
 mode=request.url.path.strip('/');return templates.TemplateResponse(request=request,name='centres.html',context={'mode':mode,'title':'Command Centre' if mode=='command-centre' else 'Analytics Centre'})
@router.get('/api/centres/summary')
def summary():
 with db() as c:
  c.execute('BEGIN')
  shipments=[dict(r) for r in c.execute('SELECT * FROM shipments ORDER BY id')];vehicles=[dict(r) for r in c.execute('SELECT * FROM vehicles ORDER BY id')]
  counts={t:c.execute('SELECT count(*) FROM '+t).fetchone()[0] for t in ('customers','drivers','warehouses')}
 counts.update(shipments=len(shipments),vehicles=len(vehicles))
 statuses={k:0 for k in ('Registered','Assigned','In transit','Delivered','Cancelled')};statuses.update(Counter(s['status'] for s in shipments))
 busy={s['vehicle_id'] for s in shipments if s['status'] in ('Assigned','In transit')}
 ready=[v for v in vehicles if v['status']=='Available' and v['driver_id'] is not None and v['id'] not in busy]
 fleet={'Ready':len(ready),'Assigned / in transit':len(busy),'Maintenance':sum(v['status']=='Maintenance' for v in vehicles),'No driver':sum(v['status']=='Available' and v['driver_id'] is None and v['id'] not in busy for v in vehicles)}
 recommendations=[];pool=ready.copy()
 for s in sorted((x for x in shipments if x['status']=='Registered'),key=lambda x:(-x['weight'],x['id'])):
  candidates=[v for v in pool if v['capacity']>=s['weight']];v=min(candidates,key=lambda v:(v['capacity'],v['id'])) if candidates else None
  if v:pool.remove(v)
  recommendations.append(dict(shipment=s['id'],destination=s['destination'],weight=s['weight'],vehicle=v['registration'] if v else None,reason='Capacity and availability match' if v else 'No remaining compatible ready vehicle'))
 delivered=statuses['Delivered'];closed=delivered+statuses['Cancelled']
 destinations=Counter(s['destination'] for s in shipments);weights={k:round(sum(s['weight'] for s in shipments if s['status']==k),3) for k in statuses}
 return dict(counts=counts,statuses=statuses,fleet=fleet,weights=weights,destinations=dict(destinations.most_common(10)),delivery_share=round(100*delivered/closed,1) if closed else None,active_fleet_share=round(100*len(busy)/len(vehicles),1) if vehicles else None,recommendations=recommendations,registered=[{'id':s['id'],'destination':s['destination'],'weight':s['weight']} for s in shipments if s['status']=='Registered'])
@router.post('/api/centres/advisory')
def advisory(data:dict=Body(...)):
 if set(data)!={'shipment_id','distance_km','traffic_index','vehicle_type','load_fraction'} or type(data['shipment_id']) is not int:raise HTTPException(422,'Supply shipment and explicit model inputs')
 with db() as c:
  s=c.execute('SELECT id,status FROM shipments WHERE id=?',(data['shipment_id'],)).fetchone()
 if not s or s['status']!='Registered':raise HTTPException(409,'Select a registered shipment')
 inputs={k:v for k,v in data.items() if k!='shipment_id'}
 try:
  a=models.defaults(1);a.update(inputs);b=models.defaults(4);b.update(inputs)
  return {'shipment_id':data['shipment_id'],'ML01':models.run(1,a),'ML04':models.run(4,b),'inputs':{'ML01':a,'ML04':b},'note':'Advisory only; remaining model inputs use demonstration defaults. Not a dispatch action.'}
 except ValueError as e:raise HTTPException(422,str(e)) from e
@router.get('/api/centres/engineering')
def engineering():
 packages={}
 for name in ('fastapi','numpy','pandas','scipy','scikit-learn','uvicorn','joblib'):
  try:packages[name]=version(name)
  except PackageNotFoundError:packages[name]='Not installed'
 inventory=[]
 for n in range(1,23):
  try:models.verify_artifact(n);status='Checksum verified'
  except Exception:status='Missing or checksum mismatch'
  inventory.append({'id':models.mid(n),'title':models.TITLES[n-1][0],'status':status})
 with db() as c:db_ok=c.execute('SELECT 1').fetchone()[0]==1
 return {'release':'V49','python':platform.python_version(),'database':'SQLite reachable' if db_ok else 'Unavailable','packages':packages,'models':inventory,'ai_workbenches':sum((models.ROOT/'AI_MODELS'/f'AI_{i}'/'engine.py').is_file() for i in range(1,13)),'optimisation_workbenches':sum((models.ROOT/'OPT_MODELS'/f'OPT_{i:02}'/'engine.py').is_file() for i in range(1,11)),'note':'Artifact integrity only; not proof of model accuracy or full regression.'}
