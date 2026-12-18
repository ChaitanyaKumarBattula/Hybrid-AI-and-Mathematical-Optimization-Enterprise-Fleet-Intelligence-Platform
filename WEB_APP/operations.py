"""Local single-operator operational workbench. SQLite persists between launches."""
import os, sqlite3
from pathlib import Path
from contextlib import contextmanager
from fastapi import APIRouter, HTTPException, Request, Body
from fastapi.templating import Jinja2Templates
router=APIRouter()
templates=Jinja2Templates(directory=Path(__file__).parent/'templates')
FIELDS={'customers':['name','location'],'drivers':['name','license'],'warehouses':['name','location'],'vehicles':['registration','capacity','driver_id','status'],'shipments':['customer_id','warehouse_id','weight','destination','vehicle_id','status']}
DDL='''CREATE TABLE IF NOT EXISTS customers(id INTEGER PRIMARY KEY AUTOINCREMENT,name TEXT NOT NULL,location TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS drivers(id INTEGER PRIMARY KEY AUTOINCREMENT,name TEXT NOT NULL,license TEXT NOT NULL UNIQUE);
CREATE TABLE IF NOT EXISTS warehouses(id INTEGER PRIMARY KEY AUTOINCREMENT,name TEXT NOT NULL,location TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS vehicles(id INTEGER PRIMARY KEY AUTOINCREMENT,registration TEXT NOT NULL UNIQUE,capacity REAL NOT NULL CHECK(capacity>0),driver_id INTEGER UNIQUE REFERENCES drivers(id),status TEXT NOT NULL CHECK(status IN ('Available','Maintenance')));
CREATE TABLE IF NOT EXISTS shipments(id INTEGER PRIMARY KEY AUTOINCREMENT,customer_id INTEGER NOT NULL REFERENCES customers(id),warehouse_id INTEGER NOT NULL REFERENCES warehouses(id),weight REAL NOT NULL CHECK(weight>0),destination TEXT NOT NULL,vehicle_id INTEGER REFERENCES vehicles(id),status TEXT NOT NULL CHECK(status IN ('Registered','Assigned','In transit','Delivered','Cancelled')));'''
@contextmanager
def db():
 p=Path(os.environ.get('FLEET_OPERATIONS_DB',str(Path(__file__).resolve().parents[1]/'DATA'/'operations.sqlite3')));p.parent.mkdir(parents=True,exist_ok=True)
 c=sqlite3.connect(p,timeout=10);c.row_factory=sqlite3.Row;c.execute('PRAGMA foreign_keys=ON');c.executescript(DDL)
 try:
  with c: yield c
 finally:c.close()
def fields(table):
 if table not in FIELDS:raise HTTPException(404,'Unknown resource')
 return FIELDS[table]
def clean(table,data):
 fs=fields(table)
 if set(data)!=set(fs):raise HTTPException(422,'Supply exactly: '+', '.join(fs))
 out={}
 for k,v in data.items():
  if k.endswith('_id'):
   if v is None and k in ('driver_id','vehicle_id'):out[k]=None;continue
   if type(v)!=int or v<1:raise HTTPException(422,k+' must be a positive integer')
  elif k in ('capacity','weight'):
   import math
   if type(v) not in (int,float) or not math.isfinite(v) or v<=0 or v>1000000:raise HTTPException(422,k+' must be positive and finite')
  elif not isinstance(v,str) or not v.strip() or len(v)>200:raise HTTPException(422,k+' requires 1–200 characters')
  out[k]=v.strip() if isinstance(v,str) else v
 return out
def getrow(c,t,i):
 r=c.execute(f'SELECT * FROM {t} WHERE id=?',(i,)).fetchone()
 if r is None:raise HTTPException(404,'Record not found: '+t)
 return dict(r)
def active(c,vehicle,exclude=0):
 return c.execute("SELECT count(*) FROM shipments WHERE vehicle_id=? AND id<>? AND status IN ('Assigned','In transit')",(vehicle,exclude)).fetchone()[0]
def validate(c,t,d,old=None):
 if t=='vehicles':
  if d['status'] not in ('Available','Maintenance'):raise HTTPException(422,'Invalid vehicle status')
  if d['driver_id'] is not None:getrow(c,'drivers',d['driver_id'])
  if old and active(c,old['id']) and any(d[k]!=old[k] for k in ('status','driver_id','capacity')):raise HTTPException(409,'Vehicle has an active shipment')
 if t=='shipments':
  getrow(c,'customers',d['customer_id']);getrow(c,'warehouses',d['warehouse_id'])
  transitions={'Registered':{'Registered','Assigned','Cancelled'},'Assigned':{'Assigned','Registered','In transit','Cancelled'},'In transit':{'In transit','Delivered'},'Delivered':set(),'Cancelled':set()}
  if d['status'] not in transitions or (old and d['status'] not in transitions[old['status']]) or (not old and d['status']!='Registered'):raise HTTPException(409,'Invalid shipment lifecycle transition')
  if old and old['status']=='In transit' and any(d[k]!=old[k] for k in FIELDS[t] if k!='status'):raise HTTPException(409,'In-transit shipment details are locked')
  if d['status']=='Registered' and d['vehicle_id'] is not None:raise HTTPException(422,'Registered shipment must be unassigned')
  if d['status'] in ('Assigned','In transit','Delivered'):
   if d['vehicle_id'] is None:raise HTTPException(422,'Vehicle required')
   v=getrow(c,'vehicles',d['vehicle_id'])
   if v['status']!='Available' or v['driver_id'] is None or d['weight']>v['capacity'] or active(c,v['id'],old['id'] if old else 0):raise HTTPException(409,'Vehicle unavailable, overloaded, lacks driver, or already assigned')
  elif d['vehicle_id'] is not None:getrow(c,'vehicles',d['vehicle_id'])
@router.get('/master-data')
@router.get('/shipment-management')
@router.get('/fleet-management')
def page(request:Request):
 mode=request.url.path.strip('/');return templates.TemplateResponse(request=request,name='operations.html',context={'mode':mode,'title':{'master-data':'Master Data','shipment-management':'Shipment Management','fleet-management':'Fleet Management'}[mode]})
@router.get('/api/operations/{table}')
def listing(table:str):
 fields(table)
 with db() as c:return [dict(r) for r in c.execute(f'SELECT * FROM {table} ORDER BY id')]
@router.post('/api/operations/{table}',status_code=201)
def create(table:str,data:dict=Body(...)):
 d=clean(table,data);fs=fields(table)
 try:
  with db() as c:
   c.execute('BEGIN IMMEDIATE');validate(c,table,d);i=c.execute(f'INSERT INTO {table} ({",".join(fs)}) VALUES ({",".join("?" for _ in fs)})',tuple(d[k] for k in fs)).lastrowid;return getrow(c,table,i)
 except sqlite3.IntegrityError as e:raise HTTPException(409,'Duplicate or invalid linked record') from e
@router.put('/api/operations/{table}/{id}')
def update(table:str,id:int,data:dict=Body(...)):
 d=clean(table,data);fs=fields(table)
 try:
  with db() as c:
   c.execute('BEGIN IMMEDIATE');old=getrow(c,table,id);validate(c,table,d,old);c.execute(f'UPDATE {table} SET '+','.join(k+'=?' for k in fs)+' WHERE id=?',tuple(d[k] for k in fs)+(id,));return getrow(c,table,id)
 except sqlite3.IntegrityError as e:raise HTTPException(409,'Duplicate or invalid linked record') from e
@router.delete('/api/operations/{table}/{id}')
def delete(table:str,id:int):
 fields(table)
 try:
  with db() as c:
   c.execute('BEGIN IMMEDIATE');old=getrow(c,table,id)
   if table=='shipments' and old['status']!='Registered':raise HTTPException(409,'Only registered shipments may be deleted')
   c.execute(f'DELETE FROM {table} WHERE id=?',(id,));return {'deleted':id}
 except sqlite3.IntegrityError as e:raise HTTPException(409,'Record is referenced by another resource') from e
