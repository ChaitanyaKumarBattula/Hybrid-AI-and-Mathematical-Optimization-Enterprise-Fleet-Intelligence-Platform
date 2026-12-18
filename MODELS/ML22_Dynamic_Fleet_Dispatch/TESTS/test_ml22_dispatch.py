import importlib.util, numpy as np, json
from pathlib import Path
p=Path(__file__).resolve().parents[1]; spec=importlib.util.spec_from_file_location('ml22_engine',p/'engine.py'); e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
def test_step(): assert e.step(6,2,0,3,0)==(3,6,0,13.)
def test_overflow(): assert e.step(12,0,1,3,0)[:3]==(12,0,3)
def test_seed(): assert all(np.array_equal(a,b) for a,b in zip(e.scenarios(2,4),e.scenarios(2,4)))
def test_manifest(): assert all(e.digest(e.D/k)==v for k,v in json.loads((e.D/'manifest.json').read_text())['files'].items())
def test_model(): e.verify('supplied')
def test_conservation():
 d=e.load('test'); x=e.evaluate('greedy',d); assert np.allclose(x.served+x.lost+x.terminal_backlog,d[2].sum(axis=1)+d[-1])
def test_stress(): assert (e.load('stress')[1]==1).all()
def test_bounds():
 x=e.evaluate('fixed3',e.load('test')); assert (x.fleet_shifts==72).all() and x.terminal_backlog.between(0,12).all()
