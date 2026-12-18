import sys,json,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import importlib.util
spec=importlib.util.spec_from_file_location("ml17_engine",Path(__file__).resolve().parents[1]/"engine.py");e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)

def test_known_counts():
 b=[{'a','b'},{'a','b'},{'a','c'},{'b'}];assert e.fp_growth(b,.5)=={('a',):3,('b',):3,('a','b'):2}
def test_equivalence():
 for s in [.02,.04,.06]:assert e.fp_growth(e.load()['train'],s)==e.apriori(e.load()['train'],s)
def test_data():
 d=e.load();assert [len(d[k]) for k in ['train','validation','test']]==[8400,1800,1800];assert all(b and b<=set(e.ITEMS) for v in d.values() for b in v)
def test_measure():
 m=e.measure([{'a','b'},{'a'},{'c'},{'c'}],['a'],['b']);assert m['confidence']==.5 and m['lift']==2

def test_verify():e.verify('supplied')
def test_recommend():assert all('Electronics' not in r['b'] for r in e.recommend(['Electronics']))
def test_invalid():
 import pytest
 with pytest.raises(ValueError):e.recommend(['unknown'])
def test_hash():
 m=json.loads((e.DATA/'manifest.json').read_text());assert e.sha(e.DATA/'shipments.csv')==m['files']['shipments.csv']
