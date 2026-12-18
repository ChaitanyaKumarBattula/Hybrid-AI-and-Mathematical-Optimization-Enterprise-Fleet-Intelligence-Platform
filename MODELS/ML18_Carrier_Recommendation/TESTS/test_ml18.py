import importlib.util
from pathlib import Path
import numpy as np
import pytest
p=Path(__file__).resolve().parents[1]; spec=importlib.util.spec_from_file_location('ml18_engine',p/'engine.py'); e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
def test_counts():assert e.load().split.value_counts().to_dict()=={'train':9600,'validation':2400,'test':2400}
def test_pairs():assert not e.load().duplicated(['customer_id','carrier_id']).any()
def test_order():assert e.load().groupby('split').interaction_order.agg(['min','max']).loc['test','min']==16
def test_verify():e.verify('supplied')
def test_scores():
 s=e.scores(dict(np.load(e.ROOT/'SAVED_MODELS/ML18/supplied/model.npz')));assert s.shape==(800,30) and s.min()>=1 and s.max()<=5
def test_recommend():
 d=e.load();u=d.customer_id.iloc[0]; seen=set(d[(d.customer_id==u)&(d.split=='train')].carrier_id); r=e.recommend(u);assert len(r)==5 and not seen.intersection(x[0] for x in r)
def test_invalid():
 with pytest.raises(ValueError):e.recommend('unknown')
def test_reproduction():
 import json
 a=json.loads((e.RESULTS/'supplied_metrics.json').read_text());b=json.loads((e.RESULTS/'local_metrics.json').read_text());assert a['test']==b['test']
