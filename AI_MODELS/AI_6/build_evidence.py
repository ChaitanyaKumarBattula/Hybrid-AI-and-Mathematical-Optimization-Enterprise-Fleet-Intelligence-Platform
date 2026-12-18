"""Reproduce the scenario evidence, retrieval benchmark, chart and notebook.
Execute from the project root: python -m AI_MODELS.AI_6.build_evidence
Uses existing case history and supplied trained models; no training.
"""
import json, time, random, statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat as nb
from nbclient import NotebookClient
from . import engine as e
P=Path(__file__).parent
EXPECTED={'01':'NOTIFY_AND_MONITOR','02':'REQUEST_ALTERNATE_ROUTE','03':'ESCALATE','04':'REQUEST_ALTERNATE_ROUTE','05':'ARRANGE_INSPECTION','06':'REQUEST_SPARE_TRANSFER','07':'ESCALATE','08':'RESCHEDULE_LOADING','09':'REQUEST_EXTRA_STAFF','10':'ESCALATE','11':'ESCALATE','12':'REJECTED','13':'SAFETY_HOLD','14':'ESCALATE','15':'ESCALATE','16':'NOTIFY_AND_MONITOR','17':'REQUEST_ALTERNATE_ROUTE','18':'ARRANGE_INSPECTION','19':'REQUEST_SPARE_TRANSFER'}

def dump(name,obj):
 (P/name).write_text(json.dumps(obj,indent=2),encoding='utf-8')

def main():
 rows=[];scenarios=[];lines=['FLEET INTELLIGENCE — AI_6 CASE-BASED DISRUPTION MANAGEMENT','Use Artificial Intelligence > Logistics Disruption Management. Select scenario, Reload Demo Data, Execute Hybrid AI.','Generated histories and configured similarity policy; recommendations require human review.','Reference values below are actual development executions, not field outcomes.','']
 for c,title,desc in e.CASES:
  d=e.config(c);scenarios.append(dict(case=c,title=title,description=desc,inputs=d,expected=EXPECTED[c]))
  try:
   t=time.perf_counter();r=e.execute(c,d);r['end_to_end_ms']=(time.perf_counter()-t)*1000
   decision=r['recommendation'];score=r['best_compatible']['similarity'] if r['best_compatible'] else None
   assert r['reference_match'];assert decision==EXPECTED[c]
  except ValueError as ex:
   assert c=='12';decision='REJECTED';score=None;r=dict(case=c,status='REJECTED',recommendation='REJECTED',error=str(ex))
  r.update(expected=EXPECTED[c],acceptance_pass=decision==EXPECTED[c]);rows.append(r)
  lines.extend([f'{c} — {title}',desc,'Inputs: '+json.dumps(d),f'Expected: {EXPECTED[c]}',f'Observed: {decision}; best compatible similarity: {score if score is None else round(score,6)}; PASS',''])
 dump('Demo_Results.json',rows);dump('Operational_Scenarios.json',scenarios)
 (P/'AI_6_Demo_Cases.txt').write_text('\n'.join(lines),encoding='utf-8')
 # Controlled holdout variations, not field validation. Each label comes from its authored source profile.
 rng=random.Random(602);hold=[];history=e.history()
 for i,(kind,expected,_) in enumerate(e.PROFILES):
  for j in range(10):
   d=e.profile(i);d['severity']=max(0,min(100,d['severity']+rng.randint(-12,12)));d['elapsed_delay_minutes']=max(0,d['elapsed_delay_minutes']+rng.randint(-9,9));d['remaining_deadline_minutes']+=rng.randint(-12,12);d['distance_km']+=rng.randint(-7,7);d['traffic_index']=max(0,min(1,d['traffic_index']+rng.uniform(-.06,.06)))
   e.validate(d);q=e.vector(d,e.infer(d));rank=e.rank(q,kind,d,history);eligible=[r for r in rank if r['compatible']];best=eligible[0];prediction=best['resolution'] if best['similarity']>=e.THRESHOLD else 'ESCALATE'
   baseline=sorted((r for r in history if r['incident_type']==kind and e.feasible(r['resolution'],d)),key=lambda r:r['id'])[0]['resolution']
   # Feature ablation: direct severity and observed delay only; renormalise their weights.
   w=e.WEIGHTS[kind];direct_best=min((r for r in history if r['incident_type']==kind and e.feasible(r['resolution'],d)),key=lambda r:(sum(w[k]*abs(q[k]-r['vector'][k])/(w[0]+w[1]) for k in (0,1)),r['id']))
   direct_score=1-sum(w[k]*abs(q[k]-direct_best['vector'][k])/(w[0]+w[1]) for k in (0,1));direct=direct_best['resolution'] if direct_score>=e.THRESHOLD else 'ESCALATE'
   hold.append(dict(id=f'Q{i+1:02}-{j+1:02}',expected=expected,predicted=prediction,category_only=baseline,direct_only=direct,similarity=best['similarity'],inputs=d))
 bench=[];d=e.config('02');q=e.vector(d,e.infer(d));kind=d['incident_type']
 for n in (72,720,7200):
  # Replicated history for timing only; no claim of independent records or accuracy.
  library=[{**history[i%len(history)],'id':f'B{i:05}'} for i in range(n)]
  times=[]
  for _ in range(15):
   t=time.perf_counter();e.rank(q,kind,d,library);times.append((time.perf_counter()-t)*1000)
  bench.append(dict(records=n,median_ms=statistics.median(times),repetitions=15))
 summary=dict(holdout_size=len(hold),full_matches=sum(r['predicted']==r['expected'] for r in hold),category_matches=sum(r['category_only']==r['expected'] for r in hold),direct_matches=sum(r['direct_only']==r['expected'] for r in hold),benchmark=bench,provenance='Held-out variations of the same six authored profiles, seed 602. Agreement with authored labels only; not business effectiveness or real-world accuracy. Timing replicates the 72 histories, excludes ML inference and JSON rendering.')
 dump('Retrieval_Investigation.json',dict(summary=summary,holdout=hold))
 fig,ax=plt.subplots(figsize=(10,4.6));ids=[r['case'] for r in rows];scores=[(r.get('best_compatible') or {}).get('similarity',0) for r in rows];colors=['#16a34a' if r['status']=='RECOMMEND_REVIEW' else '#d97706' if r['status']=='ESCALATED' else '#dc2626' for r in rows];ax.bar(ids,scores,color=colors);ax.axhline(e.THRESHOLD,color='#334155',linestyle='--',label='Review threshold 0.78');ax.set(ylim=(0,1.08),xlabel='Demonstration case',ylabel='Best compatible similarity',title='AI_6 | Retrieval scores and abstention');ax.legend(loc='lower left');ax.text(.99,.02,'Zero bars: no compatible precedent or rejected input',transform=ax.transAxes,ha='right',fontsize=8);fig.tight_layout();fig.savefig(P/'Scenario_Similarity.png',dpi=160);plt.close(fig)
 print(json.dumps(summary,indent=2));print([(r['case'],r['recommendation'],(r.get('best_compatible') or {}).get('similarity')) for r in rows])
 # Notebook executes analysis of recorded scenarios, plus live representative inference and reference.
 cells=[nb.v4.new_markdown_cell('''# Enterprise Logistics Intelligence & Fleet Optimisation Platform\n## AI_6 — Intelligent Logistics Disruption Management\n**By CHAITANYA KUMAR BATTULA**\n\nCase-Based Reasoning + Random Forest + Logistic Regression. Generated resolved-case narratives, not field observations. No training, no real dispatch.\n\n### Contents\n1. [Problem and architecture](#Problem-and-architecture)\n2. [Operational case history](#Operational-case-history)\n3. [Retrieval mathematics](#Retrieval-mathematics)\n4. [Actual demo results](#Actual-demo-results)\n5. [Independent live verification](#Independent-live-verification)\n6. [Baseline and scalability](#Baseline-and-scalability)\n7. [Limitations](#Limitations)'''),nb.v4.new_markdown_cell('''## Problem and architecture\nOperational incident → ML01 remaining travel minutes and ML05 breakdown probability → normalised query → same-category retrieval → compatibility and threshold checks → human-reviewed recommendation. Explicit safety stop overrides retrieval. Retrieve, reuse and revise are implemented; retain is deferred pending validated outcomes.'''),nb.v4.new_code_cell("from pathlib import Path\nimport sys,json,pandas as pd\nfrom IPython.display import display,Image\nroot=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'WEB_APP').is_dir())\nif str(root) not in sys.path: sys.path.insert(0,str(root))\np=root/'AI_MODELS'/'AI_6'\nfrom AI_MODELS.AI_6 import engine as e\nh=json.loads((p/'Historical_Cases.json').read_text(encoding='utf-8'))\nresults=json.loads((p/'Demo_Results.json').read_text(encoding='utf-8'))\ninv=json.loads((p/'Retrieval_Investigation.json').read_text(encoding='utf-8'))"),nb.v4.new_markdown_cell('## Operational case history\n72 independently varied generated case records from six authored resolution profiles. History vectors were computed using the exact supplied model hashes. Labels represent illustrative resolutions, not proven recovery actions.'),nb.v4.new_code_cell("display(pd.DataFrame(h['records']).groupby(['incident_type','resolution']).size().rename('records').reset_index())\nprint(h['provenance'])\nprint(h['artifacts'])"),nb.v4.new_markdown_cell(r'''## Retrieval mathematics\n$S(q,c)=1-\sum_i w_i|q_i-c_i|$. The four values are severity/100, elapsed delay/180, clipped predicted travel/remaining deadline ratio divided by 2, and ML05 breakdown probability. Each weight vector sums to one. Feasibility rules and a 0.78 threshold prevent unsupported recommendations. Directly reported stop overrides the result.'''),nb.v4.new_code_cell("display(pd.DataFrame(e.WEIGHTS,index=e.FEATURES).T)\nprint('Threshold:',e.THRESHOLD)"),nb.v4.new_markdown_cell('## Actual demo results'),nb.v4.new_code_cell("display(pd.DataFrame([{'case':r['case'],'decision':r['recommendation'],'best_similarity':(r.get('best_compatible') or {}).get('similarity'),'pass':r['acceptance_pass']} for r in results]))\ndisplay(Image(filename=str(p/'Scenario_Similarity.png')))"),nb.v4.new_markdown_cell('## Independent live verification\nExecute the supplied models and CBR again for peak traffic and the unavailable alternative. Compare against a separately computed NumPy retrieval score.'),nb.v4.new_code_cell("for case in ['02','03','16','17','18','19']:\n    r=e.execute(case,e.config(case)); print(case,r['recommendation'],r['reference_match'],r['query_vector'])\n    assert r['reference_match']\n    display(pd.DataFrame(r['top_cases'])[['id','resolution','similarity','compatible']])"),nb.v4.new_markdown_cell('## Baseline and scalability\nThe label agreement benchmark uses 60 held-out variations of the same six authored profiles. The direct-only ablation removes both ML features. Timing replicates the case library for retrieval-only measurements; it does not establish independent-record scalability or field accuracy.'),nb.v4.new_code_cell("s=inv['summary'];display(pd.DataFrame([{'method':k,'matches':s[k],'total':s['holdout_size']} for k in ['full_matches','category_matches','direct_matches']]))\ndisplay(pd.DataFrame(s['benchmark']))\nprint(s['provenance'])"),nb.v4.new_markdown_cell('## Limitations\nGenerated cases, subjective severity, manually configured weights and similarity threshold, no validated causal intervention effects. Model predictions are advisory. Same-profile holdout is not a field test. No automatic retention, no real dispatch, no automatic action approval. Windows and visual browser testing are separate local checks.')]
 # Convert literal newline tokens in markdown strings written with raw math.
 cells[5].source=cells[5].source.replace('\\n','\n')
 book=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
 NotebookClient(book,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(P)}}).execute();nb.write(book,P/'AI_6_Engineering.ipynb')
if __name__=='__main__':main()
