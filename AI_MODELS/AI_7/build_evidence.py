"""Reproduce all generated demo observations, results and notebook."""
import json,time
from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from AI_MODELS.AI_7 import engine as e
P=Path(__file__).parent

def dump(name,value): (P/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def main():
 rows=[];scenarios=[];lines=['FLEET INTELLIGENCE — AI_7 | INTELLIGENT FLEET RESOURCE ALLOCATION','Select Artificial Intelligence > Fleet Resource Allocation; choose case, Reload Demo Data, Execute Hybrid AI.','Generated operational observations; predicted fuel and trip minutes, not real fuel or journey outcomes. Weighted objective is scenario-specific.','']
 for case,title,desc in e.CASES:
  d=e.config(case);expected='REJECTED' if case=='11' else 'INFEASIBLE_PROVEN' if case in ('08','09','10') else 'FEASIBLE_REVIEW';scenarios.append(dict(case=case,title=title,description=desc,inputs=d,expected=expected));t=time.perf_counter()
  try:r=e.execute(case,d)
  except ValueError as ex:
   if case!='11':raise
   r=dict(case=case,status='REJECTED',error=str(ex))
  r.update(expected=expected,acceptance_pass=r['status']==expected,elapsed_ms=(time.perf_counter()-t)*1000);assert r['acceptance_pass'];rows.append(r)
  lines.extend([f'{case} — {title}',desc,f'Expected: {expected}',f'Observed: {r["status"]}; objective={r.get("objective")}; fuel L={r.get("fuel_litres")}; completion min={r.get("makespan_minutes")}; gap %={r.get("optimality_gap_pct")}',f'Assignments: {[(a["job"],a["vehicle"]) for a in r.get("assignment",[])]}', 'Inputs: '+json.dumps(d),''])
 dump('Demo_Results.json',rows);dump('Operational_Scenarios.json',scenarios);(P/'AI_7_Demo_Cases.txt').write_text('\n'.join(lines),encoding='utf-8')
 fig,axes=plt.subplots(1,2,figsize=(10.5,4.2))
 labels=['Normal','Time-sensitive'];selected=[rows[0],rows[2]];axes[0].bar(labels,[r['makespan_minutes'] for r in selected],color=['#2563eb','#16a34a']);axes[0].set(title='Completion time trade-off',ylabel='Predicted minutes');ax=axes[0].twinx();ax.plot(labels,[r['fuel_litres'] for r in selected],color='#d97706',marker='o',linewidth=2);ax.set_ylabel('Predicted fuel (L)',color='#d97706');ax.set_ylim(0,75)
 for idx,color in [(2,'#2563eb'),(12,'#16a34a')]:
  r=rows[idx];h=[x for x in r['history'] if x['objective'] is not None];axes[1].plot([x['generation'] for x in h],[x['objective'] for x in h],label=f'Case {r["case"]}',color=color)
 axes[1].set(title='GA best feasible objective',xlabel='Generation',ylabel='Weighted objective (scenario-specific)');axes[1].legend();fig.tight_layout();fig.savefig(P/'Allocation_Investigation.png',dpi=170);plt.close(fig)
 # Deliberately compare multiple independent seeds on larger scenario; no global optimum asserted.
 large=[]
 for seed in [7,19,31,43,97]:
  d=e.config('13');d['seed']=seed;r=e.execute('13',d);large.append(dict(seed=seed,status=r['status'],objective=r['objective'],greedy=r['greedy']['objective'] if r['greedy'] else None))
 dump('Seed_Investigation.json',large)
 cells=[nb.v4.new_markdown_cell('# AI_7 — Intelligent Fleet Resource Allocation\n**By CHAITANYA KUMAR BATTULA**\n\nGenetic Algorithm, Random Forest and Gradient Boosting. Generated operational trips; advisory only. No training or dispatch.\n\n## 1. Business problem\nUnlike AI_4, multiple dedicated trips may be assigned to a single vehicle. Minimise weighted fuel and maximum cumulative workload while respecting payload, availability and shift duration.'),nb.v4.new_code_cell("from pathlib import Path\nimport sys,json,pandas as pd\nfrom IPython.display import display,Image\nroot=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'WEB_APP').is_dir())\nif str(root) not in sys.path:sys.path.insert(0,str(root))\np=root/'AI_MODELS'/'AI_7'\nfrom AI_MODELS.AI_7 import engine as e\nrows=json.loads((p/'Demo_Results.json').read_text(encoding='utf-8'))\nseeds=json.loads((p/'Seed_Investigation.json').read_text(encoding='utf-8'))"),nb.v4.new_markdown_cell('## 2. Operational data and ML inputs\nEach eligible vehicle-trip pair receives predicted travel duration (ML01) and fuel (ML04). Service minutes are added to the travel prediction. Load fraction = payload / capacity. Frozen journey observations are not propagated to later trips.'),nb.v4.new_code_cell("d=e.config('01');display(pd.DataFrame(d['vehicles']));display(pd.DataFrame(d['jobs']));display(pd.DataFrame([{'trip':d['jobs'][i]['id'],'vehicle':d['vehicles'][k]['id'],'minutes':v['minutes'],'fuel':v['fuel']} for i,row in enumerate(e.matrix(d)) for k,v in enumerate(row) if v is not None]))"),nb.v4.new_markdown_cell('## 3. GA mathematics\nFitness orders invalid pairs, cumulative shift excess, and weighted objective. The objective is fuel weight × total predicted fuel plus time weight × maximum vehicle workload. Tournament selection, uniform crossover, 15% per-gene mutation, four elites, population 64 and 70 generations; seed controls reproducibility. Independent exact enumeration is restricted to seven trips.'),nb.v4.new_code_cell("display(pd.DataFrame([{k:r.get(k) for k in ['case','status','fuel_litres','makespan_minutes','objective','optimality_gap_pct','acceptance_pass']} for r in rows]))\ndisplay(Image(filename=str(p/'Allocation_Investigation.png')))"),nb.v4.new_markdown_cell('## 4. Live verification and controlled ML inputs\nCompare normal and time-weighted objectives. Age-only variation changes ML04 fuel but not ML01 travel; it need not change allocation. Verify reference and compare greedy.'),nb.v4.new_code_cell("for case in ['01','03','06','15']:\n    r=e.execute(case,e.config(case));print(case,r['status'],r['objective'],r['reference'],r['greedy']['objective'] if r['greedy'] else None);assert abs(r['optimality_gap_pct'])<1e-8\n    display(pd.DataFrame(r['assignment'])[['job','vehicle','minutes','fuel']])\na=e.execute('01',e.config('01'));b=e.execute('15',e.config('15'));print('Age-only comparison:',a['fuel_litres'],b['fuel_litres']);assert a['predictions'][0][0]['travel_minutes']==b['predictions'][0][0]['travel_minutes']"),nb.v4.new_markdown_cell('## 5. Larger-case seed sensitivity\nTen trips; no exhaustive optimum. Report seed variability and compare greedy only.'),nb.v4.new_code_cell('display(pd.DataFrame(seeds))'),nb.v4.new_markdown_cell('## 6. Limitations\nGenerated observations, bounded shifts and frozen journey predictions; dedicated trips only. No field validation, time windows, vehicle repositioning, driver schedules, loading concurrency or actual dispatch. GA cannot prove infeasibility or global optimality for larger scenarios.')]
 book=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}});NotebookClient(book,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(P)}}).execute();nb.write(book,P/'AI_7_Engineering.ipynb')
 print([(r['case'],r['status'],r.get('objective'),r.get('fuel_litres'),r.get('makespan_minutes'),r.get('optimality_gap_pct')) for r in rows]);print(large)
if __name__=='__main__':main()
