"""Regenerate the scenarios, measured evidence, plots and executed notebook."""
import json,time
from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from AI_MODELS.AI_8 import engine as e
P=Path(__file__).parent

def dump(name,data): (P/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def main():
 rows=[];scenarios=[];lines=['FLEET INTELLIGENCE — AI_8 | INTELLIGENT MULTI-STOP DELIVERY OPTIMISATION','Select Artificial Intelligence > Multi-Stop Delivery Optimisation; choose case, Reload Demo Data, Execute Hybrid AI.','Generated planar stops and frozen leg predictions, not real roads or vehicle outcomes. Directed closures use origin>destination; comma-separated.','']
 for case,title,desc in e.CASES:
  d=e.config(case);expected='REJECTED' if case=='09' else 'INFEASIBLE_PROVEN' if case in ('06','07','08','13','15') else 'FEASIBLE_REVIEW';scenarios.append(dict(case=case,title=title,description=desc,inputs=d,expected=expected));t=time.perf_counter()
  try:r=e.execute(case,d)
  except ValueError as ex:
   if case!='09':raise
   r=dict(case=case,status='REJECTED',error=str(ex))
  r.update(expected=expected,acceptance_pass=r['status']==expected,elapsed_ms=(time.perf_counter()-t)*1000);assert r['acceptance_pass'];rows.append(r)
  lines.extend([f'{case} — {title}',desc,f'Expected: {expected}',f'Observed: {r["status"]}; objective={r.get("objective")}; fuel L={r.get("fuel_litres")}; total min={r.get("total_minutes")}; gap %={r.get("optimality_gap_pct")}',f'Tour: {" -> ".join(r.get("route",[]))}', 'Inputs: '+json.dumps(d),''])
 dump('Demo_Results.json',rows);dump('Operational_Scenarios.json',scenarios);(P/'AI_8_Demo_Cases.txt').write_text('\n'.join(lines),encoding='utf-8')
 fig,axes=plt.subplots(1,2,figsize=(10,4.2))
 for ax,idx,color in zip(axes,[0,3],['#2563eb','#dc2626']):
  r=rows[idx];d=scenarios[idx]['inputs'];points={'Depot':(0,0),**{s['id']:(s['x_km'],s['y_km']) for s in d['stops']}};route=r['route'];coords=[points[x] for x in route];ax.plot(*zip(*coords),color=color,linewidth=1.6,alpha=.6)
  for a,b in zip(coords,coords[1:]):ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color=color,lw=1.8,shrinkA=7,shrinkB=7))
  for k,(x,y) in points.items():ax.scatter(x,y,c='#15803d' if k=='Depot' else '#9333ea',s=45);ax.annotate(k,(x,y),xytext=(5,5),textcoords='offset points',fontsize=9)
  ax.set(title=f'Case {r["case"]} · {r["total_minutes"]:.2f} min',xlabel='Local x (km)',ylabel='Local y (km)');ax.set_aspect('equal');ax.grid(alpha=.2);ax.margins(.14)
 fig.suptitle('Directed tour response to closure S1 → S2');fig.tight_layout();fig.savefig(P/'Route_Comparison.png',dpi=170);plt.close(fig)
 r=rows[10];h=r['history'];fig,ax=plt.subplots(figsize=(8,3.6));ax.plot([x['iteration'] for x in h],[x['objective'] for x in h],label='ACO incumbent',color='#2563eb',lw=2);ax.axhline(r['greedy']['objective'],color='#d97706',ls='--',label='Greedy baseline');ax.set(title='Nine stops: convergence and greedy baseline',xlabel='Iteration',ylabel='Weighted objective');ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(P/'ACO_Convergence.png',dpi=170);plt.close(fig)
 large=[]
 for seed in [7,19,32,43,97]:
  d=e.config('11');d['seed']=seed;r=e.execute('11',d);large.append(dict(seed=seed,status=r['status'],objective=r['objective'],greedy=r['greedy']['objective'] if r['greedy'] else None,route=r['route']))
 dump('Seed_Investigation.json',large)
 cells=[nb.v4.new_markdown_cell('# AI_8 — Intelligent Multi-Stop Delivery Optimisation\n**By CHAITANYA KUMAR BATTULA**\n\nAnt Colony Optimisation, Random Forest and Gradient Boosting. One depot-based vehicle, fixed predicted leg costs and generated coordinates. Advisory only.\n\n## 1. Business objective\nChoose an ordered tour visiting every required stop exactly once and returning to the depot, balancing fuel and time subject to starting payload, blocked directed links and available shift.'),nb.v4.new_code_cell("from pathlib import Path\nimport sys,json,pandas as pd\nfrom IPython.display import display,Image\nroot=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'WEB_APP').is_dir())\nif str(root) not in sys.path:sys.path.insert(0,str(root))\np=root/'AI_MODELS'/'AI_8'\nfrom AI_MODELS.AI_8 import engine as e\nrows=json.loads((p/'Demo_Results.json').read_text(encoding='utf-8'))\nseeds=json.loads((p/'Seed_Investigation.json').read_text(encoding='utf-8'))"),nb.v4.new_markdown_cell('## 2. Operational data and ML predictions\nDirected leg distance = 1.2 × Euclidean separation; traffic is destination-specific. Both models use the same initial load fraction and frozen departure observations throughout. Random Forest predicts travel minutes, Gradient Boosting predicts fuel. These costs feed the ACO objective, not merely the display.'),nb.v4.new_code_cell("d=e.config('01');display(pd.DataFrame(d['stops']));r=e.execute('01',d);display(pd.DataFrame(r['legs'])[['origin','destination','distance_km','travel_minutes','fuel_litres']]);print('Tour:',r['route']);print('Exact reference:',r['reference'])"),nb.v4.new_markdown_cell('## 3. ACO mathematics\nArc weight = fuel weight × predicted litres + time weight × predicted minutes. Transition weights τ / arc_cost²; 32 ants × 60 iterations, 20% evaporation with floor 0.001, reinforcement of 10/objective for four best feasible tours and incumbent. Total service time is added to duration. Independent complete permutation enumeration through seven stops; nearest-neighbour baseline.'),nb.v4.new_code_cell("display(pd.DataFrame([{k:r.get(k) for k in ['case','status','fuel_litres','total_minutes','objective','optimality_gap_pct','acceptance_pass']} for r in rows]));display(Image(filename=str(p/'Route_Comparison.png')))"),nb.v4.new_markdown_cell('## 4. Controlled comparisons\nClosure changes the selected sequence, and traffic changes predicted travel time. Age-only variation changes fuel predictions while time is unchanged. Fuel and time objective changes do not change the route in the supplied normal fixture; do not claim a demonstrated trade-off.'),nb.v4.new_code_cell("for case in ['01','02','03','04','05','14']:\n    r=e.execute(case,e.config(case));print(case,r['route'],r['total_minutes'],r['fuel_litres'],r['optimality_gap_pct']);assert abs(r['optimality_gap_pct'])<1e-8\na=e.execute('01',e.config('01'));b=e.execute('14',e.config('14'));assert a['predictions'][0][1]['travel_minutes']==b['predictions'][0][1]['travel_minutes'];assert a['fuel_litres']!=b['fuel_litres']"),nb.v4.new_markdown_cell('## 5. Nine-stop heuristic and repeatability\nNo exact reference for nine stops; compare multiple fixed random seeds with greedy and plot convergence.'),nb.v4.new_code_cell("display(pd.DataFrame(seeds));display(Image(filename=str(p/'ACO_Convergence.png')))"),nb.v4.new_markdown_cell('## 6. Limitations\nGenerated coordinates and road estimates; no evolving cargo load or departure time, actual road geometry, time windows, fleet allocation, actual dispatch or field validation. ACO is not a proof of global optimum or infeasibility for larger cases.')]
 book=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}});NotebookClient(book,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(P)}}).execute();nb.write(book,P/'AI_8_Engineering.ipynb')
 print([(r['case'],r['status'],r.get('objective'),r.get('fuel_litres'),r.get('total_minutes'),r.get('optimality_gap_pct')) for r in rows]);print(large)
if __name__=='__main__':main()
