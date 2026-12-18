from pathlib import Path
from fastapi import FastAPI, HTTPException, Request, Body
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from . import models as m
app=FastAPI(title='Fleet Intelligence',version='49.0')
P=Path(__file__).parent
app.mount('/static',StaticFiles(directory=P/'static'),name='static')
templates=Jinja2Templates(directory=P/'templates')
def number(model_id):
 if model_id not in [m.mid(n) for n in range(1,23)]:raise HTTPException(404,'Unknown model')
 return int(model_id[2:])
from AI_MODELS import engine as ai
MODULES=[('Master Data','Vehicles, drivers & customers','▤',213,'/master-data'),('Shipment Management','Orders, deliveries & depots','▣',270,'/shipment-management'),('Fleet Management','Availability & maintenance','▰',28,'/fleet-management'),('Machine Learning','22 trained ML models','◈',145,'/ml'),('Artificial Intelligence','12 hybrid workbenches','✦',326,'/ai'),('Mathematical Optimisation','Transportation cost & fleet capacity optimisation','↗',185,'/optimisation'),('Command Centre','Integrated business operations','▥',213,'/command-centre'),('Analytics Centre','KPIs, reports & insights','▥',48,'/analytics-centre'),('Engineering Centre','Models, APIs & documentation','⚙',270,'/engineering')]
@app.get('/')
def home(request:Request):return templates.TemplateResponse(request=request,name='index.html',context={'modules':MODULES})
@app.get('/ml')
def ml_home(request:Request):return templates.TemplateResponse(request=request,name='ml_models.html',context={'cards':[{ 'id':m.mid(i),'title':t,'algorithm':a,'icon':s} for i,(t,a,s) in enumerate(m.TITLES,1)]})
def ai_cards():return [{'id':f'AI{i:02}','title':t,'algorithm':a,'category':c,'icon':['↗','◷','⇄','⚙','◇','▤','▣','◎','✦','⌘','≋','♧'][i-1]} for i,(t,a,c) in enumerate(ai.CATALOG,1)]
@app.get('/ai')
def ai_home(request:Request):
 cards=ai_cards();cards[2].update(title='Intelligent Logistics Contingency Planning',algorithm='Minimax / Alpha-Beta Pruning',category='Adversarial search');cards[1].update(title='Intelligent Shipment Risk Assessment',algorithm='Bayesian Reasoning',category='Probabilistic AI');cards[10].update(title='Intelligent Dynamic Fleet Dispatch',algorithm='Monte Carlo Tree Search',category='Stochastic planning');return templates.TemplateResponse(request=request,name='ai_models.html',context={'cards':cards})
@app.get('/engineering')
def engineering(request:Request):return templates.TemplateResponse(request=request,name='engineering.html',context={})
@app.get('/api/ai')
def ai_catalog():return ai_cards()
def ai_number(id):
 if id not in [f'AI{i:02}' for i in range(1,13)]:raise HTTPException(404,'Unknown AI algorithm')
 return int(id[2:])
@app.get('/api/ai/{id}')
def ai_detail(id:str):
 n=ai_number(id);return {**ai_cards()[n-1],'fields':ai.schema(n),'status':'Bounded demonstration, not field validated'}
@app.post('/api/ai/{id}/execute')
def ai_execute(id:str,data:dict=Body(...)):
 n=ai_number(id)
 try:return {'algorithm':id,'result':ai.run(n,data)}
 except ValueError as e:raise HTTPException(422,str(e)) from e
@app.get('/health')
def health():return {'service':'fleet-intelligence-v24','status':'ready','models':22,'ai_algorithms':12,'release':'V49','optimisation_algorithms':10}
@app.get('/api/models')
def catalog():return [{'id':m.mid(i),'title':t,'algorithm':a,'status':m.STATUS.get(i,'Demonstration; not field validated')} for i,(t,a,s) in enumerate(m.TITLES,1)]
@app.get('/api/models/{model_id}')
def detail(model_id:str):
 n=number(model_id); p=m.folder(n);return {'id':model_id,'title':m.TITLES[n-1][0],'algorithm':m.TITLES[n-1][1],'fields':m.schema(n),'status':m.STATUS.get(n,'Demonstration; not field validated'),'metadata':m.meta(n),'charts':[x.name for x in sorted((p/'CHARTS').glob('*.png'))],'notebook':next(p.glob('*.ipynb')).name,'report':(P/'reports'/f'{model_id}_Engineering_Report.docx').is_file()}
@app.post('/api/models/{model_id}/predict')
def predict(model_id:str,data:dict=Body(...)):
 n=number(model_id)
 try:return {'model':model_id,'source':'supplied','result':m.run(n,data),'status':m.STATUS.get(n,'Demonstration; not field validated')}
 except ValueError as e:raise HTTPException(422,str(e)) from e
 except Exception as e:
  import logging;logging.exception('Inference failed for %s',model_id);raise HTTPException(500,'Inference failed; consult server log') from e
@app.get('/api/models/{model_id}/chart/{name}')
def chart(model_id:str,name:str):
 p=m.folder(number(model_id))/'CHARTS'/name
 if Path(name).name!=name or p.suffix!='.png' or not p.is_file():raise HTTPException(404)
 return FileResponse(p,media_type='image/png')
@app.get('/api/models/{model_id}/notebook')
def notebook(model_id:str):
 p=next(m.folder(number(model_id)).glob('*.ipynb'));return FileResponse(p,filename=p.name)
@app.get('/api/models/{model_id}/report')
def report(model_id:str):
 number(model_id);p=P/'reports'/f'{model_id}_Engineering_Report.docx'
 if not p.is_file():raise HTTPException(404)
 return FileResponse(p,filename=p.name)

from AI_MODELS.AI_1 import engine as hybrid
@app.get('/ai/1')
def hybrid_page(request:Request):return templates.TemplateResponse(request=request,name='ai_1.html',context={'cases':hybrid.CASES})
@app.get('/api/hybrid/1/{case}')
def hybrid_case(case:str):
 try:return {'inputs':hybrid.config(case),'description':next(x[2] for x in hybrid.CASES if x[0]==case),'road_constraints':hybrid.constraints(case)}
 except ValueError as e:raise HTTPException(404,str(e)) from e
@app.post('/api/hybrid/1/{case}')
def hybrid_execute(case:str,data:dict=Body(...)):
 try:return hybrid.execute(case,data)
 except ValueError as e:raise HTTPException(422,str(e)) from e
@app.get('/api/hybrid/1/catalogue/download')
def hybrid_catalogue_download():
 return FileResponse(m.ROOT/'AI_MODELS'/'AI_1'/'Demo_Cases.txt',filename='AI_1_Demo_Cases.txt')
@app.get('/api/hybrid/1/engineering/{kind}')
def hybrid_engineering(kind:str):
 names={'report':'Engineering_Report.txt','notebook':'AI_1_Engineering.ipynb'}
 if kind not in names:raise HTTPException(404)
 p=m.ROOT/'AI_MODELS'/'AI_1'/names[kind];return FileResponse(p,filename=p.name)

from AI_MODELS.AI_2 import engine as health_ai
@app.get('/ai/2')
def hybrid2_page(request:Request):return templates.TemplateResponse(request=request,name='ai_2.html',context={'cases':health_ai.CASES})
@app.get('/api/hybrid/2/{case}')
def hybrid2_case(case:str):
 try:return {'inputs':health_ai.config(case),'fields':health_ai.fields(),'policy':health_ai.POLICY,'description':next(x[2] for x in health_ai.CASES if x[0]==case)}
 except ValueError as e:raise HTTPException(404,str(e)) from e
@app.post('/api/hybrid/2/{case}')
def hybrid2_execute(case:str,data:dict=Body(...)):
 try:return health_ai.execute(case,data)
 except ValueError as e:raise HTTPException(422,str(e)) from e
@app.get('/api/hybrid/2/engineering/{kind}')
def hybrid2_engineering(kind:str):
 names={'report':'AI_2_Engineering_Report.docx','notebook':'AI_2_Engineering.ipynb','cases':'AI_2_Demo_Cases.txt','results':'Demo_Results.json'}
 if kind not in names:raise HTTPException(404)
 p=m.ROOT/'AI_MODELS'/'AI_2'/names[kind];return FileResponse(p,filename=p.name)

from AI_MODELS.AI_3 import engine as shipment_ai
@app.get('/ai/3')
def hybrid3_page(request:Request):return templates.TemplateResponse(request=request,name='ai_3.html',context={'cases':shipment_ai.CASES})
@app.get('/api/hybrid/3/{case}')
def hybrid3_case(case:str):
 try:return {'inputs':shipment_ai.config(case),'fields':shipment_ai.fields(),'description':next(x[2] for x in shipment_ai.CASES if x[0]==case)}
 except ValueError as e:raise HTTPException(404,str(e)) from e
@app.post('/api/hybrid/3/{case}')
def hybrid3_execute(case:str,data:dict=Body(...)):
 try:return shipment_ai.execute(case,data)
 except ValueError as e:raise HTTPException(422,str(e)) from e
@app.get('/api/hybrid/3/engineering/{kind}')
def hybrid3_engineering(kind:str):
 names={'report':'AI_3_Engineering_Report.docx','notebook':'AI_3_Engineering.ipynb','cases':'AI_3_Demo_Cases.txt','results':'Demo_Results.json'}
 if kind not in names:raise HTTPException(404)
 p=m.ROOT/'AI_MODELS'/'AI_3'/names[kind];return FileResponse(p,filename=p.name)

from AI_MODELS.AI_4 import engine as assignment_ai
@app.get('/ai/4')
def hybrid4_page(request:Request):return templates.TemplateResponse(request=request,name='ai_4.html',context={'cases':assignment_ai.CASES})
@app.get('/api/hybrid/4/{case}')
def hybrid4_case(case:str):
 try:return {'inputs':assignment_ai.config(case),'description':next(x[2] for x in assignment_ai.CASES if x[0]==case)}
 except ValueError as e:raise HTTPException(404,str(e)) from e
@app.post('/api/hybrid/4/{case}')
def hybrid4_execute(case:str,data:dict=Body(...)):
 try:return assignment_ai.execute(case,data)
 except ValueError as e:raise HTTPException(422,str(e)) from e
@app.get('/api/hybrid/4/engineering/{kind}')
def hybrid4_engineering(kind:str):
 names={'report':'AI_4_Engineering_Report.docx','notebook':'AI_4_Engineering.ipynb','cases':'AI_4_Demo_Cases.txt','results':'Demo_Results.json'}
 if kind not in names:raise HTTPException(404)
 p=m.ROOT/'AI_MODELS'/'AI_4'/names[kind];return FileResponse(p,filename=p.name)
from .explanations import PAGES
@app.get('/ai/{n}/explain')
def explain(request:Request,n:int):
 if n not in PAGES:raise HTTPException(404)
 return templates.TemplateResponse(request=request,name='ai_explain.html',context={'n':n,'page':PAGES[n]})

from AI_MODELS.AI_5 import engine as planning_ai
@app.get('/ai/5')
def hybrid5_page(request:Request):return templates.TemplateResponse(request=request,name='ai_5.html',context={'cases':planning_ai.CASES})
@app.get('/api/hybrid/5/{case}')
def hybrid5_case(case:str):
 try:return {'inputs':planning_ai.config(case),'description':next(x[2] for x in planning_ai.CASES if x[0]==case)}
 except ValueError as e:raise HTTPException(404,str(e)) from e
@app.post('/api/hybrid/5/{case}')
def hybrid5_execute(case:str,data:dict=Body(...)):
 try:return planning_ai.execute(case,data)
 except ValueError as e:raise HTTPException(422,str(e)) from e
@app.get('/api/hybrid/5/engineering/{kind}')
def hybrid5_engineering(kind:str):
 names={'report':'AI_5_Engineering_Report.docx','notebook':'AI_5_Engineering.ipynb','cases':'AI_5_Demo_Cases.txt','results':'Demo_Results.json'}
 if kind not in names:raise HTTPException(404)
 p=m.ROOT/'AI_MODELS'/'AI_5'/names[kind];return FileResponse(p,filename=p.name)

from AI_MODELS.AI_6 import engine as disruption_ai
@app.get('/ai/6')
def hybrid6_page(request:Request):return templates.TemplateResponse(request=request,name='ai_6.html',context={'cases':disruption_ai.CASES})
@app.get('/api/hybrid/6/{case}')
def hybrid6_case(case:str):
 try:return {'inputs':disruption_ai.config(case),'description':next(x[2] for x in disruption_ai.CASES if x[0]==case)}
 except ValueError as e:raise HTTPException(404,str(e)) from e
@app.post('/api/hybrid/6/{case}')
def hybrid6_execute(case:str,data:dict=Body(...)):
 try:return disruption_ai.execute(case,data)
 except ValueError as e:raise HTTPException(422,str(e)) from e
@app.get('/api/hybrid/6/engineering/{kind}')
def hybrid6_engineering(kind:str):
 names={'report':'AI_6_Engineering_Report.docx','notebook':'AI_6_Engineering.ipynb','cases':'AI_6_Demo_Cases.txt','results':'Demo_Results.json','history':'Historical_Cases.json'}
 if kind not in names:raise HTTPException(404)
 p=m.ROOT/'AI_MODELS'/'AI_6'/names[kind];return FileResponse(p,filename=p.name)

from AI_MODELS.AI_7 import engine as allocation_ai
@app.get('/ai/7')
def hybrid7_page(request:Request):return templates.TemplateResponse(request=request,name='ai_7.html',context={'cases':allocation_ai.CASES})
@app.get('/api/hybrid/7/{case}')
def hybrid7_case(case:str):
 try:return {'inputs':allocation_ai.config(case),'description':next(x[2] for x in allocation_ai.CASES if x[0]==case)}
 except ValueError as e:raise HTTPException(404,str(e)) from e
@app.post('/api/hybrid/7/{case}')
def hybrid7_execute(case:str,data:dict=Body(...)):
 try:return allocation_ai.execute(case,data)
 except ValueError as e:raise HTTPException(422,str(e)) from e
@app.get('/api/hybrid/7/engineering/{kind}')
def hybrid7_engineering(kind:str):
 names={'report':'AI_7_Engineering_Report.docx','notebook':'AI_7_Engineering.ipynb','cases':'AI_7_Demo_Cases.txt','results':'Demo_Results.json','scenarios':'Operational_Scenarios.json'}
 if kind not in names:raise HTTPException(404)
 p=m.ROOT/'AI_MODELS'/'AI_7'/names[kind];return FileResponse(p,filename=p.name)

from AI_MODELS.AI_8 import engine as routing_ai
@app.get('/ai/8')
def hybrid8_page(request:Request):return templates.TemplateResponse(request=request,name='ai_8.html',context={'cases':routing_ai.CASES})
@app.get('/api/hybrid/8/{case}')
def hybrid8_case(case:str):
 try:return {'inputs':routing_ai.config(case),'description':next(x[2] for x in routing_ai.CASES if x[0]==case)}
 except ValueError as e:raise HTTPException(404,str(e)) from e
@app.post('/api/hybrid/8/{case}')
def hybrid8_execute(case:str,data:dict=Body(...)):
 try:return routing_ai.execute(case,data)
 except ValueError as e:raise HTTPException(422,str(e)) from e
@app.get('/api/hybrid/8/engineering/{kind}')
def hybrid8_engineering(kind:str):
 names={'report':'AI_8_Engineering_Report.docx','notebook':'AI_8_Engineering.ipynb','cases':'AI_8_Demo_Cases.txt','results':'Demo_Results.json','scenarios':'Operational_Scenarios.json'}
 if kind not in names:raise HTTPException(404)
 p=m.ROOT/'AI_MODELS'/'AI_8'/names[kind];return FileResponse(p,filename=p.name)

from AI_MODELS.AI_9 import engine as coordination_ai
@app.get('/ai/9')
def hybrid9_page(request:Request):return templates.TemplateResponse(request=request,name='ai_9.html',context={'cases':coordination_ai.CASES})
@app.get('/api/hybrid/9/{case}')
def hybrid9_case(case:str):
 try:return {'inputs':coordination_ai.config(case),'description':next(x[2] for x in coordination_ai.CASES if x[0]==case)}
 except ValueError as e:raise HTTPException(404,str(e)) from e
@app.post('/api/hybrid/9/{case}')
def hybrid9_execute(case:str,data:dict=Body(...)):
 try:return coordination_ai.execute(case,data)
 except ValueError as e:raise HTTPException(422,str(e)) from e
@app.get('/api/hybrid/9/engineering/{kind}')
def hybrid9_engineering(kind:str):
 names={'report':'AI_9_Engineering_Report.docx','notebook':'AI_9_Engineering.ipynb','cases':'AI_9_Demo_Cases.txt','results':'Demo_Results.json','scenarios':'Operational_Scenarios.json'}
 if kind not in names:raise HTTPException(404)
 p=m.ROOT/'AI_MODELS'/'AI_9'/names[kind];return FileResponse(p,filename=p.name)
from AI_MODELS.AI_10 import engine as risk_ai
@app.get('/ai/10')
def hybrid10_page(request:Request):return templates.TemplateResponse(request=request,name='ai_10.html',context={'cases':risk_ai.CASES})
@app.get('/api/hybrid/10/{case}')
def hybrid10_case(case:str):
 try:return {'inputs':risk_ai.config(case),'description':next(x[2] for x in risk_ai.CASES if x[0]==case)}
 except ValueError as e:raise HTTPException(404,str(e)) from e
@app.post('/api/hybrid/10/{case}')
def hybrid10_execute(case:str,data:dict=Body(...)):
 try:return risk_ai.execute(case,data)
 except ValueError as e:raise HTTPException(422,str(e)) from e
@app.get('/api/hybrid/10/engineering/{kind}')
def hybrid10_engineering(kind:str):
 names={'report':'AI_10_Engineering_Report.md','notebook':'AI_10_Engineering.ipynb','cases':'AI_10_Demo_Cases.txt','results':'Demo_Results.json','scenarios':'Operational_Scenarios.json'}
 if kind not in names:raise HTTPException(404)
 p=m.ROOT/'AI_MODELS'/'AI_10'/names[kind];return FileResponse(p,filename=p.name)

from AI_MODELS.AI_11 import engine as dispatch_ai
@app.get('/ai/11')
def hybrid11_page(request:Request):return templates.TemplateResponse(request=request,name='ai_11.html',context={'cases':dispatch_ai.CASES})
@app.get('/api/hybrid/11/{case}')
def hybrid11_case(case:str):
 try:return {'inputs':dispatch_ai.config(case),'description':next(x[2] for x in dispatch_ai.CASES if x[0]==case)}
 except ValueError as e:raise HTTPException(404,str(e)) from e
@app.post('/api/hybrid/11/{case}')
def hybrid11_execute(case:str,data:dict=Body(...)):
 try:return dispatch_ai.execute(case,data)
 except ValueError as e:raise HTTPException(422,str(e)) from e
@app.get('/api/hybrid/11/engineering/{kind}')
def hybrid11_engineering(kind:str):
 names={'report':'AI_11_Engineering_Report.md','notebook':'AI_11_Engineering.ipynb','cases':'AI_11_Demo_Cases.txt','results':'Demo_Results.json','scenarios':'Operational_Scenarios.json'}
 if kind not in names:raise HTTPException(404)
 p=m.ROOT/'AI_MODELS'/'AI_11'/names[kind];return FileResponse(p,filename=p.name)

from AI_MODELS.AI_12 import engine as contingency_ai
@app.get('/ai/12')
def hybrid12_page(request:Request):return templates.TemplateResponse(request=request,name='ai_12.html',context={'cases':contingency_ai.CASES})
@app.get('/api/hybrid/12/{case}')
def hybrid12_case(case:str):
 try:return {'inputs':contingency_ai.config(case),'description':next(x[2] for x in contingency_ai.CASES if x[0]==case)}
 except ValueError as e:raise HTTPException(404,str(e)) from e
@app.post('/api/hybrid/12/{case}')
def hybrid12_execute(case:str,data:dict=Body(...)):
 try:return contingency_ai.execute(case,data)
 except ValueError as e:raise HTTPException(422,str(e)) from e
@app.get('/api/hybrid/12/engineering/{kind}')
def hybrid12_engineering(kind:str):
 names={'report':'AI_12_Engineering_Report.md','notebook':'AI_12_Engineering.ipynb','cases':'AI_12_Demo_Cases.txt','results':'Demo_Results.json','scenarios':'Operational_Scenarios.json'}
 if kind not in names:raise HTTPException(404)
 p=m.ROOT/'AI_MODELS'/'AI_12'/names[kind];return FileResponse(p,filename=p.name)

from OPT_MODELS.OPT_01 import engine as transport
@app.get('/optimisation')
def opt_home(request:Request):return templates.TemplateResponse(request=request,name='opt_home.html')
@app.get('/optimisation/1')
def opt_page(request:Request):return templates.TemplateResponse(request=request,name='opt_1.html',context={'cases':transport.CASES})
@app.get('/optimisation/1/explain')
def opt_explain(request:Request):return templates.TemplateResponse(request=request,name='opt_explain.html')
@app.get('/api/optimisation/1/{case}')
def opt_case(case:str):
 try:return {'inputs':transport.config(case)}
 except ValueError as e:raise HTTPException(404,str(e)) from e
@app.post('/api/optimisation/1/{case}')
def opt_execute(case:str,data:dict=Body(...)):
 try:return transport.execute(case,data)
 except ValueError as e:raise HTTPException(422,str(e)) from e
@app.get('/api/optimisation/1/engineering/{kind}')
def opt_file(kind:str):
 names={'report':'OPT_01_Engineering_Report.docx','notebook':'OPT_01_Engineering.ipynb','cases':'OPT_01_Demo_Cases.txt','results':'Demo_Results.json','scenarios':'Operational_Scenarios.json'}
 if kind not in names:raise HTTPException(404)
 p=m.ROOT/'OPT_MODELS'/'OPT_01'/names[kind];return FileResponse(p,filename=p.name)

from OPT_MODELS.OPT_02 import engine as fleet
@app.get('/optimisation/2')
def opt2_page(request:Request):return templates.TemplateResponse(request=request,name='opt_2.html',context={'cases':fleet.CASES})
@app.get('/optimisation/2/explain')
def opt2_explain(request:Request):return templates.TemplateResponse(request=request,name='opt2_explain.html')
@app.get('/api/optimisation/2/{case}')
def opt2_case(case:str):
 try:return {'inputs':fleet.config(case)}
 except ValueError as e:raise HTTPException(404,str(e)) from e
@app.post('/api/optimisation/2/{case}')
def opt2_execute(case:str,data:dict=Body(...)):
 try:return fleet.execute(case,data)
 except ValueError as e:raise HTTPException(422,str(e)) from e
@app.get('/api/optimisation/2/engineering/{kind}')
def opt2_file(kind:str):
 names={'report':'OPT_02_Engineering_Report.docx','notebook':'OPT_02_Engineering.ipynb','cases':'OPT_02_Demo_Cases.txt','results':'Demo_Results.json','scenarios':'Operational_Scenarios.json'}
 if kind not in names:raise HTTPException(404)
 p=m.ROOT/'OPT_MODELS'/'OPT_02'/names[kind];return FileResponse(p,filename=p.name)

from OPT_MODELS.OPT_03 import engine as routing
@app.get('/optimisation/3')
def opt3_page(request:Request):return templates.TemplateResponse(request=request,name='opt_3.html',context={'cases':routing.CASES})
@app.get('/optimisation/3/explain')
def opt3_explain(request:Request):return templates.TemplateResponse(request=request,name='opt3_explain.html')
@app.get('/api/optimisation/3/{case}')
def opt3_case(case:str):
 try:return {'inputs':routing.config(case)}
 except ValueError as e:raise HTTPException(404,str(e)) from e
@app.post('/api/optimisation/3/{case}')
def opt3_execute(case:str,data:dict=Body(...)):
 try:return routing.execute(case,data)
 except ValueError as e:raise HTTPException(422,str(e)) from e
@app.get('/api/optimisation/3/engineering/{kind}')
def opt3_file(kind:str):
 names={'report':'OPT_03_Engineering_Report.docx','notebook':'OPT_03_Engineering.ipynb','cases':'OPT_03_Demo_Cases.txt','results':'Demo_Results.json','scenarios':'Operational_Scenarios.json'}
 if kind not in names:raise HTTPException(404)
 p=m.ROOT/'OPT_MODELS'/'OPT_03'/names[kind];return FileResponse(p,filename=p.name)

from OPT_MODELS.OPT_04 import engine as scheduled_routing
@app.get('/optimisation/4')
def opt4_page(request:Request):return templates.TemplateResponse(request=request,name='opt_4.html',context={'cases':scheduled_routing.CASES})
@app.get('/optimisation/4/explain')
def opt4_explain(request:Request):return templates.TemplateResponse(request=request,name='opt4_explain.html')
@app.get('/api/optimisation/4/{case}')
def opt4_case(case:str):
 try:return {'inputs':scheduled_routing.config(case)}
 except ValueError as e:raise HTTPException(404,str(e)) from e
@app.post('/api/optimisation/4/{case}')
def opt4_execute(case:str,data:dict=Body(...)):
 try:return scheduled_routing.execute(case,data)
 except ValueError as e:raise HTTPException(422,str(e)) from e
@app.get('/api/optimisation/4/engineering/{kind}')
def opt4_file(kind:str):
 names={'report':'OPT_04_Engineering_Report.docx','notebook':'OPT_04_Engineering.ipynb','cases':'OPT_04_Demo_Cases.txt','results':'Demo_Results.json','scenarios':'Operational_Scenarios.json'}
 if kind not in names:raise HTTPException(404)
 p=m.ROOT/'OPT_MODELS'/'OPT_04'/names[kind];return FileResponse(p,filename=p.name)

from OPT_MODELS.OPT_05 import engine as driver_scheduling
@app.get('/optimisation/5')
def opt5_page(request:Request):return templates.TemplateResponse(request=request,name='opt_5.html',context={'cases':driver_scheduling.CASES})
@app.get('/optimisation/5/explain')
def opt5_explain(request:Request):return templates.TemplateResponse(request=request,name='opt5_explain.html')
@app.get('/api/optimisation/5/{case}')
def opt5_case(case:str):
 try:return {'inputs':driver_scheduling.config(case)}
 except ValueError as e:raise HTTPException(404,str(e)) from e
@app.post('/api/optimisation/5/{case}')
def opt5_execute(case:str,data:dict=Body(...)):
 try:return driver_scheduling.execute(case,data)
 except ValueError as e:raise HTTPException(422,str(e)) from e
@app.get('/api/optimisation/5/engineering/{kind}')
def opt5_file(kind:str):
 names={'report':'OPT_05_Engineering_Report.docx','notebook':'OPT_05_Engineering.ipynb','cases':'OPT_05_Demo_Cases.txt','results':'Demo_Results.json','scenarios':'Operational_Scenarios.json'}
 if kind not in names:raise HTTPException(404)
 p=m.ROOT/'OPT_MODELS'/'OPT_05'/names[kind];return FileResponse(p,filename=p.name)

from OPT_MODELS.OPT_06 import engine as network_flow
@app.get('/optimisation/6')
def opt6_page(request:Request):return templates.TemplateResponse(request=request,name='opt_6.html',context={'cases':network_flow.CASES})
@app.get('/optimisation/6/explain')
def opt6_explain(request:Request):return templates.TemplateResponse(request=request,name='opt6_explain.html')
@app.get('/api/optimisation/6/{case}')
def opt6_case(case:str):
 try:return {'inputs':network_flow.config(case)}
 except ValueError as e:raise HTTPException(404,str(e)) from e
@app.post('/api/optimisation/6/{case}')
def opt6_execute(case:str,data:dict=Body(...)):
 try:return network_flow.execute(case,data)
 except ValueError as e:raise HTTPException(422,str(e)) from e
@app.get('/api/optimisation/6/engineering/{kind}')
def opt6_file(kind:str):
 names={'report':'OPT_06_Engineering_Report.docx','notebook':'OPT_06_Engineering.ipynb','cases':'OPT_06_Demo_Cases.txt','results':'Demo_Results.json','scenarios':'Operational_Scenarios.json'}
 if kind not in names:raise HTTPException(404)
 p=m.ROOT/'OPT_MODELS'/'OPT_06'/names[kind];return FileResponse(p,filename=p.name)

from OPT_MODELS.OPT_07 import engine as knapsack
@app.get('/optimisation/7')
def opt7_page(request:Request):return templates.TemplateResponse(request=request,name='opt_7.html',context={'cases':knapsack.CASES})
@app.get('/optimisation/7/explain')
def opt7_explain(request:Request):return templates.TemplateResponse(request=request,name='opt7_explain.html')
@app.get('/api/optimisation/7/{case}')
def opt7_case(case:str):
 try:return {'inputs':knapsack.config(case)}
 except ValueError as e:raise HTTPException(404,str(e)) from e
@app.post('/api/optimisation/7/{case}')
def opt7_execute(case:str,data:dict=Body(...)):
 try:return knapsack.execute(case,data)
 except ValueError as e:raise HTTPException(422,str(e)) from e
@app.get('/api/optimisation/7/engineering/{kind}')
def opt7_file(kind:str):
 names={'report':'OPT_07_Engineering_Report.docx','notebook':'OPT_07_Engineering.ipynb','cases':'OPT_07_Demo_Cases.txt','results':'Demo_Results.json','scenarios':'Operational_Scenarios.json'}
 if kind not in names:raise HTTPException(404)
 p=m.ROOT/'OPT_MODELS'/'OPT_07'/names[kind];return FileResponse(p,filename=p.name)

from OPT_MODELS.OPT_08 import engine as facility
@app.get('/optimisation/8')
def opt8_page(request:Request):return templates.TemplateResponse(request=request,name='opt_8.html',context={'cases':facility.CASES})
@app.get('/optimisation/8/explain')
def opt8_explain(request:Request):return templates.TemplateResponse(request=request,name='opt8_explain.html')
@app.get('/api/optimisation/8/{case}')
def opt8_case(case:str):
 try:return {'inputs':facility.config(case)}
 except ValueError as e:raise HTTPException(404,str(e)) from e
@app.post('/api/optimisation/8/{case}')
def opt8_execute(case:str,data:dict=Body(...)):
 try:return facility.execute(case,data)
 except ValueError as e:raise HTTPException(422,str(e)) from e
@app.get('/api/optimisation/8/engineering/{kind}')
def opt8_file(kind:str):
 names={'report':'OPT_08_Engineering_Report.docx','notebook':'OPT_08_Engineering.ipynb','cases':'OPT_08_Demo_Cases.txt','results':'Demo_Results.json','scenarios':'Operational_Scenarios.json'}
 if kind not in names:raise HTTPException(404)
 p=m.ROOT/'OPT_MODELS'/'OPT_08'/names[kind];return FileResponse(p,filename=p.name)
from OPT_MODELS.OPT_09 import engine as pareto
@app.get('/optimisation/9')
def opt9_page(request:Request):return templates.TemplateResponse(request=request,name='opt_9.html',context={'cases':pareto.CASES})
@app.get('/optimisation/9/explain')
def opt9_explain(request:Request):return templates.TemplateResponse(request=request,name='opt9_explain.html')
@app.get('/api/optimisation/9/{case}')
def opt9_case(case:str):
 try:return {'inputs':pareto.config(case)}
 except ValueError as e:raise HTTPException(404,str(e)) from e
@app.post('/api/optimisation/9/{case}')
def opt9_execute(case:str,data:dict=Body(...)):
 try:return pareto.execute(case,data)
 except ValueError as e:raise HTTPException(422,str(e)) from e
@app.get('/api/optimisation/9/engineering/{kind}')
def opt9_file(kind:str):
 names={'report':'OPT_09_Engineering_Report.docx','notebook':'OPT_09_Engineering.ipynb','cases':'OPT_09_Demo_Cases.txt','results':'Demo_Results.json','scenarios':'Operational_Scenarios.json'}
 if kind not in names:raise HTTPException(404)
 p=m.ROOT/'OPT_MODELS'/'OPT_09'/names[kind];return FileResponse(p,filename=p.name)

from OPT_MODELS.OPT_10 import engine as stochastic
@app.get('/optimisation/10')
def opt10_page(request:Request):return templates.TemplateResponse(request=request,name='opt_10.html',context={'cases':stochastic.CASES})
@app.get('/optimisation/10/explain')
def opt10_explain(request:Request):return templates.TemplateResponse(request=request,name='opt10_explain.html')
@app.get('/api/optimisation/10/{case}')
def opt10_case(case:str):
 try:return {'inputs':stochastic.config(case)}
 except ValueError as e:raise HTTPException(404,str(e)) from e
@app.post('/api/optimisation/10/{case}')
def opt10_execute(case:str,data:dict=Body(...)):
 try:return stochastic.execute(case,data)
 except ValueError as e:raise HTTPException(422,str(e)) from e
@app.get('/api/optimisation/10/engineering/{kind}')
def opt10_file(kind:str):
 names={'report':'OPT_10_Engineering_Report.docx','notebook':'OPT_10_Engineering.ipynb','cases':'OPT_10_Demo_Cases.txt','results':'Demo_Results.json','scenarios':'Operational_Scenarios.json'}
 if kind not in names:raise HTTPException(404)
 p=m.ROOT/'OPT_MODELS'/'OPT_10'/names[kind];return FileResponse(p,filename=p.name)

from .operations import router as operations_router
app.include_router(operations_router)

from .centres import router as centres_router
app.include_router(centres_router)
