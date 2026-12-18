from pathlib import Path
import sys,subprocess,time,json,datetime,platform,os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[key]="2"
root=Path(__file__).resolve().parents[1]; m=root/'MODELS'/'ML01_Travel_Time_Prediction'; action=sys.argv[1]; py=sys.executable
commands={'verify':[py,str(m/'engine.py'),'verify','--source','supplied'],'train':[py,str(m/'engine.py'),'train','--source','local'],'local':[py,str(m/'engine.py'),'verify','--source','local'],'test':[py,'-m','pytest','-q',str(root/'MODELS')],'notebook':[py,str(m/'build_notebook.py')],'lab':[py,'-m','jupyterlab',str(root/'MODELS')],'data':[py,str(m/'engine.py'),'generate']}
m2=root/'MODELS'/'ML02_Late_Delivery_Risk'
commands.update({'verify2':[py,str(m2/'engine.py'),'verify','--source','supplied'],'train2':[py,str(m2/'engine.py'),'train','--source','local'],'local2':[py,str(m2/'engine.py'),'verify','--source','local'],'notebook2':[py,str(m2/'build_notebook.py')]})
m3=root/'MODELS'/'ML03_Demand_Forecasting'
commands.update({'verify3':[py,str(m3/'engine.py'),'verify','--source','supplied'],'train3':[py,str(m3/'engine.py'),'train','--source','local'],'local3':[py,str(m3/'engine.py'),'verify','--source','local'],'notebook3':[py,str(m3/'build_notebook.py')]})
m4=root/'MODELS'/'ML04_Fuel_Consumption'
commands.update({'verify4':[py,str(m4/'engine.py'),'verify','--source','supplied'],'train4':[py,str(m4/'engine.py'),'train','--source','local'],'local4':[py,str(m4/'engine.py'),'verify','--source','local'],'notebook4':[py,str(m4/'build_notebook.py')]})
m5=root/'MODELS'/'ML05_Vehicle_Breakdown_Risk'
commands.update({'verify5':[py,str(m5/'engine.py'),'verify','--source','supplied'],'train5':[py,str(m5/'engine.py'),'train','--source','local'],'local5':[py,str(m5/'engine.py'),'verify','--source','local'],'notebook5':[py,str(m5/'build_notebook.py')]})
m6=root/'MODELS'/'ML06_Abnormal_Vehicle_Behaviour'
commands.update({'verify6':[py,str(m6/'engine.py'),'verify','--source','supplied'],'train6':[py,str(m6/'engine.py'),'train','--source','local'],'local6':[py,str(m6/'engine.py'),'verify','--source','local'],'notebook6':[py,str(m6/'build_notebook.py')]})
m7=root/'MODELS'/'ML07_Delivery_Zone_Clustering'
commands.update({'verify7':[py,str(m7/'engine.py'),'verify','--source','supplied'],'train7':[py,str(m7/'engine.py'),'train','--source','local'],'local7':[py,str(m7/'engine.py'),'verify','--source','local'],'notebook7':[py,str(m7/'build_notebook.py')]})
m8=root/'MODELS'/'ML08_Customer_Segmentation'
commands.update({'verify8':[py,str(m8/'engine.py'),'verify','--source','supplied'],'train8':[py,str(m8/'engine.py'),'train','--source','local'],'local8':[py,str(m8/'engine.py'),'verify','--source','local'],'notebook8':[py,str(m8/'build_notebook.py')]})
m9=root/'MODELS'/'ML09_Delivery_Failure'
commands.update({'verify9':[py,str(m9/'engine.py'),'verify','--source','supplied'],'train9':[py,str(m9/'engine.py'),'train','--source','local'],'local9':[py,str(m9/'engine.py'),'verify','--source','local'],'notebook9':[py,str(m9/'build_notebook.py')]})
m10=root/'MODELS'/'ML10_Remaining_Useful_Life'
commands.update({'verify10':[py,str(m10/'engine.py'),'verify','--source','supplied'],'train10':[py,str(m10/'engine.py'),'train','--source','local'],'local10':[py,str(m10/'engine.py'),'verify','--source','local'],'notebook10':[py,str(m10/'build_notebook.py')]})
m11=root/'MODELS'/'ML11_Travel_Time_Uncertainty'
commands.update({'verify11':[py,str(m11/'engine.py'),'verify','--source','supplied'],'train11':[py,str(m11/'engine.py'),'train','--source','local'],'local11':[py,str(m11/'engine.py'),'verify','--source','local'],'notebook11':[py,str(m11/'build_notebook.py')]})
m12=root/'MODELS'/'ML12_Traffic_Congestion'
commands.update({'verify12':[py,str(m12/'engine.py'),'verify','--source','supplied'],'train12':[py,str(m12/'engine.py'),'train','--source','local'],'local12':[py,str(m12/'engine.py'),'verify','--source','local'],'notebook12':[py,str(m12/'build_notebook.py')]})
m13=root/'MODELS'/'ML13_Loading_Time_Prediction'
commands.update({'verify13':[py,str(m13/'engine.py'),'verify','--source','supplied'],'train13':[py,str(m13/'engine.py'),'train','--source','local'],'local13':[py,str(m13/'engine.py'),'verify','--source','local'],'notebook13':[py,str(m13/'build_notebook.py')]})
m14=root/'MODELS'/'ML14_Order_Cancellation'
commands.update({'verify14':[py,str(m14/'engine.py'),'verify','--source','supplied'],'train14':[py,str(m14/'engine.py'),'train','--source','local'],'local14':[py,str(m14/'engine.py'),'verify','--source','local'],'notebook14':[py,str(m14/'build_notebook.py')]})
m15=root/'MODELS'/'ML15_Depot_Workload'
commands.update({'verify15':[py,str(m15/'engine.py'),'verify','--source','supplied'],'train15':[py,str(m15/'engine.py'),'train','--source','local'],'local15':[py,str(m15/'engine.py'),'verify','--source','local'],'notebook15':[py,str(m15/'build_notebook.py')]})
m16=root/'MODELS'/'ML16_Abnormal_Fuel_Consumption'
commands.update({'verify16':[py,str(m16/'engine.py'),'verify','--source','supplied'],'train16':[py,str(m16/'engine.py'),'train','--source','local'],'local16':[py,str(m16/'engine.py'),'verify','--source','local'],'notebook16':[py,str(m16/'build_notebook.py')]})
m17=root/'MODELS'/'ML17_Shipment_Consolidation'
commands.update({'verify17':[py,str(m17/'engine.py'),'verify','--source','supplied'],'train17':[py,str(m17/'engine.py'),'train','--source','local'],'local17':[py,str(m17/'engine.py'),'verify','--source','local'],'notebook17':[py,str(m17/'build_notebook.py')]})
m18=root/'MODELS'/'ML18_Carrier_Recommendation'
commands.update({'verify18':[py,str(m18/'engine.py'),'verify','--source','supplied'],'train18':[py,str(m18/'engine.py'),'train','--source','local'],'local18':[py,str(m18/'engine.py'),'verify','--source','local'],'notebook18':[py,str(m18/'build_notebook.py')]})
m19=root/'MODELS'/'ML19_Route_Ranking'
commands.update({'verify19':[py,str(m19/'engine.py'),'verify','--source','supplied'],'train19':[py,str(m19/'engine.py'),'train','--source','local'],'local19':[py,str(m19/'engine.py'),'verify','--source','local'],'notebook19':[py,str(m19/'build_notebook.py')]})
m20=root/'MODELS'/'ML20_Vehicle_Fault_Diagnosis'
commands.update({'verify20':[py,str(m20/'engine.py'),'verify','--source','supplied'],'train20':[py,str(m20/'engine.py'),'train','--source','local'],'local20':[py,str(m20/'engine.py'),'verify','--source','local'],'notebook20':[py,str(m20/'build_notebook.py')]})
m21=root/'MODELS'/'ML21_Telemetry_Compression'
commands.update({'verify21':[py,str(m21/'engine.py'),'verify','--source','supplied'],'train21':[py,str(m21/'engine.py'),'train','--source','local'],'local21':[py,str(m21/'engine.py'),'verify','--source','local'],'notebook21':[py,str(m21/'build_notebook.py')]})
m22=root/'MODELS'/'ML22_Dynamic_Fleet_Dispatch'
commands.update({'verify22':[py,str(m22/'engine.py'),'verify','--source','supplied'],'train22':[py,str(m22/'engine.py'),'train','--source','local'],'local22':[py,str(m22/'engine.py'),'verify','--source','local'],'notebook22':[py,str(m22/'build_notebook.py')]})
start=time.monotonic(); rc=1
try:
    if action=='preflight':
        import numpy,pandas,scipy,sklearn,joblib,matplotlib,nbformat,nbclient,pytest,xgboost,statsmodels,catboost,lightgbm
        print(platform.platform(),platform.python_version(),'CPU:',os.cpu_count(),'scikit-learn:',sklearn.__version__); rc=0
    elif action=='data':
        import hashlib
        rc=0
        for module in (m,m2,m3,m4,m5,m6,m7,m8,m9,m10,m11,m12,m13,m14,m15,m16,m17,m18,m19,m20,m21,m22):
            data=module/'DATASETS'; mf=json.loads((data/'manifest.json').read_text())
            valid=all((data/k).is_file() and hashlib.sha256((data/k).read_bytes()).hexdigest()==v for k,v in mf['files'].items())
            print(module.name, 'dataset verified' if valid else 'integrity failure; restore from ZIP')
            rc=max(rc,int(not valid))
    else: rc=subprocess.call(commands[action],cwd=root)
except Exception as ex: print(type(ex).__name__,str(ex)); rc=1
finally:
    log=root/'LOGS'/'execution_history.jsonl'; log.parent.mkdir(exist_ok=True)
    with log.open('a',encoding='utf-8') as f: f.write(json.dumps({'version':'V22','action':action,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'seconds':round(time.monotonic()-start,3),'exit_code':rc,'status':'PASS' if rc==0 else 'FAIL'})+'\n')
print('GREEN - PASSED' if rc==0 else 'RED - FAILED'); sys.exit(rc)
