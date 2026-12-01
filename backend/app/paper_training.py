"""File-backed domain boundary for explicitly authorized paper experiments."""
import json, os, subprocess, sys, threading, uuid, zipfile, time
import psutil
from pathlib import Path
from fastapi import APIRouter, Request, HTTPException, Query, Response
from app import paper_catalog
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from app.core.local_compute import local_compute_gate

router = APIRouter(prefix='/paper-training', tags=['paper-training'])
_lock = threading.Lock()
_active = set()
SOURCE = Path(os.getenv('YWA_PAPER_SOURCE', str(Path(__file__).resolve().parents[2] / 'data' / 'paper-datasets')))
_environment_cache={}
_environment_lock=threading.Lock()

def environment_info():
    with _environment_lock:
        if time.monotonic()-_environment_cache.get('time',-100)<30:return _environment_cache['value']
        try:
            code='import torch,json; print(json.dumps(dict(torch_version=torch.__version__,cuda=torch.cuda.is_available(),device=torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",cuda_runtime=torch.version.cuda)))'
            r=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,timeout=20)
            value=json.loads(r.stdout) if r.returncode==0 else {'cuda':False,'error':r.stderr[-1000:]}
        except Exception as exc:value={'cuda':False,'error':str(exc)}
        _environment_cache.update(time=time.monotonic(),value=value)
        return value

def child_alive(row):
    try:
        process=psutil.Process(row.get('pid',-1))
        return abs(process.create_time()-row.get('process_created',0))<1 and any('paper_train.py' in arg for arg in process.cmdline())
    except (psutil.Error,ValueError): return False

class RunConfig(BaseModel):
    epochs: int = Field(default=200, ge=1, le=200)
    batch: int = Field(default=8, ge=1, le=16)

class PaperStore:
    def __init__(self, request):
        self.root=request.app.state.storage.data_dir/'paper-training'
        self.root.mkdir(parents=True,exist_ok=True)
        self.project=request.app.state.settings.project_root
    def write(self,path,value):
        tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8'); os.replace(tmp,path)
    def read(self,path,default=None):
        try: return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default
        except (OSError,json.JSONDecodeError): return default
    def runpath(self,id):
        try: uuid.UUID(id)
        except ValueError: raise HTTPException(400,'Invalid run id')
        p=self.root/id
        if not (p/'run.json').exists(): raise HTTPException(404,'Run not found')
        return p
    def scan(self):
        result=[]
        for name,role in [('300W-LP.zip','train'),('AFLW2000-3D.zip','external_test'),('BK-1.zip','pending_preprocessing'),('BK-2.zip','pending_preprocessing')]:
            path=(SOURCE/name).resolve()
            if not path.is_relative_to(SOURCE.resolve()): raise HTTPException(400,'Archive escapes approved source')
            if not path.exists(): continue
            with zipfile.ZipFile(path) as z:
                names=set(z.namelist()); count=sum(n.endswith('.jpg') and n[:-4]+'.mat' in names for n in names)
                if not count: count=sum(n.endswith('_rgb.png') for n in names)
            result.append(dict(name=name,path=str(path),samples=count,role=role,bytes=path.stat().st_size))
        if not any(x['role']=='train' for x in result): raise HTTPException(400,'300W-LP.zip missing')
        self.write(self.root/'datasets.json',result)
        return result
    def list(self):
        result=[]
        for p in self.root.glob('*/run.json'):
            row=self.read(p); id=row['id']
            if row['state'] in ('queued','checking','waiting_environment','smoke','training','stopping') and id not in _active and not child_alive(row):
                row['state']='interrupted'; row['error']='Backend restarted; explicitly resume from checkpoint.'
            folder=p.parent/'runs'/'head_paper_v1'
            row['progress']=self.read(folder/'status.json',{})
            if row['state']=='smoke': row['progress']=self.read(p.parent/'runs'/'smoke'/'status.json',{})
            row['metrics']=[]
            metrics=folder/'metrics.jsonl'
            if metrics.exists():
                for line in metrics.read_text(encoding='utf-8').splitlines():
                    try: row['metrics'].append(json.loads(line))
                    except json.JSONDecodeError: pass
            row['config']=self.read(folder/'config.json',{})
            row['checkpoint']=(folder/'last.pt').exists()
            logs=p.parent/'train.log'; row['logs']=''
            if logs.exists():
                with logs.open('rb') as f:
                    f.seek(max(0,logs.stat().st_size-16000)); row['logs']=f.read().decode('utf-8','replace')
            result.append(row)
        return sorted(result,key=lambda x:x['created'],reverse=True)
    def launch(self,config,id=None):
        import datetime
        with _lock:
            if _active or any(child_alive(self.read(f)) for f in self.root.glob('*/run.json')): raise HTTPException(409,'A paper training job is already active')
            if not self.read(self.root/'datasets.json'): raise HTTPException(400,'Import datasets first')
            id=id or str(uuid.uuid4()); p=self.root/id; p.mkdir(exist_ok=True)
            stop=p/'runs'/'head_paper_v1'/'STOP'
            stop.unlink(missing_ok=True)
            (p/'runs'/'smoke'/'STOP').unlink(missing_ok=True)
            row=dict(id=id,state='queued',epochs=config.epochs,batch=config.batch,created=datetime.datetime.now().isoformat(),error=None)
            self.write(p/'run.json',row); _active.add(id)
            threading.Thread(target=self.worker,args=(p,row),name='ywa-training-paper-'+id,daemon=True).start()
            return row
    def worker(self,p,row):
        def state(value): row['state']=value; self.write(p/'run.json',row)
        try:
            # Explicitly submitted job waits for the independently installed GPU
            # environment. It never claims to train while dependencies are missing.
            deadline=time.monotonic()+7200
            while True:
                if (p/'runs'/'head_paper_v1'/'STOP').exists(): state('stopped'); return
                check=subprocess.run([sys.executable,'-c','import torch, scipy; import os; assert os.environ.get("YWA_PAPER_CPU")=="1" or torch.cuda.is_available(), "CUDA unavailable: GPU PyTorch installation pending"; print(torch.__version__,torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU")'],capture_output=True,text=True,timeout=60)
                if check.returncode==0: break
                row['environment_message']=check.stderr[-1500:]; state('waiting_environment')
                if time.monotonic()>deadline: raise RuntimeError('GPU environment was not ready within 2 hours')
                time.sleep(10)
            row.pop('environment_message',None)
            with local_compute_gate.acquire():
                if (p/'runs'/'head_paper_v1'/'STOP').exists(): state('stopped'); return
                state('checking')
                base=[sys.executable,'-u',str(self.project/'scripts'/'paper_train.py'),'--source',str(SOURCE),'--root',str(p),'--epochs',str(row['epochs']),'--batch',str(row['batch']),'--workers','0']
                with (p/'train.log').open('a',encoding='utf-8') as log:
                    log.write(check.stdout); log.flush()
                    for stage,extra in [('smoke',['--smoke']),('training',['--resume'])]:
                        if (p/'runs'/'head_paper_v1'/'STOP').exists(): state('stopped'); return
                        state(stage)
                        child=subprocess.Popen(base+extra,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONIOENCODING':'utf-8'})
                        row['pid']=child.pid; row['process_created']=psutil.Process(child.pid).create_time(); self.write(p/'run.json',row)
                        code=child.wait()
                        row.pop('pid',None); row.pop('process_created',None)
                        if code: raise RuntimeError(f'{stage} exited {code}; see log')
                state('stopped' if (p/'runs'/'head_paper_v1'/'STOP').exists() else 'completed')
        except Exception as exc:
            row['error']=str(exc); state('failed')
        finally:
            with _lock: _active.discard(row['id'])

@router.get('')
def overview(request:Request):
    store=PaperStore(request)
    datasets=store.read(store.root/'datasets.json',[])
    for item in datasets:
        path=SOURCE/item['name'];item['available']=path.is_file()
        item['audit']=store.read(store.root/('audit-'+item['name']+'.json'),{})
        if item['audit'].get('state')=='running' and str(path.resolve()) not in paper_catalog._audits: item['audit']['state']='interrupted'
    return {'datasets':datasets,'runs':store.list(),'source':str(SOURCE),'gaze_available':False}

@router.get('/samples/{name}')
def samples(name:str,offset:int=Query(0,ge=0),limit:int=Query(8,ge=1,le=24)):
    return paper_catalog.samples(SOURCE,name,offset,limit)

@router.get('/environment')
def environment():return environment_info()

@router.get('/samples/{name}/{index}/image')
def sample_image(name:str,index:int):
    return Response(paper_catalog.thumbnail(SOURCE,name,index),media_type='image/jpeg')

@router.post('/datasets/{name}/validate')
def validate(name:str,request:Request):return paper_catalog.audit(PaperStore(request),SOURCE,name)

@router.get('/runs/{id}/metrics')
def metrics(id:str,request:Request):
    p=PaperStore(request).runpath(id)/'runs'/'head_paper_v1'/'metrics.jsonl'
    if not p.exists():raise HTTPException(404,'No metrics yet')
    return FileResponse(p,filename='head-pose-metrics.jsonl')

@router.post('/import')
def register(request:Request): return PaperStore(request).scan()

@router.post('/runs')
def start(config:RunConfig,request:Request): return PaperStore(request).launch(config)

@router.post('/runs/{id}/stop')
def stop(id:str,request:Request):
    store=PaperStore(request); p=store.runpath(id); folder=p/'runs'/'head_paper_v1'; folder.mkdir(parents=True,exist_ok=True); (folder/'STOP').touch()
    smoke=p/'runs'/'smoke'; smoke.mkdir(parents=True,exist_ok=True); (smoke/'STOP').touch()
    return {'stop_requested':True}

@router.post('/runs/{id}/resume')
def resume(id:str,request:Request):
    store=PaperStore(request); p=store.runpath(id); row=store.read(p/'run.json')
    return store.launch(RunConfig(epochs=row['epochs'],batch=row['batch']),id)

@router.get('/runs/{id}/checkpoint')
def checkpoint(id:str,request:Request):
    p=PaperStore(request).runpath(id)/'runs'/'head_paper_v1'/'last.pt'
    if not p.exists(): raise HTTPException(404,'No checkpoint yet')
    return FileResponse(p,filename='paper-head-last.pt')
