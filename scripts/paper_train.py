"""Paper-inspired head-pose reproduction; see REPRODUCTION.txt for assumptions."""
import argparse, csv, io, json, math, os, random, time, zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageDraw
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1] / 'data' / 'paper-training'
SOURCE = Path('E:/学习监督数据集')

def rotation(a):
    x,y,z = a; cx,sx,cy,sy,cz,sz = np.cos(x),np.sin(x),np.cos(y),np.sin(y),np.cos(z),np.sin(z)
    return np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]],np.float32) @ np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]],np.float32) @ np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]],np.float32)

def ortho6d(x):
    x=x.float(); a=F.normalize(x[:,:3],dim=1,eps=1e-6)
    b=F.normalize(x[:,3:]-(a*x[:,3:]).sum(1,keepdim=True)*a,dim=1,eps=1e-6)
    return torch.stack((a,b,torch.cross(a,b,dim=1)),dim=2)

def angles(r):
    sy=torch.sqrt(r[:,0,0]**2+r[:,1,0]**2)
    return torch.stack((torch.atan2(r[:,2,1],r[:,2,2]),torch.atan2(-r[:,2,0],sy),torch.atan2(r[:,1,0],r[:,0,0])),1)

class RepBlock(nn.Module):
    def __init__(self,ci,co,stride=1,groups=1):
        super().__init__()
        self.c3=nn.Sequential(nn.Conv2d(ci,co,3,stride,1,groups=groups,bias=False),nn.BatchNorm2d(co))
        self.c1=nn.Sequential(nn.Conv2d(ci,co,1,stride,groups=groups,bias=False),nn.BatchNorm2d(co))
        self.identity=nn.BatchNorm2d(ci) if ci==co and stride==1 else None
        self.act=nn.GELU()
    def forward(self,x):
        return self.act(self.c3(x)+self.c1(x)+(self.identity(x) if self.identity is not None else 0))

class ResCA(nn.Module):
    def __init__(self,c):
        super().__init__(); m=max(8,c//32)
        self.reduce=nn.Sequential(nn.Conv2d(c,m,1),nn.BatchNorm2d(m),nn.Hardswish())
        self.h=nn.Conv2d(m,c,1); self.w=nn.Conv2d(m,c,1)
    def forward(self,x):
        h,w=x.shape[2:]; z=self.reduce(torch.cat((x.mean(3,keepdim=True),x.mean(2,keepdim=True).transpose(2,3)),2))
        a,b=z.split((h,w),2)
        return x+x*self.h(a).sigmoid()*self.w(b.transpose(2,3)).sigmoid()

def projection(ci,co,pool=True):
    return nn.Sequential(nn.AvgPool2d(2) if pool else nn.Identity(),nn.Conv2d(ci,co,1,bias=False),nn.BatchNorm2d(co),nn.GELU())

class PaperHead(nn.Module):
    def __init__(self):
        super().__init__(); channels=[64,96,192,384,768]; depths=[1,2,4,14,1]; ci=3; index=0; stages=[]
        for co,n in zip(channels,depths):
            blocks=[]
            for j in range(n):
                g=2 if index>0 and index%2==0 and ci%2==0 else 1
                blocks.append(RepBlock(ci,co,2 if j==0 else 1,g)); ci=co; index+=1
            stages.append(nn.Sequential(*blocks))
        self.stages=nn.ModuleList(stages); self.ca1=ResCA(64); self.ca4=ResCA(384)
        self.p23=projection(96,192); self.p234=projection(384,384); self.reduce=projection(768,384,False)
        self.fc=nn.Linear(768,6)
        nn.init.normal_(self.fc.weight,std=0.001)
        with torch.no_grad(): self.fc.bias.copy_(torch.tensor([1.,0.,0.,0.,1.,0.]))
    def forward(self,x):
        x=self.ca1(self.stages[0](x)); f2=self.stages[1](x); f3=self.stages[2](f2); f4=self.stages[3](f3)
        f23=torch.cat((self.p23(f2),f3),1)
        fused=self.reduce(torch.cat((self.p234(f23),f4),1))
        x=self.stages[4](self.ca4(fused)).mean((2,3))
        return ortho6d(self.fc(x))

class ArchiveFaces(Dataset):
    def __init__(self,archive,training=False,limit=0):
        self.path=str(archive); self.training=training; self.z=None
        with zipfile.ZipFile(self.path) as z:
            names=set(z.namelist()); self.names=sorted(n for n in names if n.lower().endswith('.jpg') and n[:-4]+'.mat' in names and '/landmarks/' not in n)
        # Deterministic subset only for smoke testing; full run uses all samples.
        if limit: self.names=random.Random(42).sample(self.names,min(limit,len(self.names)))
    def __len__(self): return len(self.names)
    def raw(self,i):
        if self.z is None: self.z=zipfile.ZipFile(self.path)
        name=self.names[i]; m=loadmat(io.BytesIO(self.z.read(name[:-4]+'.mat')))
        a=np.asarray(m['Pose_Para']).reshape(-1)[:3].astype(np.float32)
        p=np.asarray(m['pt2d']); valid=np.isfinite(p).all(0); p=p[:,valid]
        lo=p.min(1); hi=p.max(1); delta=hi-lo
        box=(lo[0]-.1*delta[0],lo[1]-.1*delta[1],hi[0]+.1*delta[0],hi[1]+.1*delta[1])
        im=Image.open(io.BytesIO(self.z.read(name))).convert('RGB').crop(tuple(map(int,box))).resize((224,224))
        return im,a,name
    def __getitem__(self,i):
        im,a,_=self.raw(i)
        x=torch.from_numpy(np.asarray(im).copy()).permute(2,0,1).float()/255
        x=(x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
        if not np.isfinite(a).all(): raise ValueError('Invalid label')
        return x,torch.from_numpy(rotation(a)),torch.from_numpy(a)

def loss_fn(pred,target,weight):
    cos=((pred*target).sum((1,2))-1)/2
    geo=torch.acos(cos.clamp(-1+1e-6,1-1e-6)).mean()
    return geo+weight*torch.linalg.matrix_norm(pred-target).mean()

def atomic_save(obj,path):
    temp=path.with_suffix('.tmp'); torch.save(obj,temp); os.replace(temp,path)

def main():
    global ROOT,SOURCE
    p=argparse.ArgumentParser(); p.add_argument('--smoke',action='store_true'); p.add_argument('--resume',action='store_true'); p.add_argument('--epochs',type=int,default=200); p.add_argument('--batch',type=int,default=8); p.add_argument('--workers',type=int,default=2); p.add_argument('--weight',type=float,default=.1); p.add_argument('--source',default=str(SOURCE)); p.add_argument('--root',default=str(ROOT)); args=p.parse_args()
    ROOT=Path(args.root); SOURCE=Path(args.source)
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.set_num_threads(4)
    cpu_only=os.environ.get('YWA_PAPER_CPU')=='1'
    if not cpu_only and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; refusing an accidental CPU training run')
    device='cpu' if cpu_only else 'cuda'; out=ROOT/'runs'/('smoke' if args.smoke else 'head_paper_v1'); out.mkdir(parents=True,exist_ok=True)
    train=ArchiveFaces(SOURCE/'300W-LP.zip',True,64 if args.smoke else 0)
    val=ArchiveFaces(SOURCE/'AFLW2000-3D.zip',False,32 if args.smoke else 0)
    # AFLW is an external evaluation set, never used for model selection.
    dl=DataLoader(train,batch_size=args.batch,shuffle=True,num_workers=args.workers,pin_memory=True,persistent_workers=args.workers>0)
    vl=DataLoader(val,batch_size=args.batch,num_workers=args.workers,pin_memory=True,persistent_workers=args.workers>0)
    model=PaperHead().to(device); opt=torch.optim.Adam(model.parameters(),lr=.001); sched=torch.optim.lr_scheduler.StepLR(opt,50,.1); scaler=torch.amp.GradScaler('cuda',enabled=not cpu_only)
    config={**vars(args),'train_count':len(train),'external_test_count':len(val),'gpu':('CPU' if cpu_only else torch.cuda.get_device_name()),'parameters':sum(p.numel() for p in model.parameters()),'initialization':'random','crop':'landmark box expanded 20 percent total','architecture':'paper table channels and depths; documented approximation','source_dir':str(SOURCE)}
    (out/'config.json').write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding='utf-8'); print(json.dumps(config,ensure_ascii=False),flush=True)
    start=0; step=0
    if args.resume and (out/'last.pt').exists():
        ck=torch.load(out/'last.pt',weights_only=False,map_location=device); model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); sched.load_state_dict(ck['scheduler']); scaler.load_state_dict(ck['scaler']); start=ck['epoch']; step=ck['step']
    def save(epoch): atomic_save({'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'scaler':scaler.state_dict(),'epoch':epoch,'step':step,'config':config},out/'last.pt')
    begin=time.time()
    if (out/'STOP').exists(): print('Stopped before training',flush=True); return
    for epoch in range(start,1 if args.smoke else args.epochs):
        model.train(); total=0; count=0
        for batch,(x,r,a) in enumerate(dl):
            x=x.to(device,non_blocking=True); r=r.to(device,non_blocking=True); opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16,enabled=not cpu_only): pred=model(x)
            loss=loss_fn(pred.float(),r,args.weight)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10)
            if not torch.isfinite(norm):
                previous_scale=scaler.get_scale()
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    raise RuntimeError('Nonfinite gradient norm without AMP overflow')
                print(f'AMP gradient overflow: skipped batch {batch+1}; reduced loss scale',flush=True)
                if (out/'STOP').exists(): save(epoch); return
                continue
            scaler.step(opt)
            scaler.update()
            step+=1; count+=len(x); total+=loss.item()*len(x)
            if step%20==0 or batch==0:
                status={'state':'training','epoch':epoch+1,'batch':batch+1,'batches':len(dl),'step':step,'loss':loss.item(),'mean_loss':total/count,'gradient_norm':float(norm),'elapsed_seconds':time.time()-begin,'peak_gpu_mb':(0 if cpu_only else torch.cuda.max_memory_allocated()/2**20)}
                (out/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8'); print(json.dumps(status),flush=True)
            if step%250==0: save(epoch) # Resume repeats interrupted epoch, explicitly recorded.
            if (out/'STOP').exists(): save(epoch); print('Stopped after saving checkpoint',flush=True); return
        sched.step(); save(epoch+1)
        model.eval(); error=torch.zeros(3,device=device); n=0
        with torch.no_grad():
            for x,r,a in vl:
                with torch.autocast('cuda',dtype=torch.float16,enabled=not cpu_only): pred=model(x.to(device))
                target=a.to(device); valid=(target.abs()<=math.pi/2).all(1)
                diff=(angles(pred)-target).abs(); diff=torch.minimum(diff,2*math.pi-diff)
                error+=diff[valid].sum(0)*180/math.pi; n+=int(valid.sum())
        row={'epoch':epoch+1,'train_loss':total/count,'test_pitch_mae':float(error[0]/n),'test_yaw_mae':float(error[1]/n),'test_roll_mae':float(error[2]/n),'test_mae':float(error.mean()/n),'test_n':n}
        with (out/'metrics.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    (out/'status.json').write_text(json.dumps({'state':'completed','epochs':1 if args.smoke else args.epochs}),encoding='utf-8')

if __name__=='__main__': main()
