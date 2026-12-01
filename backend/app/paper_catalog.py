"""Read-only archive access and bounded previews for paper datasets."""
import io, json, threading, time, zipfile
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.io import loadmat
from fastapi import HTTPException

ARCHIVES = {'300W-LP.zip','AFLW2000-3D.zip','BK-1.zip','BK-2.zip'}
_audit_lock=threading.Lock()
_audits=set()

def archive_path(source,name):
    if name not in ARCHIVES: raise HTTPException(400,'Unsupported paper archive')
    path=(source/name).resolve()
    if not path.is_relative_to(source.resolve()) or not path.is_file(): raise HTTPException(404,'Archive unavailable')
    return path

@lru_cache(maxsize=8)
def _members(path,size,mtime):
    with zipfile.ZipFile(path) as z:
        names=set(z.namelist())
        return tuple(sorted(n for n in names if (n.endswith('.jpg') and n[:-4]+'.mat' in names) or (n.endswith('_rgb.png') and n.replace('_rgb.png','_pose.txt') in names)))

def members(path):
    stat=path.stat();return _members(str(path),stat.st_size,stat.st_mtime_ns)

def label(z,name):
    label_name=name[:-4]+'.mat' if name.endswith('.jpg') else name.replace('_rgb.png','_pose.txt')
    if z.getinfo(label_name).file_size>10*1024*1024: raise ValueError('Label exceeds 10 MB preview limit')
    if name.endswith('.jpg'):
        m=loadmat(io.BytesIO(z.read(name[:-4]+'.mat')))
        angles=np.asarray(m['Pose_Para']).reshape(-1)[:3]
        points=np.asarray(m['pt2d'])
        if len(angles)!=3 or not np.isfinite(angles).all() or points.shape[0]!=2 or not np.isfinite(points).all(): raise ValueError('Invalid pose label')
        return {'pitch':float(np.degrees(angles[0])),'yaw':float(np.degrees(angles[1])),'roll':float(np.degrees(angles[2])),'landmarks':int(points.shape[1]),'format':'Pose_Para (radians → degrees)'},points
    matrix=np.loadtxt(io.BytesIO(z.read(name.replace('_rgb.png','_pose.txt'))))
    if matrix.shape[0]<3 or matrix.shape[1]!=3 or not np.isfinite(matrix).all(): raise ValueError('Invalid BIWI pose')
    return {'rotation_matrix':matrix[:3].tolist(),'format':'BIWI原始旋转矩阵，尚未统一坐标系'},None

def samples(source,name,offset,limit):
    path=archive_path(source,name); items=members(path); result=[]
    with zipfile.ZipFile(path) as z:
        for index in range(offset,min(offset+limit,len(items))):
            try: data,_=label(z,items[index]); result.append({'index':index,'name':items[index],'label':data,'error':None})
            except Exception as exc: result.append({'index':index,'name':items[index],'label':{},'error':str(exc)})
    return {'archive':name,'total':len(items),'offset':offset,'items':result}

def thumbnail(source,name,index):
    path=archive_path(source,name); items=members(path)
    if index<0 or index>=len(items): raise HTTPException(404,'Sample not found')
    with zipfile.ZipFile(path) as z:
        member=items[index]
        if z.getinfo(member).file_size>30*1024*1024: raise HTTPException(413,'Sample too large')
        im=Image.open(io.BytesIO(z.read(member))).convert('RGB'); _,points=label(z,member)
        if points is not None:
            draw=ImageDraw.Draw(im)
            for x,y in points.T: draw.ellipse((x-2,y-2,x+2,y+2),fill='#22d3ee')
        im.thumbnail((400,300)); output=io.BytesIO();im.save(output,format='JPEG',quality=85);return output.getvalue()

def audit(store,source,name):
    path=archive_path(source,name); key=str(path)
    report_path=store.root/('audit-'+name+'.json')
    with _audit_lock:
        if key in _audits: raise HTTPException(409,'Validation already running')
        _audits.add(key)
    def work():
        row={'state':'running','checked':0,'total':0,'invalid_count':0,'invalid_examples':[],'scope':'全部姿态标签；不等同于全部图片像素校验','source_bytes':path.stat().st_size,'source_mtime_ns':path.stat().st_mtime_ns}
        try:
            names=members(path);row['total']=len(names);store.write(report_path,row)
            with zipfile.ZipFile(path) as z:
                for i,n in enumerate(names):
                    try: label(z,n)
                    except Exception as exc:
                        row['invalid_count']+=1
                        if len(row['invalid_examples'])<20: row['invalid_examples'].append({'name':n,'error':str(exc)})
                    row['checked']=i+1
                    if (i+1)%5000==0:store.write(report_path,row)
            row['state']='completed';row['finished_at']=time.time();store.write(report_path,row)
        except Exception as exc:row['state']='failed';row['error']=str(exc);store.write(report_path,row)
        finally:
            with _audit_lock:_audits.discard(key)
    threading.Thread(target=work,daemon=True).start()
    return {'state':'running'}
