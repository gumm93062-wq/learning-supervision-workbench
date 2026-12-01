import { apiUrl } from './client';
export interface PaperMetric { epoch:number;train_loss:number;test_mae:number;test_pitch_mae:number;test_yaw_mae:number;test_roll_mae:number;test_n:number; }
export interface PaperRun { id:string; state:string; epochs:number; batch:number; error:string|null; environment_message?:string; logs:string; checkpoint:boolean; progress:Record<string,number|string>; metrics?:PaperMetric[]; config?:Record<string,unknown>; }
export interface PaperDataset {name:string;samples:number;role:string;bytes?:number;path?:string;available?:boolean;audit?:{state?:string;checked?:number;total?:number;invalid_count?:number;scope?:string;error?:string}}
export interface PaperOverview { source:string; datasets:PaperDataset[]; runs:PaperRun[]; }
export interface PaperSamples {total:number;offset:number;items:{index:number;name:string;label:{pitch?:number;yaw?:number;roll?:number;landmarks?:number;format?:string;rotation_matrix?:number[][]};error?:string}[]}
export interface PaperEnvironment {cuda:boolean;torch_version?:string;device?:string;cuda_runtime?:string;error?:string}
export const paperEnvironment=()=>call<PaperEnvironment>('/environment');
async function call<T>(path:string,body?:object):Promise<T> {
  const r=await fetch(apiUrl('/api/paper-training'+path),body ? {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)} : undefined);
  const value=await r.json(); if(!r.ok) throw new Error(value.detail || value.error?.message || `HTTP ${r.status}`); return value;
}
export const paperApi={upload:async(name:string,file:File)=>{const r=await fetch(apiUrl("/api/paper-training/uploads/"+encodeURIComponent(name)),{method:"PUT",body:file});if(!r.ok)throw new Error((await r.json()).detail||"上传失败");},get:()=>call<PaperOverview>(''),import:()=>call('/import',{}),start:(epochs:number,batch:number)=>call('/runs',{epochs,batch}),stop:(id:string)=>call(`/runs/${id}/stop`,{}),resume:(id:string)=>call(`/runs/${id}/resume`,{}),checkpoint:(id:string)=>apiUrl(`/api/paper-training/runs/${id}/checkpoint`)};
export const paperCatalog={samples:(name:string,offset=0)=>call<PaperSamples>(`/samples/${encodeURIComponent(name)}?offset=${offset}&limit=8`),image:(name:string,index:number)=>apiUrl(`/api/paper-training/samples/${encodeURIComponent(name)}/${index}/image`),validate:(name:string)=>call(`/datasets/${encodeURIComponent(name)}/validate`,{}),metrics:(id:string)=>apiUrl(`/api/paper-training/runs/${id}/metrics`)};
