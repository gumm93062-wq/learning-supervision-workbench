import {useEffect,useState} from 'react';
import {paperApi,paperCatalog,paperEnvironment,type PaperEnvironment,type PaperOverview} from '../../api/paperTraining';
import '../paper-workbench.css';
const ACTIVE=['queued','checking','waiting_environment','smoke','training','stopping'];
const names:Record<string,string>={queued:'排队中',checking:'检查GPU环境',waiting_environment:'等待GPU依赖 · 尚未训练',smoke:'小批量验证',training:'正在训练',failed:'任务失败',interrupted:'服务中断',stopped:'已停止',completed:'已完成'};
const number=(value:unknown,digits=2)=>typeof value==='number'&&Number.isFinite(value)?value.toFixed(digits):'—';
export function PaperTrainingPanel(){
 const [environment,setEnvironment]=useState<PaperEnvironment>();
 useEffect(()=>{let live=true;const check=()=>paperEnvironment().then(v=>{if(live)setEnvironment(v);}).catch(()=>{});void check();const id=setInterval(()=>void check(),30000);return()=>{live=false;clearInterval(id);};},[]);
 const [data,setData]=useState<PaperOverview>();const [error,setError]=useState('');const [busy,setBusy]=useState(false);const [epochs,setEpochs]=useState(200);const [batch,setBatch]=useState(8);
 const refresh=async()=>{try{setData(await paperApi.get());}catch(e){setError(String(e));}};
 useEffect(()=>{void refresh();const id=setInterval(()=>void refresh(),3000);return()=>clearInterval(id);},[]);
 async function act(fn:()=>Promise<unknown>){setBusy(true);setError('');try{await fn();await refresh();}catch(e){setError(String(e));}finally{setBusy(false);}}
 const active=data?.runs.some(r=>ACTIVE.includes(r.state));
 const ready=data?.datasets.some(d=>d.role==='train'&&d.available!==false)&&data?.datasets.some(d=>d.role==='external_test'&&d.available!==false);
 return <section className="paper-section" style={{margin:20}} aria-label="论文头姿训练">
 <header className="paper-heading"><div><span className="paper-eyebrow">PAPER REPRODUCTION / HEAD POSE</span><h2>头部姿态训练</h2><p>何飞论文第3章 · 6D旋转表示 + 多层特征融合 + RES-CA</p></div><span className="paper-status">本机受管实验</span></header>
 <div className="paper-stats"><div><small>训练样本</small><strong>{data?.datasets.find(d=>d.role==='train')?.samples.toLocaleString()||'—'}</strong></div><div><small>独立测试样本（筛选前）</small><strong>{data?.datasets.find(d=>d.role==='external_test')?.samples.toLocaleString()||'—'}</strong></div><div><small>输入 / 参数量</small><strong>224² / 19.25M</strong></div><div><small>优化器 / 初始学习率</small><strong>Adam / 0.001</strong></div></div>
 <p className="paper-note">当前流程只训练头部姿态，无需视线数据。300W-LP训练，AFLW2000独立测试；BIWI待裁剪与坐标转换。每50轮学习率乘0.1，每250步保存检查点。</p>
 <div className="paper-config"><label>训练轮数<input type="number" min={1} max={200} value={epochs} disabled={!!active} onChange={e=>setEpochs(Number(e.target.value))}/></label><label>批量大小<input type="number" min={1} max={16} value={batch} disabled={!!active} onChange={e=>setBatch(Number(e.target.value))}/></label><button className="button primary" disabled={busy||active||!ready||!Number.isInteger(epochs)||epochs<1||epochs>200||!Number.isInteger(batch)||batch<1||batch>16} onClick={()=>void act(()=>paperApi.start(epochs,batch))}>开始头姿训练</button><button className="button" disabled={busy||active} onClick={()=>void act(paperApi.import)}>刷新数据索引</button></div>
 <p className="paper-note">实际训练环境：{environment ? `${environment.device||'环境不可用'} · PyTorch ${environment.torch_version||'未就绪'} · ${environment.cuda?'CUDA可用':'CUDA尚不可用，尚不能进行GPU训练'}`:'检测中…'}</p>
 {error&&<p role="alert" className="paper-error">{error}</p>}
 <details><summary>复现配置与已知差异</summary><p className="paper-note">依据论文结构表实现，随机初始化；标注关键点裁剪替代YOLOX检测框，损失权重设为0.1，batch 8与混合精度用于6GB显存适配。论文未给全的参数均为补充设定，不能视为作者原始实现。中途恢复会重新遍历被中断的epoch；测试集不用于挑选最佳权重。</p></details>
 {!data?.runs.length&&<p className="paper-note">还没有论文训练任务。提交后先检查GPU环境，再用小样本验证，最后开始全量训练。</p>}
 {data?.runs.map(r=>{const p=r.progress||{};const metrics=r.metrics||[];const latest=metrics[metrics.length-1];const percent=r.state==='completed'?100:Math.max(0,Math.min(100,((Number(p.epoch||1)-1)+Number(p.batch||0)/Math.max(1,Number(p.batches||1)))/r.epochs*100));const values=metrics.map(m=>m.train_loss).filter(Number.isFinite);const max=Math.max(...values,0.001);
 return <article className="paper-run" key={r.id}><header className="paper-heading"><div><h3>{names[r.state]||r.state}</h3><small>实验 {r.id.slice(0,8)} · {r.epochs}轮 · batch {r.batch}</small></div><span className={'paper-status '+(r.state==='waiting_environment'?'wait':'')}>{r.state==='training'?percent.toFixed(2)+'%':names[r.state]||r.state}</span></header>
 {r.state==='waiting_environment'&&<p className="paper-note">尚未更新模型权重。CUDA版PyTorch就绪后会自动进入小批量验证；最长等待2小时，也可随时停止。缺少视线数据不会阻碍头姿训练。</p>}
 {r.error&&<p className="paper-error" role="alert">{r.error}</p>}
 <div className="paper-stats"><div><small>轮次 / 步数</small><strong>{p.epoch||'—'} / {p.step||'—'}</strong></div><div><small>训练损失</small><strong>{number(p.loss,4)}</strong></div><div><small>测试平均角误差</small><strong>{latest?number(latest.test_mae)+'°':'尚无结果'}</strong></div><div><small>峰值显存</small><strong>{typeof p.peak_gpu_mb==='number'?number(p.peak_gpu_mb,0)+' MB':'—'}</strong></div></div>
 {(Number(p.step)>0 || r.state==='completed')&&<progress aria-label="训练完成比例" value={percent} max={100}/>}
 <div className="paper-toolbar">{ACTIVE.includes(r.state)?<button className="button" disabled={busy} onClick={()=>void act(()=>paperApi.stop(r.id))}>保存并停止</button>:r.state!=='completed'&&<button className="button primary" disabled={busy||active} onClick={()=>void act(()=>paperApi.resume(r.id))}>{r.checkpoint?'从检查点恢复':'重新检查并启动'}</button>}{r.checkpoint?<a className="button" href={paperApi.checkpoint(r.id)}>下载最新权重</a>:<span className="paper-note">尚无检查点</span>}{metrics.length>0&&<a className="button" href={paperCatalog.metrics(r.id)}>导出训练指标</a>}</div>
 {metrics.length>0&&<details open><summary>训练曲线与独立测试记录</summary>{values.length>1&&<svg className="paper-chart" viewBox="0 0 600 130" role="img" aria-label="每轮平均训练损失，左至右为轮次"><polyline fill="none" stroke="#23786a" strokeWidth="2.5" points={values.map((v,i)=>[15+i/(values.length-1)*570,115-v/max*100].join(',')).join(' ')}/></svg>}<div style={{overflowX:'auto'}}><table><thead><tr><th>Epoch</th><th>训练Loss</th><th>Pitch MAE</th><th>Yaw MAE</th><th>Roll MAE</th><th>平均MAE</th><th>测试数</th></tr></thead><tbody>{metrics.slice(-10).map((m,i)=><tr key={i}><td>{m.epoch}</td><td>{number(m.train_loss,4)}</td><td>{number(m.test_pitch_mae)}°</td><td>{number(m.test_yaw_mae)}°</td><td>{number(m.test_roll_mae)}°</td><td>{number(m.test_mae)}°</td><td>{m.test_n}</td></tr>)}</tbody></table></div></details>}
 <details><summary>运行日志与环境诊断</summary><pre>{r.environment_message||r.logs||'等待第一条日志'}</pre></details>
 </article>;})}
 </section>;
}
