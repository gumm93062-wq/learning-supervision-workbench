// @vitest-environment jsdom
import {act} from 'react';
import {createRoot} from 'react-dom/client';
import {it,expect,vi} from 'vitest';
import {PaperDatasets} from './PaperDatasets';
vi.mock('../api/paperTraining',()=>({paperApi:{get:vi.fn().mockResolvedValue({source:'E:/学习监督数据集',runs:[],datasets:[{name:'300W-LP.zip',samples:122450,role:'train',available:true},{name:'BK-1.zip',samples:7097,role:'pending_preprocessing',available:true}]})},paperCatalog:{samples:vi.fn().mockResolvedValue({total:1,offset:0,items:[{index:0,name:'face.jpg',label:{pitch:1,yaw:2,roll:3,landmarks:68}}]}),image:()=>'/image.jpg'}}));
it('shows head-pose datasets on home, opens labels and navigates to training',async()=>{
 (globalThis as typeof globalThis & {IS_REACT_ACT_ENVIRONMENT?:boolean}).IS_REACT_ACT_ENVIRONMENT=true;
 const host=document.createElement('div');document.body.append(host);const root=createRoot(host);const train=vi.fn();
 await act(async()=>root.render(<PaperDatasets onTrain={train}/>));
 expect(host.textContent).toContain('122,450');expect(host.textContent).toContain('待裁剪与坐标转换');
 await act(async()=>Array.from(host.querySelectorAll('button')).find(b=>b.textContent==='训练头部姿态')?.click());expect(train).toHaveBeenCalledOnce();
 await act(async()=>Array.from(host.querySelectorAll('button')).find(b=>b.textContent==='浏览样本与标签')?.click());
 expect(host.textContent).toContain('Pitch 1.0°');expect(host.textContent).toContain('68 个关键点');
 await act(async()=>root.unmount());host.remove();
});
