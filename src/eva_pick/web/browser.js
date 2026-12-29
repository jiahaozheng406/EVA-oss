import {$,fmt,deg,unpack,table} from './ui.js';
import {bytes} from './view.js';
import {contributors} from './decision.js';

let enginePromise;
const models=new Map();
function runtime(){
  if(enginePromise)return enginePromise;
  enginePromise=new Promise((resolve,reject)=>{
    const s=document.createElement('script');
    s.src='./runtime/ort.wasm.min.js';
    s.onload=()=>{
      const ort=globalThis.ort;
      if(!ort){reject(new Error('推理引擎未初始化。'));return;}
      ort.env.wasm.wasmPaths=new URL('runtime/',document.baseURI).href;
      ort.env.wasm.numThreads=1;
      ort.env.wasm.proxy=false;
      resolve(ort);
    };
    s.onerror=()=>reject(new Error('推理引擎载入失败，请检查网络。'));
    document.head.append(s);
  });
  enginePromise.catch(()=>{enginePromise=null;});
  return enginePromise;
}
async function session(model){
  if(!/^(r1|r2)\/(act_fk|bc|act)_31$/.test(model))throw new Error('未知模型版本。');
  if(models.has(model))return models.get(model);
  const ort=await runtime();
  const blob=await fetch('./models/'+model.replace('/','-')+'.onnx');
  if(!blob.ok)throw new Error('模型文件暂不可用。');
  const env=await ort.InferenceSession.create(new Uint8Array(await blob.arrayBuffer()),{executionProviders:['wasm'],graphOptimizationLevel:'all'});
  models.set(model,env);
  return env;
}
function tensors(inputs,axis,shift){
  const out={};
  for(const [k,v] of Object.entries(inputs)){
    const arr=bytes(v.bytes);
    const values=v.dtype==='int64'?new BigInt64Array(arr.buffer,arr.byteOffset,arr.byteLength/8):new Float32Array(arr.buffer,arr.byteOffset,arr.byteLength/4);
    if(k==='joints')values[axis]+=shift*Math.PI/180;
    out[k]=new globalThis.ort.Tensor(v.dtype,values,v.shape);
  }
  return out;
}
export async function compute(clip,key,axis=0,shift=0,inputs){
  if(!inputs){
    const response=await fetch('./vectors/'+key+'.bin');
    if(!response.ok)throw new Error('样例的观测数据载入失败。');
    inputs=await unpack(await response.blob());
  }
  if(inputs.model!==clip.model||inputs.observations.length!==clip.predictions.length)throw new Error('模型或观测版本不一致。');
  const net=await session(inputs.model);
  const predictions=[];
  let peak=0;
  let gate=0;
  const start=performance.now();
  // Phase is part of the captured input. Reference outputs are used only
  // for comparison, after inference. Never feed reference actions to ORT.
  for(const [i,obs] of inputs.observations.entries()){
    const feeds=tensors(obs,axis,shift);
    const outputs=await net.run(feeds);
    const result=outputs.actions.data;
    const [step,expected]=clip.predictions[i];
    if(result.length!==expected.length*7)throw new Error('动作块长度与样例不一致。');
    const chunk=expected.map((row,h)=>{
      const v=Array.from(result.slice(h*7,h*7+7));
      if(!v.every(Number.isFinite))throw new Error('模型输出异常。');
      for(let j=0;j<6;j++)peak=Math.max(peak,Math.abs(v[j]-row[j]));
      gate=Math.max(gate,Math.abs(v[6]-row[6]));
      return v;
    });
    predictions.push([step,chunk]);
  }
  const time=performance.now()-start;
  const out={info:clip.info,predictions};
  const actions=clip.actions.map((_,k)=>{
    const votes=contributors(out,k);
    if(!votes.length)throw new Error('缺少预测片段。');
    return Array.from({length:7},(_,j)=>votes.reduce((s,x)=>s+x.weight*x.values[j],0));
  });
  return {peak,gate,time,inputs,actions};
}
export function inference(current,identifier,pause,seek){
  const modal=$('proofModal'),btn=$('runNet'),go=$('inferGo'),note=$('inferState');
  let state=null,run=0;
  const slider=$('encoderShift');
  slider.oninput=()=>$('offsetLabel').textContent=fmt(+slider.value,2)+'°';
  const rowLabels=['J1','J2','J3','J4','J5','J6'];
  const draw=(record,k,result,base)=>{
    const items=record.actions.map((a,i)=>{
      const vals=result.actions[i],normal=base.actions[i];
      const d=Math.max(...rowLabels.map((_,j)=>Math.abs(deg(vals[j]-normal[j]))));
      return ['<button type="button" data-probe="'+i+'">'+String(i+1).padStart(2,'0')+'</button>',...vals.slice(0,6).map(v=>fmt(deg(v),3)),fmt(vals[6],4),fmt(d,4)];
    });
    $('netRows').innerHTML=table(['动作',...rowLabels,'开阀概率','最大变化 / °'],items);
    $('netRows').querySelectorAll('button').forEach(b=>b.onclick=()=>{
      modal.close();
      seek(record.times[+b.dataset.probe]);
    });
    $('inferFoot').textContent='下表显示动作块融合后的六轴预测（°），不含后续逆解替换、限幅或接触修正。点序号可回到同一步的物理回放。';
    $('inferModel').textContent=record.model+'  /  '+k;
    $('netSummary').hidden=false;
    $('numPred').textContent=result.actions.length+' 步';
    $('maxErr').textContent=fmt(deg(base.peak),5)+'°';
    $('netClock').textContent=fmt(result.time,1)+' ms';
  };
  async function perform(zero){
    if(!state)return;
    const id=++run, s=state;
    const shift=+slider.value,axis=+$('inferAxis').value;
    go.disabled=true;
    note.textContent=zero?'正在载入 ONNX 模型并逐步计算…':'正在改变编码器输入并重新计算…';
    try{
      const result=await compute(s.record,s.key,axis,shift,s.base?.inputs);
      if(id!==run)return;
      if(zero)s.base=result;
      draw(s.record,s.key,result,s.base);
      const ok=s.base.peak<=.00002&&s.base.gate<=.00002;
      note.textContent=ok?(shift?'已对每一步的 J'+(1+axis)+' 编码器读数施加 '+fmt(shift,2)+'° 偏移。最大变化相对无偏移的本次推理计算。':'计算完成。全部原始动作块与本机参考结果在容差内一致。'):'浏览器结果与参考预测超出容差，请保留原始回放作对照。';
      note.className=ok?'ok':'warn';
    }catch(err){
      note.textContent='浏览器推理失败。'+err.message;
      note.className='warn';
    }finally{if(id===run)go.disabled=!s.base;}
  }
  btn.onclick=()=>{
    pause();state={key:identifier(),record:current()};
    $('netSummary').hidden=true;
    $('inferModel').textContent=state.record.model;
    slider.value='0';slider.oninput();note.className='';
    modal.showModal();modal.scrollTop=0;
    perform(true);
  };
  go.onclick=()=>perform(false);
  modal.addEventListener('close',()=>{if(!modal.open){run++;state=null;}});
}
