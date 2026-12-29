import {inference} from './browser.js';
import {sketchPad} from './sketch.js';
import {gallery} from './atlas.js';
import {compare} from './compare.js';
import {stage} from './view.js';
import {player} from './player.js';
import {install} from './controls.js';
import {dashboard} from './analysis.js';
import {$,all,live,choices,unpack,ask,tab,download,token} from './ui.js';

async function boot(){
  const packed=JSON.parse($('payload').textContent);
  $('payload').remove();
  const [db,stats,learn]=await Promise.all(['model','scores','training'].map(key=>unpack(packed[key])));
  const room=stage($('stage'),db),p=player(db,room);
  const examples=packed.menu;
  const cache=new Map();
  let current=examples[0],serial=0;
  const split=document.documentElement.hasAttribute('data-takes');
  const browserModel=split&&!live&&location.protocol.startsWith('http');
  const identifier=()=>current.id+'_'+p.get().info.method;
  if(split&&!live)$('allExperiments').hidden=false;
  if(browserModel){
    $('runtime').textContent='在线回放';
    inference(p.get,identifier,p.pause,p.seek);
  }
  document.body.classList.toggle('live',live);
  if(live)$('runtime').textContent='本机仿真';
  choices($('presets'),examples.map(e=>[e.id,e.title]));
  function busy(working){
    $('runNet').disabled=working;
    $('compare').disabled=working;$('makePiece').disabled=working;
    $('busy').hidden=!working;$('fresh').disabled=working;
    $('method').disabled=working;$('presets').disabled=working;
    $('download').disabled=working;$('rerun').disabled=working;$('swap').disabled=working;$('flipGoal').disabled=working;
  }
  function note(msg){$('notice').textContent=msg;$('notice').hidden=!msg;}
  function update(r,example,autoplay){
    current=example;
    const history=examples.map(e=>[e.id,e.title]);
    if(!current)history.unshift(['new','自定义 · #'+r.seed]);
    choices($('presets'),history,current?.id??'new');
    const options=live?(r.request.disturbance?db.trackMethods:r.request.mono?(r.request.occlusion?db.monoMethods:db.monoMethods.concat(db.limitMethods)):r.request.drawings?db.drawMethods:r.ramp?db.slopeMethods:r.guide?db.kitMethods:r.task==='pair'?db.pairMethods:db.methods):current.methods;
    const entries=options.map(k=>[k,db.labels[k]]);
    if(r.request.tag)entries.unshift(['new','本次训练 · '+db.labels[r.info.method]]);
    choices($('method'),entries,r.request.tag?'new':r.info.method);
    $('compare').hidden=options.length<2;
    $('rerun').hidden=!live;
    $('swap').hidden=!live||r.task!=='pair';
    $('flipGoal').hidden=!r.guide||r.request.missing||(!live&&!['kit0','kit0flip'].includes(example?.id));
    $('runNet').hidden=!(browserModel&&current&&r.model&&r.actions.length&&r.predictions?.length);
    p.load(r,current?(browserModel?'仿真记录':'本地记录'):'实时计算',autoplay);
    if(current&&browserModel&&location.hash!=='#'+current.id){
      window.history.replaceState(null,'','#'+current.id);
    }
  }
  async function read(id,m){
    const key=id+'_'+m;
    if(!cache.has(key)){
      const block=$('take_'+key);
      let content=packed[key]||block?.textContent;
      if(!content&&live){
        const response=await fetch('/record/'+encodeURIComponent(key),{headers:{'X-EVA':token}});
        if(response.ok)content=await response.blob();
      }
      if(!content&&split&&!live){
        if(!/^[a-zA-Z0-9_.-]+$/.test(key))throw new Error('样例名称无效。');
        content=await new Promise((resolve,reject)=>{
          const s=document.createElement('script');
          s.src='./takes/'+key+'.js';
          s.onload=()=>{const data=s.dataset.take;s.remove();resolve(data);};
          s.onerror=()=>{s.remove();reject(new Error('未能加载样例。请检查网络后重试。'));};
          document.head.append(s);
        });
      }
      if(!content)throw new Error('没有对应的记录，请刷新后再试。');
      cache.set(key,await unpack(content));
    }
    const item=cache.get(key);
    if(cache.size>8)cache.delete(cache.keys().next().value);
    return item;
  }
  async function replay(id,m,autoplay=false){
    const example=examples.find(t=>t.id===id);
    if(!example)return;
    m=m||example.methods[0];
    const ticket=++serial;
    busy(true);p.pause();note('');
    try{
      const item=await read(id,m);
      if(ticket===serial)update(item,example,autoplay);
    }catch(e){note(e.message);throw e;}
    finally{if(ticket===serial)busy(false);}
  }
  async function run(request,autoplay=true){
    if(!live)return;
    const ticket=++serial;
    busy(true);p.pause();note('');
    try{
      const r=await ask('/simulate',request);
      if(ticket===serial)update(r,null,autoplay);
      return r;
    }catch(e){
      note(e.message);$('method').value=p.get()?.request.tag?'new':p.get()?.info.method;
      return null;
    }finally{if(ticket===serial)busy(false);}
  }
  $('rerun').onclick=()=>run({...p.get().request});
  $('flipGoal').onclick=()=>{
    const r=p.get();
    if(live)return run({...r.request,flip:!r.request.flip});
    replay(r.request.flip?'kit0':'kit0flip',r.info.method,true);
  };
  $('swap').onclick=()=>{
    const current=p.get();
    run({...current.request,first:1-current.order[0]});
  };
  $('presets').onchange=e=>replay(e.target.value,null,true);
  $('method').onchange=e=>{
    if(live){
      const req={...p.get().request,method:e.target.value};
      delete req.tag;
      run(req);
    }else replay(current.id,e.target.value,true);
  };
  for(const b of all('[data-tab]'))b.onclick=()=>{
    p.pause();tab(b.dataset.tab);
    if(b.dataset.tab==='desk')room.draw();
  };
  $('download').onclick=()=>{
    const r=p.get();
    const json={...r,guide:r.guide?.match,packets:r.packets.map(({top,depth,placed,reader,original,classified,quality,rectified,checks,monitor,...rest})=>({...rest,monitor:monitor?{...monitor,pictures:undefined}:undefined,check_iou:checks?.map(item=>item.ratio)}))};
    download(`EVA-${r.seed}-${r.info.method}.json`,new Blob([JSON.stringify(json)],{type:'application/json'}));
  };
  install(db,p.get,run);
  sketchPad(db,examples,p.get,p.pause,run,replay);
  dashboard(db,stats,learn,k=>{tab('desk');replay('color'+k,'active',true);});
  await gallery(db,packed.atlas,examples,replay,run);
  if(browserModel){
    $('startHint').textContent='物理动作来自 MuJoCo 记录。含模型预测的样例可点「浏览器推理」，用当前设备重算六轴动作。';
    $('busy').textContent='正在载入该次仿真记录…';
  }
  const initial=examples.find(c=>c.id===location.hash.slice(1))||examples.find(c=>c.id==='sketch')||examples[0];
  await replay(initial.id);
  if(browserModel){
    const query=new URLSearchParams(location.search);
    const page=query.get('tab');
    if(['scores','train','atlas'].includes(page))tab(page);
    if(page==='scores'&&Array.from($('domain').options).some(x=>x.value===query.get('group'))){
      $('domain').value=query.get('group');$('domain').dispatchEvent(new Event('change'));
    }
  }
  const dual=compare(db,p.get,()=>current,read,p.pause);
  window.evaPick={dual,seek(t){p.pause();return p.seek(t);},replay,current:p.get,run,cam:room.cam,pause:p.pause,start:p.begin,examples};
  $('boot').hidden=true;
}
boot().catch(err=>{
  console.error(err);
  $('boot').textContent='实验室未载入。请使用启用 WebGL 2 的新版 Edge 或 Chrome。'+err.message;
});
