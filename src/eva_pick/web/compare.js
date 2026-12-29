import {stage} from './view.js';
import {$,choices,fmt,stepLabels,stepNames,live,ask} from './ui.js';

// Same simulated clock in both panes. Never stretch a shorter, failed attempt.
function timeIndex(list,t,get) {
  let lo=0,hi=list.length;
  while(lo<hi){
    const mid=(lo+hi)>>1;
    if(get(list[mid])<=t+1e-7)lo=mid+1;
    else hi=mid;
  }
  return Math.max(0,lo-1);
}
const ends=r=>r.frames.at(-1)[0];
const first=a=>a[0];
const phase=(r,t)=>stepLabels[r.phases[timeIndex(r.phases,t,first)][1]]||'执行中';
function pairFor(r,keys){
  const m=r.info.method;
  const ref={
    axis_carry:'mono',axis_box:'axis_carry',
    track:r.request.disturbance==='early'?'track_stale':'track_early',track_early:'track',track_stale:'track',
    mono:r.request.occlusion?'mono_once':'mono_color',mono_once:'mono',mono_wrist:'mono',mono_act:'mono',mono_no_check:'mono',mono_rule:'mono',mono_bc:'mono',mono_color:'mono',
    dial_trim:'dial_fixed',dial:'dial_fixed',dial_fixed:'dial_trim',dial_mask:'dial',dial_center:'dial_trim',dial_rule:'dial_trim',dial_wrist:'dial_trim',
    slope_stack:'slope',slope:'hold5',slope_grip:'hold5',center_act:'grasp_act',fine:'trim',clear:'mix',trim:'mix',outline:'area',outline_rule:'outline',
    wrist:'act_fk',mix_bc:'mix',active:'legacy',mix:'active',grasp_act:'center_act',
    act_fk:'wrist',rescue:'act_fk',net:'act_fk'
  };
  return [ref[m],'mix','legacy','active','rule_active','outline','act_fk',...keys].find(x=>keys.includes(x));
}
function labels(db,r){
  const ok=r.info.success||(!r.info.n&&(r.info.state==='no_seal'||r.info.state==='template'||r.info.state==='unmatched'));
  const final=r.info.state==='heading'&&!r.info.n?'方向点未匹配':db.states[r.info.state]||r.info.state;
  const txt=ok&&!r.info.success?'已停止 · '+final:final;
  const peak=r.info.placement_mm;
  const route=peak==null?'无完整落点':(r.task==='pair'?'最大偏差 ':'落点偏差 ')+fmt(peak)+' mm';
  return {ok,txt,route};
}
export function compare(db,current,menu,read,pause){
  const box=$('ab'),rail=$('syncRail'),pick=$('challenger');
  let rooms,records=[],elapsed=0,limit=0,prev=0,frame=null,seq=0,ref=null;
  const done=()=>{
    if(frame!==null)cancelAnimationFrame(frame);
    frame=null;
    $('syncPlay').textContent=elapsed>=limit?'重新播放':'同步播放';
  };
  function seek(t){
    elapsed=Math.min(Math.max(t,0),limit);rail.value=elapsed;
    $('syncTime').textContent=fmt(elapsed)+' / '+fmt(limit)+' s';
    const actual=[];
    for(const [j,r] of records.entries()){
      const k=timeIndex(r.frames,elapsed,first),a=r.frames[k],b=r.frames[Math.min(k+1,r.frames.length-1)];
      const w=Math.min(1,Math.max(0,(elapsed-a[0])/(b[0]-a[0]||1)));
      const p=rooms[j].pose(k,w,elapsed);
      const atEnd=elapsed>=ends(r);
      $('syncStep'+j).textContent=(atEnd?'已结束':phase(r,elapsed))+'　'+fmt(Math.min(ends(r),elapsed))+' s';
      $('syncPoint'+j).textContent='TCP　'+p.map(n=>fmt(1000*n,1)).join('　')+' mm';
      actual.push(p);
    }
    return actual;
  }
  const step=t=>{
    const d=prev?Math.min(.16,(t-prev)/1000):0;
    prev=t;seek(elapsed+d*Number($('syncSpeed').value));
    if(elapsed>=limit){done();return;}
    frame=requestAnimationFrame(step);
  };
  const play=()=>{
    if(elapsed>=limit)seek(0);
    prev=0;$('syncPlay').textContent='暂停';
    frame=requestAnimationFrame(step);
  };
  function camera(){
    for(const room of rooms||[])room.cam($('syncCam').value);
  }
  function set(r,j){
    rooms[j].reset(r);
    const n=labels(db,r);
    $('syncName'+j).textContent=(r.request.tag?'本次训练 · ':'')+db.labels[r.info.method];
    $('syncStatus'+j).textContent=n.txt;
    $('syncStatus'+j).classList.toggle('warn',!n.ok);
    $('syncMeta'+j).textContent=n.route+'　·　'+r.info.n+' 步　·　'+fmt(ends(r))+' s';
  }
  function actionDifference(a,b){
    let at=-1;
    for(let j=0;j<Math.min(a.actions.length,b.actions.length);j++){
      if(a.actions[j].some((n,k)=>k<6&&Math.abs(n-b.actions[j][k])>0.00002)){at=j;break;}
    }
    if(at!==-1)return '首个关节指令差异出现在第 '+(at+1)+' 步「'+stepNames[at%8]+'」。';
    return '共有步骤的关节指令一致。请留意伺服反馈、接触与保护动作的差异。';
  }
  async function refresh(){
    done();
    const id=++seq,method=pick.value;
    $('syncLoading').hidden=false;$('syncLoading').textContent='正在加载同一场景…';
    $('syncBody').hidden=true;pick.disabled=true;
    try{
      const sample=menu();
      let other;
      if(!live||sample?.methods.includes(method))other=await read(sample.id,method);
      else{
        const req={...ref.request,method};
        delete req.tag;
        other=await ask('/simulate',req);
      }
      if(id!==seq||!box.open)return;
      if(ref.seed!==other.seed||ref.info.feed!==other.info.feed)throw new Error('两次初始图像不一致，不能作为同场对照。');
      if(ref.info.prefix_sha&&ref.info.prefix_sha!==other.info.prefix_sha&&!ref.request.tag)throw new Error('预接近动作或复测图像有差异，不能配对。');
      $('syncBody').hidden=false;
      if(!rooms)rooms=[$('syncView0'),$('syncView1')].map(h=>stage(h,db));
      records=[ref,other];records.forEach(set);camera();limit=Math.max(...records.map(ends));
      rail.max=limit;seek(0);done();
      $('syncNote').textContent='场景 #'+ref.seed+(ref.info.prefix_sha&&ref.info.prefix_sha===other.info.prefix_sha?'　·　已核对四次台面深度图与预接近命令一致。':'　·　已核对初始图像一致。')+actionDifference(...records);
      $('syncLoading').hidden=true;
    }catch(err){
      if(id===seq)$('syncLoading').textContent=err.message;
    }finally{if(id===seq)pick.disabled=false;}
  }
  function open(){
    pause();ref=current();
    const available=live?(ref.request.disturbance?db.trackMethods:ref.request.mono?(ref.request.occlusion?db.monoMethods:db.monoMethods.concat(db.limitMethods)):ref.request.drawings?db.drawMethods:ref.ramp?db.slopeMethods:ref.guide?db.kitMethods:ref.task==='pair'?db.pairMethods:db.methods):menu().methods;
    const others=available.filter(k=>ref.request.tag||k!==ref.info.method);
    if(!others.length)return;
    choices(pick,others.map(k=>[k,db.labels[k]]),pairFor(ref,others));
    box.showModal();
    return refresh();
  }
  pick.onchange=refresh;
  rail.oninput=()=>{done();seek(+rail.value);done();};
  $('syncPlay').onclick=()=>frame===null?play():done();
  $('syncCam').onchange=camera;
  $('compare').onclick=open;
  box.addEventListener('close',()=>{seq++;done();records=[];ref=null;});
  return {open,seek(t){done();return seek(t);},records:()=>records};
}
