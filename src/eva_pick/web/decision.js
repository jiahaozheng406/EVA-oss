import {$,choices,fmt,deg,table,stepNames} from './ui.js';

const feature = x=>fmt(deg(x),3);
export function contributors(run,k){
  const entries=[];
  for(const [j,future] of run.predictions||[]){
    const offset=k-j;
    if(Math.floor(k/4)!==Math.floor(j/4)||offset<0||offset>=future.length)continue;
    entries.push({j,offset,values:future[offset]});
  }
  const latest=run.info.method==='act_first';
  const raw=entries.map((_,i)=>latest?+(i===entries.length-1):Math.exp(-.01*i));
  const total=raw.reduce((x,y)=>x+y,0);
  entries.forEach((v,i)=>v.weight=raw[i]/total);
  return entries;
}

function source(run,k,i,delta){
  const m=run.info.method;
  if(!run.model)return '几何逆解';
  if(m==='wrist'||m==='dial_wrist'||m==='mono_wrist')return i===5?'ACT':'几何逆解';
  if(m==='only6'&&i!==5||m==='omit'+(i+1))return '示范均值';
  if(run.ramp&&k<3){
    if(m==='hold5'&&i===4)return 'ACT';
    return 'ACT + 斜面补偿';
  }
  if((m.startsWith('axis_')||m.startsWith('track')||['dial_trim','mono','mono_once','mono_no_check'].includes(m))&&Math.abs(delta)>.0000002)return 'ACT + 末端修正';
  return run.model.split('/').at(-1).startsWith('bc_')?'单步克隆':'ACT';
}

export function decisions(active,pause,seek,clock){
  const box=$('jTrace'),selector=$('jStep');
  let r;
  function draw(){
    const k=+selector.value;
    $('jBack').disabled=k===0;$('jNext').disabled=k+1>=r.times.length;
    seek(r.times[k]);
    const end=(r.times[k+1]??r.frames.at(-1)[0]);
    const frame=r.frames[r.frames.findLastIndex(f=>f[0]<=end+.00001)];
    const items=contributors(r,k);
    const estimate=items.length?Array.from({length:6},(_,i)=>items.reduce((s,d)=>s+d.values[i]*d.weight,0)):null;
    const model=r.model?(r.base_actions?.[k]??estimate):null;
    $('jWhen').textContent='指令 '+fmt(r.times[k],3)+' s　·　段末采样 '+fmt(frame[0],3)+' s';
    const rows=[];
    for(let i=0;i<6;i++){
      const action=r.actions[k][i],diff=model?action-model[i]:0;
      const kinematics=source(r,k,i,diff);
      rows.push(['J'+(i+1),kinematics,model?feature(model[i]):'—',feature(action),model?feature(diff):'—',feature(frame[1+i])]);
    }
    $('jControls').innerHTML=table(['轴','下发来源','模型预测 / °','实际下发 / °','下发减预测 / °','段末反馈 / °'],rows);
    $('jControls').querySelectorAll('tbody tr').forEach((tr,i)=>{
      if(model&&Math.abs(model[i]-r.actions[k][i])>.0000175)tr.classList.add('changed');
    });
    const gate=r.actions[k][6];
    const switched=r.info.method==='wrist'||r.info.method==='dial_wrist'||r.info.method==='mono_wrist';
    const sensor=!r.model||switched?'按阶段开关':('网络开阀概率 '+fmt(gate,4));
    $('jCommand').textContent=(gate>.5?'开阀':'闭阀')+'　'+sensor;
    $('jProposals').hidden=!items.length;
    if(items.length){
      const arr=items.map(x=>[(x.j+1)+' · '+stepNames[x.j%8],x.offset+1,fmt(100*x.weight,2)+'%',...x.values.slice(0,6).map(feature)]);
      $('jInputs').innerHTML=table(['推理起点','块内第几步','权重','J1','J2','J3','J4','J5','J6'],arr);
      $('jExplain').textContent=(r.model.includes('/bc_')?'当前策略只预测一步。':'当前动作使用 '+items.filter(x=>x.weight>0).length+' 个预测值。复核前后的预测分开计算，每轮重新开始。')+'角度单位为度。';
    }
  }
  selector.onchange=draw;
  $('jBack').onclick=()=>{selector.value=+selector.value-1;draw();};
  $('jNext').onclick=()=>{selector.value=+selector.value+1;draw();};
  $('traceJoint').onclick=()=>{
    pause();r=active();if(!r.times.length)return;
    const i=Math.max(0,r.times.findLastIndex(t=>t<=clock()+1e-6));
    choices(selector,r.times.map((_,k)=>[k,String(k+1).padStart(2,'0')+' · '+(r.task==='pair'?'第 '+(1+Math.floor(k/8))+' 件 · ':'')+stepNames[k%8]]),i);
    $('jLabel').textContent=r.model||'无学习模型';
    draw();box.showModal();box.scrollTop=0;
  };
}
