import {$,all,selectRGB,metric,table,fmt,deg,col,duo,stepNames,stepLabels,nameSet,strategy} from './ui.js';

import {decisions} from './decision.js';

const titleFor=(r,i)=>r.request.mono?(i?'右件':'左件'):duo[i]+'色';
const shades=['#146ba8','#087d76','#bd6824','#8156be','#af4970','#23604c'];
const stageColors=['#f0d269','#b7fcf6','#fbd5fa'];
const num=x=>Number(x).toFixed(2);
const tOr=(list,t)=>Math.max(0,list.findLastIndex(v=>v<=t+1e-7));
function image(el,url){
  el.hidden=!url;
  if(url)el.src=url;
  else el.removeAttribute('src');
  el.parentElement.disabled=!url;
}
function contactOverlay(p){
  if(!p?.px)return '';
  let html='<polygon points="'+p.px.map(x=>x.join(',')).join(' ')+'" fill="#eeffff20" stroke="#f2ffff" stroke-width="1.5" stroke-dasharray="5 5"/>';
  for(const [i,[x,y]] of p.px.entries()){
    const hue=p.margins[i]<0?'#ff8167':stageColors[i];
    html+=`<circle cx="${x}" cy="${y}" r="${p.radius}" fill="none" stroke="${hue}" stroke-width="3"/><circle cx="${x}" cy="${y}" r="3" fill="${hue}"/>`;
  }
  const [x,y]=p.centroid;
  html+=`<path d="M${x-5} ${y} h10 M${x} ${y-5} v10" fill="none" stroke="#fff" stroke-width="2"/>`;
  for(const [u,v] of p.calibration?.points||[])html+=`<circle cx="${u}" cy="${v}" r="9" fill="none" stroke="#fff" stroke-width="1.7"/>`;
  return html;
}

function graph(canvas,rows,k,c,at){
  const w=canvas.width,h=canvas.height;
  const ctx=canvas.getContext('2d');
  ctx.clearRect(0,0,w,h);
  const data=rows.map(x=>x[k]);
  const lo=Math.min(...data),hi=Math.max(...data),d=hi-lo||1;
  const x=i=>i/(data.length-1)*(w-4)+2;
  const y=i=>h-8-(data[i]-lo)/d*(h-16);
  ctx.beginPath();
  for(let i=0;i<rows.length;i+=1)ctx.lineTo(x(i),y(i));
  ctx.strokeStyle=c;ctx.lineWidth=3;ctx.lineJoin='round';ctx.stroke();
  ctx.lineTo(w,h);ctx.lineTo(0,h);ctx.closePath();
  ctx.fillStyle=c+'12';ctx.fill();
  ctx.beginPath();ctx.moveTo(x(at),0);ctx.lineTo(x(at),h);
  ctx.strokeStyle='#28475670';ctx.lineWidth=2;ctx.stroke();
  ctx.beginPath();ctx.arc(x(at),y(at),6,0,Math.PI*2);ctx.fillStyle=c;ctx.fill();
}

export function player(db,stage){
  let run,frameTimes=[],stops=[],pictures=[],duration=0,now=0,start=0;
  let play=false,tau=false,layer='top',lastView='',lastRow=-1,ticket=null;
  let labels=[],photo='auto';
  const charts=shades.map((c,j)=>{
    const box=document.createElement('div');box.style.setProperty('--ink',c);
    box.innerHTML=`<b>J${j+1}</b><span></span><canvas width="320" height="108"></canvas>`;$('joints').append(box);
    return box;
  });
  const loads=stageColors.map((c,i)=>{
    const box=document.createElement('div');
    box.innerHTML=`S${i+1}<em></em><i></i>`;
    $('loads').append(box);return box;
  });

  function joint(i,row){
    for(const [k,el] of charts.entries()){
      const idx=(tau?27:1)+k;
      const value=tau?fmt(row[idx],2):fmt(deg(row[idx]),1)+'°';
      el.querySelector('span').textContent=value;
      graph(el.querySelector('canvas'),run.frames,idx,shades[k],i);
    }
    for(const [k,el] of loads.entries()){
      const n=row[24+k],limit=run.info.rating_n;
      const pct=Math.max(0,Math.min(n/limit*100,100));
      el.style.setProperty('--value',pct+'%');
      el.style.setProperty('--shade',n>limit?'#d0733a':'#139e90');
      el.querySelector('em').textContent=fmt(n)+' N';
      el.title='单杯设定载荷上限 '+fmt(limit)+' N';
    }
  }
  function showPacket(t){
    const j=photo==='auto'?tOr(run.packets.map(p=>p.time),t):+photo;
    const p=run.packets[j];
    if(!p)return;
    const hit=photo!=='auto'||t>=pictures[j],placed=p.placed&&(photo!=='auto'||t>=(run.packets[j+1]?.time??duration)-.002);
    const guide=layer==='guide'&&!!run.guide;
    const useInitial=!guide&&photo==='auto'&&p.original&&t<run.times[8*j];
    const touched=p.measured&&(photo!=='auto'||t>=p.touch);
    const tag=[j,hit,!!placed,layer,!!useInitial,!!touched].join('.');
    if(tag===lastView)return;
    lastView=tag;
    $('maskBtn').hidden=!p.classified;$('qualityBtn').hidden=!p.quality;
    if(!p.quality&&layer==='quality'){layer='top';selectRGB('[data-layer]','layer',layer);}
    if(!p.classified&&layer==='classified'){layer='top';selectRGB('[data-layer]','layer',layer);}
    $('rectBtn').hidden=!p.rectified;
    if(!p.rectified&&layer==='rectified'){layer='top';selectRGB('[data-layer]','layer',layer);}
    $('guideBtn').hidden=!run.guide;
    if(!run.guide&&layer==='guide'){layer='top';selectRGB('[data-layer]','layer',layer);}
    const raw=guide?run.guide.image:useInitial?p.original:p[layer];
    $('viewTitle').textContent=guide?'目标投影':layer==='rectified'?'表面校平':layer==='quality'?'吸附评分':'取物视角';
    image($('rgb'),raw);image($('bottom'),hit?p.reader:null);image($('after'),placed?p.placed:null);
    const overlay=layer==='rectified'?{...p,px:p.rect_px,radius:p.rect_radius,centroid:p.rect_centroid}:layer==='quality'?{px:p.rank_px,radius:p.rank_radius,margins:p.margins,centroid:[192,192]}:p;
    $('showWatch').hidden=!run.packets[0]?.monitor;
    $('showCheck').hidden=!run.request.mono||!run.packets.some(q=>q.checks?.length);
    $('cups').innerHTML=useInitial||guide?'':contactOverlay(overlay);
    if(guide&&run.guide.match){
      const m=run.guide.match;
      for(const [i,k] of m.order.entries()){
        const [x,y]=m.centers[k];
        const bg=run.request.mono?'#123849':['#1264ad','#087766'][i];
        $('cups').innerHTML+='<circle cx="'+x+'" cy="'+y+'" r="20" fill="'+bg+'" stroke="#f6f9ff" stroke-width="2"/><text x="'+x+'" y="'+(y+7)+'" font-size="21" fill="white" font-family="Microsoft YaHei" text-anchor="middle">'+(run.request.mono?(i?'右':'左'):duo[i])+'</text>';
      }
    }
    $('cameraTitle').textContent=run.task==='pair'?`第 ${j+1} 件 · ${titleFor(run,p.color)}`:'视觉输入';
    if(touched&&!guide&&layer!=='quality'){
      for(const [idx,[x,y]] of (layer==='rectified'?p.rect_measured:p.measured).entries()){
        const col=p.measuredMargins[idx]<0?'#ff5e41':'#173742';
        $('cups').innerHTML+='<circle cx="'+x+'" cy="'+y+'" r="'+overlay.radius+'" fill="none" stroke="'+col+'" stroke-width="2.7" stroke-dasharray="5 3"/>';
      }
    }
    let text='';
    if(useInitial)text=p.monitor?'预接近时复测台面，等待选择定位帧。':'首帧采样中，等待台面稳定。';
    else if(p.rel)text=`偏移 (${fmt(p.rel[0],1)}, ${fmt(p.rel[1],1)}) mm · 吸头转角 ${fmt(p.roll,1)}°<br>计划边距 ${fmt(Math.min(...p.margins),1)} mm`;
    else text='未得到可安全执行的三点吸附方案。';
    if(touched&&layer!=='quality')text+=' · 触点偏差 '+fmt(p.contactDelta,1)+' mm';
    if(hit&&p.reader&&p.target){
      const color=run.task==='pair'?duo[p.color]:col[run.info.route];
      text+=run.request.mono&&p.checks?'<br>在手轮廓重叠 '+fmt(100*p.checks.at(-1).ratio,1)+'%':`<br>${color}色 · 目标朝向 ${fmt(p.target[2],1)}°`;
    }
    if(layer==='quality')text+=' · 越亮越适合吸附';
    if(run.ramp)text+='<br>估算坡度 '+fmt(run.info.estimated_slope,2)+'° · 吸取时 J5 '+fmt(run.info.j5_pick,2)+'°';
    if(guide){
      const m=run.guide.match;
      text=m?m.order.map((k,i)=>titleFor(run,i)+' → '+(k?'右':'左')+'侧　轮廓重叠 '+fmt(m.overlap[i][k]*100,1)+'%').join('<br>'):'匹配未通过，未发出取物指令。';
      $('cameraTitle').textContent='目标相机';
    }
    $('contactText').innerHTML=text;
    $('contactText').title=`候选可行吸点 ${p.valid??0} 组。S1–S3 为三个吸盘的等效负载。`;
  }

  function seek(t){
    if(!run)return;
    now=Math.min(Math.max(t,0),duration);
    const i=tOr(frameTimes,now),a=run.frames[i],b=run.frames[Math.min(i+1,frameTimes.length-1)];
    const u=Math.min(1,Math.max(0,(now-a[0])/(b[0]-a[0]||1)));
    const p=stage.pose(i,u,now);
    $('point').textContent='TCP  '+p.map(v=>fmt(v*1000,1)).join('  ')+' mm';
    $('clock').textContent=num(now)+' / '+num(duration)+' s';
    $('seek').value=now;
    const phase=run.phases[tOr(stops,now)][1];
    const part=tOr(run.packets.map(v=>v.time),now);
    $('phase').textContent=(run.task==='pair'?'第 '+(part+1)+' 件 · ':'')+(stepLabels[phase]||phase);
    const at=tOr(run.times,now);
    for(const [k,b] of Array.from($('steps').children).entries())b.classList.toggle('active',k===at%8&&run.times.length>0);
    labels.forEach((el,k)=>el.classList.toggle('active',k===at));
    if(i!==lastRow){joint(i,a);lastRow=i;}
    showPacket(now);
    return p;
  }
  function tick(stamp){
    if(!play)return;
    const delta=Math.max(0,Math.min((stamp-start)/1000,.16));start=stamp;
    seek(now+delta*Number($('speed').value));
    if(now>=duration)pause();
    if(play)ticket=requestAnimationFrame(tick);
  }
  function pause(){
    play=false;cancelAnimationFrame(ticket);
    $('toggle').textContent=now>=duration?'↺':'▶';$('toggle').setAttribute('aria-label',now>=duration?'重新播放':'播放');
  }
  function begin(){
    if(play)return;
    if(now>=duration)seek(0);
    play=true;start=performance.now();
    $('toggle').textContent='Ⅱ';$('toggle').setAttribute('aria-label','暂停');
    ticket=requestAnimationFrame(tick);
  }

  function record(r,origin){
    const info=r.info,isPair=r.task==='pair';
    $('category').textContent='EVA / 01　'+db.tasks[r.task]+'　·　'+db.noise[r.noise];
    $('heading').textContent=nameSet(db,r);
    const first=r.items[0];
    $('brief').textContent=isPair?`无标记双件，${duo[r.order[0]]}色优先。第一件归位后再次拍照，选取另一件。`:
      `${fmt(first.width,1)} × ${fmt(first.length,1)} × ${fmt(first.height,1)} mm　·　${fmt(first.mass,0)} g　·　${fmt(first.pressure,1)} kPa　·　`+
      ({desk:'按目标朝向收纳',puzzle:'匹配拼片位置与方向',sort:'翻看底色后选择落点',reject:'确认能否覆盖三只吸盘'}[r.task]||'');
    if(first.kind.startsWith('ycb'))$('brief').textContent='食品包装归位 · '+duo[r.order[0]]+'色优先 · '+r.items.map(k=>Math.round(k.mass)+' g').join(' / ')+' · YCB 标称尺寸与质量，简化外形。';
    if(r.ramp){
      $('category').textContent='EVA / 01　斜面取物　·　'+db.noise[r.noise];
      $('brief').textContent='托盘 '+fmt(info.slope,1)+'°　·　法向方位 '+fmt(info.azimuth,1)+'°　·　依据 RGB-D 测量调整手腕，再水平放置。';
    }
    if(r.request.fixture){
      $('category').textContent='EVA / 01　固定姿态　·　尺寸 '+fmt(first.scale*100,0)+'%';
    }
    if(r.guide){
      $('category').textContent='EVA / 01　看图归位　·　'+db.noise[r.noise];
      $('brief').textContent=(r.request.missing?'少一个轮廓。':r.request.flip?'目标位置已对调。':'两个轮廓面积相同。')+'机械臂根据目标图摆放，落下后复拍两件物体。';
    }
    if(r.request.drawings){
      $('category').textContent='EVA / 01　自绘拼片　·　'+db.noise[r.noise];
      $('brief').textContent='目标转角　蓝 '+fmt(r.request.turns[0],1)+'°　青 '+fmt(r.request.turns[1],1)+'°　·　' + (r.request.missing?'目标图不完整':r.request.flip?'已对调目标位置':'由相机匹配无色轮廓');
    }
    if(r.request.mono){
      $('category').textContent='EVA / 01　同色配对　·　'+db.noise[r.noise];
      const cond=r.request.occlusion==='both'?'两台下视相机均缺少一半深度':r.request.occlusion?'主视角缺少一半深度':'下视深度正常';
      $('brief').textContent=(info.n?'先取起始画面中的'+titleFor(r,r.order[0])+'　·　':'')+cond;
    }
    if(r.request.disturbance){
      $('category').textContent='EVA / 01　动态归位　·　'+db.noise[r.noise];
      const when={early:'起步前受力',late:'预接近途中受力',static:'静止对照'}[r.request.disturbance];
      $('brief').textContent=when+'　·　'+(info.monitor?'首件定位采用 '+['初始画面','早期观测','起步前画面','预接近后画面'][info.refresh]:'预检查未通过');
    }
    $('badge').textContent=db.labels[info.method];
    $('viewportSeed').textContent='#'+r.seed;
    $('sourceTag').textContent=origin;
    $('methodInfo').textContent=strategy(r);
    $('weights').textContent=r.model?`${r.model} · ${info.physical_calls+(info.monitor||0)} 次策略推理`+(info.adapter_calls?' · '+info.adapter_calls+' 次补偿':''):'';
    const reject=(r.request.drawings||r.task==='reject')&&!info.n&&info.state==='no_seal';
    $('result').textContent=reject?'安全拒抓':info.state==='heading'&&!info.n?'方向点未匹配':db.states[info.state]||info.state;
    $('result').classList.toggle('bad',!info.success&&!reject);
    $('metrics').innerHTML=metric(isPair?'最大偏差':'落点偏差',fmt(info.placement_mm),'mm')+
        metric(isPair?'最大角差':'方向偏差',fmt(info.angle_deg),'°')+metric('仿真时长',fmt(info.seconds),'s');
    let msg=isPair?'两件均需归位。圆罐不计朝向，第一件二次位移需 ≤1 mm。':'位置 ≤6 mm、角度 ≤5°，并通过读色、吸附和稳定性检查。';
    if(r.guide&&info.final_overlap!=null)msg='放置后两件中较低的轮廓重叠率为 '+fmt(100*info.final_overlap,1)+'%，通过要求为 80%。';
    if(r.guide&&r.request.missing&&!info.n&&info.state==='template'){
      msg='目标图中只有一个轮廓。系统已停止，未发送抓取指令。';
      $('result').textContent='停止取放';$('result').classList.remove('bad');
    }else if(reject)msg='没有三个可同时密封的接触点，未发送取物动作。';
    else if(r.request.drawings&&!info.n&&info.state==='unmatched'){
      msg='目标图不能唯一确定两件物体的对应关系，系统未下发动作。';
      $('result').textContent='配对不确定';$('result').classList.remove('bad');
    }
    else if(!info.success)msg=`${info.where<0?'观察阶段':stepNames[info.where%8]+'阶段'}停止。未达到完整任务成功条件。`;
    if(info.state==='bottom_shape')msg='在手深度与预计轮廓不一致。仿真停在复核位，保持吸附，未执行放置。';
    if(info.method==='mono_no_check')msg+=' 本次对照关闭了在手核验。';
    $('judge').textContent=msg;
    $('traceJoint').disabled=!info.n;
    $('calls').textContent=`${info.n} 步 · ${info.physical_calls} 次模型调用`;
    $('logic').textContent=info.method==='wrist'?'前五轴采用几何逆解，仅 J6 来自相同的 ACT 模型，阀门按阶段切换。该对照不调用旧版多视角分类器。':r.model?'下表为模型输出的 J1 至 J6 关键姿态及开阀概率。点击动作定位到该帧。曲线显示闭环执行结果，最后数毫米由共用接触控制完成。':
      '下表为几何控制器求得的关键姿态和阀门开关值。点击动作查看执行情况。';
    if(['dial_wrist','mono_wrist'].includes(info.method))$('logic').textContent='仅第六轴使用联合训练 ACT 的预测，其他五轴使用几何逆解，阀门按阶段切换。';
    if(['dial_trim','mono','mono_once','mono_no_check'].includes(info.method))$('logic').textContent='ACT 预测六轴与阀门。用模型输出计算末端误差并做一次阻尼雅可比修正，每轴不超过 2.5°。下表为下发值，导出同时保留原始预测。';
    if(info.method.startsWith('axis_')){
      $('logic').textContent='保持六轴 ACT 模型和负载阈值不变，仅把一次末端修正改为逐轴限幅。'+(info.method==='axis_carry'?'在手角度补偿为 '+fmt(info.carry_deg,2)+'°，通过调整目标姿态进入后四步预测。':'未启用在手补偿。');
    }
    if(info.monitor){
      $('calls').textContent=info.n+' 步 · '+(info.physical_calls+1)+' 次模型调用（含预接近）';
      $('logic').textContent='预接近姿态和四次相机观测可在「查看复测与改道」中核对。表中列出随后执行的六轴 ACT 指令和开阀概率。关节修正量限制在 2.5° 以内。';
    }
    if(r.ramp&&r.model)$('logic').textContent='ACT 预测六轴姿态和开阀概率。姿态补偿网络只修正接近、吸取与提升三步。下表为实际下发的关键姿态，导出数据中另存基准预测。';
    if(info.method==='only6'||info.method.startsWith('omit'))$('logic').textContent='关节消融实验。下表为替换之后实际下发的关键姿态。只改动标注的关节通道，其他关节与开阀仍由模型预测。';
    const rows=r.actions.map((a,k)=>[
      `<button data-seek="${k}">${isPair?(k<8?'01 · ':'02 · '):''}${stepNames[k%8]}</button>`,
      fmt(r.times[k],3),...a.slice(0,6).map(x=>fmt(deg(x),2)),fmt(a[6],4)]);
    $('commands').innerHTML=rows.length?table(['动作','时间 / s','J1 / °','J2 / °','J3 / °','J4 / °','J5 / °','J6 / °',r.model&&!['wrist','dial_wrist','mono_wrist'].includes(info.method)?'开阀概率':'开阀'],rows):'';
    labels=all('#commands tbody tr');
    for(const x of all('[data-seek]'))x.onclick=()=>{pause();seek(r.times[+x.dataset.seek]);$('scene').scrollIntoView({block:'center'});};
    const text=[];
    if(r.final)for(const [j,v] of r.final.entries())text.push(`第 ${j+1} 件　位置偏差 ${fmt(v.placement_mm)} mm　${v.angle_deg==null?'旋转对称，不计角差':'方向偏差 '+fmt(v.angle_deg)+'°'}`);
    if(r.ramp&&info.estimated_slope!=null){
      text.push('视觉估算坡度 '+fmt(info.estimated_slope)+'°，表面法向误差 '+fmt(info.normal_error,3)+'°，厚度估计误差 '+fmt(info.thickness_error,3)+' mm。');
      if(info.j5_pick!=null)text.push('吸取时 J5 指令 '+fmt(info.j5_pick)+'°，吸盘朝向与估计法向夹角 '+fmt(info.normal_alignment,3)+'°。');
      if(info.adapter_calls)text.push('ACT 及姿态网络分别调用 '+info.physical_calls+' 次和 '+info.adapter_calls+' 次。');
    }
    if(info.monitor)text.push('正式接近前增加 '+fmt(info.overhead,3)+' 秒仿真观察和预接近。额外一次 ACT 推理单独计数。');
    if(r.request.mono&&info.delta0!=null)text.push('基于图像估计左件转 '+fmt(info.delta0,2)+'°，右件转 '+fmt(info.delta1,2)+'°。'+(info.extra_views?'在手核验中增加了 '+info.extra_views+' 次视角切换。':''));
    else if(info.delta0!=null)text.push('图像配准估计蓝片转 '+fmt(info.delta0,2)+'°，青片转 '+fmt(info.delta1,2)+'°。对旋转对称图案可能存在多个等价角度。');
    if(['dial_trim','mono','mono_once','mono_no_check'].includes(info.method)&&info.n)text.push('单轴最大修正量 '+fmt(info.max_refine,3)+'°。');
    if(info.goal_error!=null)text.push('双件目标定位最大偏差 '+fmt(info.goal_error,3)+' mm。'+(info.final_overlap!=null?'放置复核中较低的轮廓重叠率为 '+fmt(100*info.final_overlap,1)+'%。':''));
    if(info.proof_shift!=null)text.push('首次试提中的吸盘水平漂移 '+fmt(info.proof_shift,3)+' mm。'+(info.bias_steps?'额外关节补偿峰值 '+fmt(info.bias_nm,3)+' N·m。':''));
    if(info.gap_mm!=null)text.push('视觉估算间距 '+fmt(info.gap_mm)+' mm。'+(info.cleared?'直提阶段用时 '+fmt(info.straight_s,3)+' s，吸盘水平漂移最大 '+fmt(info.lateral_mm,3)+' mm。':'本次未插入直提段。'));
    if(info.first_shift_mm!=null)text.push(`第二次搬运期间，第一件的水平位移 ${fmt(info.first_shift_mm,3)} mm。`);
    if(isPair)text.push(r.items.map((k,i)=>(r.request.mono?'拼片 '+(i?'B':'A'):(db.kinds[k.kind]||db.extra[k.kind])[0])+' '+fmt(k.width,1)+' × '+fmt(k.length,1)+' × '+fmt(k.height,1)+' mm · '+fmt(k.mass,0)+' g').join('　/　'));
    if(info.vision_source)text.push('定位使用了'+({rgb:'原始颜色',net:'像素分类网络',region:'方向点区域的联合判别',adaptive:'自适应颜色阈值',unresolved:'未通过检查的观测，未执行取物'})[info.vision_source]+'。');
    if(info.delayed)text.push('检测到物体滑动，已延迟取物。');
    if(info.calibrated)text.push(`使用台面参考点完成 ${info.calibrated} 次相机校正。`);
    if(info.refit)text.push(`借助底图修正落点，平移量 ${fmt(info.refit_mm)} mm，角度估计 ${fmt(info.refit_deg)}°。`);
    text.push('三个吸盘共用真空回路，单杯设定载荷 '+fmt(info.rating_n)+' N。位置误差按仿真最终位姿计算。');
    $('extraInfo').innerHTML=text.map(s=>'<p>'+s+'</p>').join('');
  }

  for(const b of all('[data-photo]'))b.onclick=()=>{
    photo=b.dataset.photo;selectRGB('[data-photo]','photo',photo);lastView='';showPacket(now);
  };
  function load(r,origin,autoplay){
    photo='auto';selectRGB('[data-photo]','photo',photo);$('snapHistory').hidden=r.packets.length<2;
    const log=r.packets.filter(p=>!!p.rel).map((p,i)=>[r.task==='pair'?titleFor(r,p.color):'单件',fmt(p.center[0]),fmt(p.center[1]),fmt(p.yaw,1),fmt(p.topMM),p.valid||'—',fmt(p.rel[0],1),fmt(p.rel[1],1),fmt(p.roll,1),fmt(Math.min(...p.margins))]);
    $('packetDetails').hidden=!log.length;
    $('graspLog').innerHTML=table(['物体','中心 X / mm','中心 Y / mm',r.request.drawings?'参考方向 / °':'朝向 / °','表面 Z / mm','可行组合','偏移 X / mm','偏移 Y / mm','转角 / °','边距 / mm'],log);
    pause();run=r;stage.reset(r);
    frameTimes=r.frames.map(x=>x[0]);stops=r.phases.map(x=>x[0]);
    pictures=r.packets.map((v,i)=>r.events.filter(v=>v.kind==='scan_result')[i]?.t??(v.read?r.info.seconds:Infinity));
    lastView='';lastRow=-1;duration=frameTimes.at(-1);$('seek').max=duration;
    record(r,origin);
    $('steps').replaceChildren(...stepNames.map((t,i)=>{
      const btn=document.createElement('button');btn.textContent=t;btn.disabled=i>=r.times.length;
      btn.onclick=()=>{
        const j=now>=(r.packets[1]?.time??Infinity)?1:0;
        pause();seek(r.times[i+8*j]??r.times[i]);
      };
      return btn;
    }));
    seek(0);pause();
    if(autoplay)begin();
  }
  $('toggle').onclick=()=>play?pause():begin();
  $('seek').oninput=e=>{pause();seek(+e.target.value);};
  $('track').onchange=e=>stage.trace(e.target.checked);
  $('graphSwitch').onclick=()=>{
    tau=!tau;lastRow=-1;
    $('graphTitle').textContent=tau?'驱动力矩 (N·m)':'仿真关节角度 (°)';
    $('graphSwitch').textContent=tau?'查看角度':'查看力矩';
    seek(now);
  };
  for(const b of all('[data-view]'))b.onclick=()=>{selectRGB('[data-view]','view',b.dataset.view);stage.cam(b.dataset.view);};
  for(const b of all('[data-layer]'))b.onclick=()=>{layer=b.dataset.layer;selectRGB('[data-layer]','layer',layer);showPacket(now);};
  for(const b of all('[data-img]'))b.onclick=()=>{
    pause();const id=b.dataset.img;
    $('imageTitle').textContent={top:layer==='top'?'俯视 RGB 与三点吸附':layer==='depth'?'深度与三点吸附':layer==='quality'?'网络吸附评分 · 物体坐标':layer==='guide'?'目标图与配对结果':layer==='rectified'?'斜面校平图与吸点':'像素分类与三点吸附',reader:'下方相机',placed:'放置复核'}[id];
    const img=b.querySelector('img').cloneNode();img.removeAttribute('id');$('magnified').replaceChildren(img);
    if(id==='top'){const circles=$('cups').cloneNode(true);circles.removeAttribute('id');$('magnified').append(circles);}
    $('imageCaption').textContent=id==='top'&&layer==='rectified'?'根据当前 RGB-D 图拟合物体上表面，再重投影到平面坐标系。图中的三个圆为吸盘落点。':id==='top'&&layer==='guide'?'粉色轮廓来自摆放区的相机，圆标用于显示配对结果。模型输入不含圆标。':id==='top'&&layer==='quality'?'亮色区域的预测密封条件更好。图像已按物体朝向旋正，三只圆圈为网络选点。':id==='top'?'实线为计划唇口，虚线为接触时的关节反馈投影。十字是轮廓质心，黄色条带不可密封。':'本次仿真实际采集的相机图像。';
    $('focusImage').showModal();
  };
  $('showWatch').onclick=()=>{
    pause();
    const monitor=run.packets[0].monitor,r=run.info;
    const grid=$('monGrid');grid.replaceChildren();
    const titles=['起始画面','移动检查','起步前','预接近后'];
    for(const [k,img] of monitor.pictures.entries()){
      const cell=document.createElement('figure');
      cell.className=monitor.used===k?'current':'';
      cell.innerHTML='<img alt="第 '+(k+1)+' 次观测" src="'+img+'"><figcaption><b>'+titles[k]+'</b><span>'+fmt(monitor.times[k],3)+' s</span></figcaption>';
      grid.append(cell);
    }
    const mm=v=>v<0?'无法分离两件':fmt(v,2)+' mm';
    $('monStep').textContent='起步前最大质心位移 '+mm(r.early_mm)+'，预接近完成后相对上次定位帧的最大位移 '+mm(r.late_mm)+'。两个轮廓中较低的交并比为 '+fmt(100*r.late_iou,1)+'%。';
    const rows=[['首帧 ACT 预测',monitor.raw],['修正后目标',monitor.q],['预接近指令',monitor.command]];
    if(run.actions.length)rows.push(['正式接近指令',run.actions[0]]);
    $('monCommand').innerHTML=table(['关节角 / °','J1','J2','J3','J4','J5','J6'],rows.map(([label,q])=>[label,...q.slice(0,6).map(x=>fmt(deg(x),3))]));
    $('monNotice').textContent='首件使用「'+titles[monitor.used]+'」定位。'+(run.actions.length?'重新计算的接近指令与首帧修正目标最大相差 '+fmt(Math.max(...monitor.q.map((v,k)=>Math.abs(deg(v-run.actions[0][k])))),2)+'°。':'新画面未通过取物前检查。');
    $('monitorView').showModal();
  };
  $('showCheck').onclick=()=>{
    pause();
    const legs=$('viewLegs');legs.replaceChildren();
    for(const [j,p] of run.packets.entries()){
      if(!p.checks)continue;
      const segment=document.createElement('section');
      segment.innerHTML='<h3>第 '+(j+1)+' 件　·　'+titleFor(run,p.color)+'</h3>';
      const group=document.createElement('div');
      for(const [i,k] of p.checks.entries()){
        const panel=document.createElement('figure');
        panel.innerHTML='<img alt="底面深度匹配" src="'+k.overlay+'"><figcaption>'+(i?'另一视角':'主视角')+'　<b class="'+(k.ratio<.84?'warn':'ok')+'">'+fmt(k.ratio*100,1)+'%</b></figcaption>';
        group.append(panel);
      }
      segment.append(group);
      legs.append(segment);
    }
    $('verifyOutcome').textContent=run.info.method==='mono_no_check'?'该次为关闭核验的对照，重叠率仅作记录。':run.info.state==='bottom_shape'?'未通过核验。仿真停在在手复核阶段。':run.info.success?'两件均通过核验并完成放置。':'本次未完成两件取放，具体原因可在运行台查看。';
    $('verifyView').showModal();
  };
  decisions(()=>run,pause,seek,()=>now);
  return {load,seek,begin,pause,get:()=>run};
}
