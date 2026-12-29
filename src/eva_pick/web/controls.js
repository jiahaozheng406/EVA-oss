import {$,all,live,choices,ask,tab,fmt} from './ui.js';

const idMap={'mix':'act_fk','mix_bc':'bc','mix_act':'act','mix_open':'act_fk','bc':'bc','bc_active':'bc','act':'act'};
export function install(db,get,simulate){
  const opts=(arr)=>arr.map(m=>[m,db.labels[m]]);
  const kindName=k=>(db.kinds[k]||db.extra[k])[0];
  const ramp=()=>$('task').value==='ramp';
  const kit=()=>$('task').value==='kit';
  const dual=()=>kit()||$('task').value==='pair';
  choices($('kitList'),db.kits.map((v,i)=>[i,v.map(kindName).join(' + ')]));
  const auto=()=>$('task').value==='auto'?db.kinds[$('kind').value][1]:$('task').value;
  choices($('duoKind'),db.pairs.map((v,i)=>[i,v.map(kindName).join(' + ')]));
  choices($('gap'),[['','随场景生成'],...db.gaps.map(v=>[v,v+' mm'])]);
  function gapToggle(){
    $('gapLabel').hidden=kit()||!dual()||+$('duoKind').value<db.normalPairs||$('noise').value!=='normal';
  }
  $('noise').onchange=gapToggle;
  const defaults=[[-215,-172,20],[-227,168,-36]];
  const box=[[[ -258,-174],[-205,-135],[-45,45]],[[-258,-174],[135,205],[-55,55]]];
  ['sourceFields','goalFields'].forEach((id,j)=>{
    $(id).innerHTML=defaults[j].map((v,i)=>`<label>${j?'落点':'起点'} ${['X','Y','朝向'][i]}<input type="number" step="any" min="${box[j][i][0]}" max="${box[j][i][1]}" required value="${v}"></label>`).join('');
  });
  function fields(){
    const q=dual(),manual=$('manual').checked;
    $('poseArea').hidden=!manual;
    $('goalFields').hidden=auto()==='sort';
    $('customPose').hidden=q||ramp();
    $('slopeOptions').hidden=!ramp();
    for(const e of all('#slopeOptions input'))e.disabled=!ramp();
    for(const g of all('#poseArea input'))g.disabled=q||ramp()||!manual||(g.closest('#goalFields')&&$('goalFields').hidden);
  }
  function refresh(){
    const q=dual();
    const kind=$('kind').value;
    choices($('kind'),Object.entries(db.kinds).filter(v=>$('task').value==='auto'||v[1][1]!=='reject').map(([k,x])=>[k,x[0]]),kind);
    const food=q&&!kit()&&+$('duoKind').value>=db.normalPairs;
    const range=ramp()?[87,108]:food?[100,100]:q?[86,98]:[84,116];
    $('scale').disabled=food||kit();
    $('scaleLabel').hidden=kit();
    $('kitLabel').hidden=!kit();$('cueLabel').hidden=!kit();
    if(food)$('scale').value=100;
    $('scale').min=range[0];$('scale').max=range[1];
    if(+$('scale').value<range[0]||+$('scale').value>range[1])$('scale').value=q?92:100;
    $('paramHint').textContent=ramp()?'托盘坡度可设为 0° 至 10.5°，尺寸 87% 至 108%。控制器只接收相机估算的表面方向，方位角从基座 X 轴正向逆时针计算。':kit()?'同组物体的顶面面积相同。目标图不标颜色，系统从摆放区图像估计两个落点。可只交换图中的位置，或测试目标不完整时能否停止。':food?'采用 YCB 物体表的标称尺寸与质量，使用简化的平面包装外形。尺寸比例固定。':q?'两件物体均无定位点。按指定颜色顺序取放，选择 86% 至 98% 的比例。':'可用尺寸比例为 84% 至 116%。三个吸盘都能密封才允许提起。';
    $('paramHint').classList.remove('error');
    $('dual').hidden=!q||kit();$('single').hidden=q;
    $('firstLabel').hidden=!q;$('codeLabel').hidden=q||ramp();
    choices($('noise'),Object.entries(db.noise).filter(v=>ramp()?['normal','light'].includes(v[0]):!q||v[0]!=='payload'),$('noise').value);
    choices($('modelSelect'),opts(ramp()?db.slopeMethods:kit()?db.kitMethods:q?db.pairMethods:db.methods),$('modelSelect').value);
    fields();gapToggle();
  }
  $('fresh').hidden=!live;
  $('startHint').textContent=live?'本机模式可选择任务和策略重新计算。播放速度只影响展示。所有计算均在这台电脑上完成。':'当前为独立回放页。双击项目根目录的「启动EVA六轴自主取放.cmd」可运行新的仿真和本机训练。';
  $('task').onchange=refresh;
  $('duoKind').onchange=refresh;
  $('kind').onchange=fields;$('manual').onchange=fields;
  $('dice').onclick=()=>$('seed').value=String(Math.floor(1e6*Math.random()));
  $('fresh').onclick=()=>{
    const r=get().request;
    $('task').value=r.slope!=null?'ramp':r.kit!=null?'kit':r.pair!=null?'pair':r.task||'auto';
    if(r.slope!=null){$('slope').value=r.slope;$('azimuth').value=r.azimuth??90;}
    $('scale').value=fmt(100*(r.scale??get().items[0].scale??(r.pair!=null ? .92 : 1)),1);
    $('seed').value=r.fixture?get().info.sensor_seed||r.seed:r.seed;
    $('manual').checked=!!(r.source||r.goal);
    if(r.pair!=null)$('duoKind').value=r.pair;
    refresh();
    if(kit()){$('kitList').value=r.kit;$('cue').value=r.missing?'missing':r.flip?'flip':'normal';$('first').value=r.first??'';}
    else if(r.pair!=null){$('duoKind').value=r.pair;$('first').value=r.first??'';}
    else{$('kind').value=r.drawings?'book':r.kind||get().items[0].kind;$('code').value=r.code??'';}
    $('noise').value=r.noise||'normal';$('modelSelect').value=r.drawings?'active':r.method;
    [r.source,r.goal].forEach((ar,j)=>all(j?'#goalFields input':'#sourceFields input').forEach((e,i)=>e.value=(ar||defaults[j])[i]));
    $('gap').value=r.gap??'';fields();gapToggle();$('create').showModal();
  };
  for(const x of all('dialog .close'))x.onclick=()=>x.closest('dialog').close();
  $('params').onsubmit=e=>{
    e.preventDefault();
    const req={seed:+$('seed').value,method:$('modelSelect').value,noise:$('noise').value,scale:+$('scale').value/100};
    if(ramp()){
      req.kind=$('kind').value;
      req.slope=+$('slope').value;
      req.azimuth=+$('azimuth').value;
    }else if(kit()){
      delete req.scale;
      req.kit=+$('kitList').value;
      if($('cue').value==='flip')req.flip=true;
      if($('cue').value==='missing')req.missing=true;
      if($('first').value!=='')req.first=+$('first').value;
    }else if(dual()){
      req.pair=+$('duoKind').value;
      if(!$('gapLabel').hidden&&$('gap').value!=='')req.gap=+$('gap').value;
      if($('first').value!=='')req.first=+$('first').value;
    }else{
      req.kind=$('kind').value;
      if($('task').value!=='auto')req.task=$('task').value;
      if($('code').value!=='')req.code=+$('code').value;
      if($('manual').checked){
        for(const slot of ['source','goal']){
          if(slot==='goal'&&auto()==='sort')continue;
          const a=all('#'+slot+'Fields input').map(n=>+n.value);
          const l=Math.hypot(a[0],a[1]);
          if(l<240||l>302){
            $('paramHint').textContent=(slot==='source'?'起点':'落点')+'距基座 '+fmt(l,1)+' 毫米，超出可用范围。';
            $('paramHint').classList.add('error');return;
          }
          req[slot]=a;
        }
      }
    }
    $('create').close();simulate(req);
  };
  $('trainingHint').textContent=live?'读取已有成功示范，从新权重开始训练。训练结果单独保存，关闭网页后训练会继续。':'用项目根目录的启动脚本打开本机实验室，即可重新训练并直接换用新权重。';
  $('fitForm').hidden=!live;
  $('trainProfile').hidden=live;
  if(!live)return;
  let lastReady=null;
  function trainDraw(s){
    $('fitForm').querySelector('button').disabled=s.running;
    if(s.ready?.length){
      const versions=s.ready.slice().reverse();
      const saved=$('versionTag').value;
      const selected=s.exit===0?s.tag:saved;
      choices($('versionTag'),versions.map(x=>[x.tag,(x.collection==='mixed'?'联合':'单件')+' · '+x.name+' · '+x.epochs+' 轮 · '+x.tag.slice(4,18)]),selected);
      const chooseVersion=()=>{lastReady=versions.find(v=>v.tag===$('versionTag').value);};
      chooseVersion();$('versionTag').onchange=chooseVersion;
      $('versions').hidden=s.running;
      $('apply').hidden=s.running;
    }
    if(!s.tag)return;
    const box=$('trainState');
    box.replaceChildren();
    const p=document.createElement('progress');
    p.value=s.epoch;p.max=s.epochs;
    if(!s.epoch&&s.running)p.removeAttribute('value');
    box.append(s.name+' · '+s.epoch+' / '+s.epochs+' 轮',p);
    if(s.running)box.append(s.epoch?'验证接触误差 '+fmt(s.contact,3)+' mm':'准备本地数据与训练环境…');
    else if(s.exit===0){
      lastReady=s.ready.find(v=>v.tag===s.tag);
      if(lastReady)box.append('已保存 '+s.tag+'，最佳轮次 '+lastReady.best.epoch+'，验证误差 '+fmt(lastReady.best.contact_mm,3)+' mm。');
    }else box.append('未能完成训练，详见 '+s.log);
    $('apply').hidden=!lastReady||s.running;
    if(s.running)setTimeout(check,2300);
  }
  async function check(){
    try{trainDraw(await ask('/state'));}catch{$('trainState').textContent='暂时无法读取训练状态。';}
  }
  check();
  $('fitForm').onsubmit=async e=>{
    e.preventDefault();
    const btn=e.target.querySelector('button');
    const req=Object.fromEntries(new FormData(e.target));req.epochs=+req.epochs;
    btn.disabled=true;$('apply').hidden=true;$('versions').hidden=true;
    try{trainDraw(await ask('/train',req));}
    catch(err){$('trainState').textContent=err.message;btn.disabled=false;check();}
  };
  $('apply').onclick=()=>{
    if(!lastReady)return;
    const q=get().request;
    const name=lastReady.name;
    if(q.slope!=null&&name!=='act_fk'){
      $('trainState').textContent='斜面校正层配套的是带位姿约束的 ACT。普通 ACT 和单步克隆可以用于单件或双色归位。';return;
    }
    if(q.disturbance&&name!=='act_fk'){
      $('trainState').textContent='台面滑动实验使用带位姿约束的 ACT。';return;
    }
    if(q.drawings&&name==='act'){
      $('trainState').textContent='自绘拼片可应用带位姿约束的 ACT 或单步克隆模型。';return;
    }
    if(q.kit!=null&&name==='act'){
      $('trainState').textContent='轮廓配对目前支持 ACT 位姿约束或单步克隆。普通 ACT 可直接用于双色归位或单件。';return;
    }
    const method=q.disturbance?'track':q.mono?(name==='bc'?'mono_bc':'mono'):q.drawings?(name==='bc'?'dial_bc':'dial_trim'):q.slope!=null?'slope':q.kit!=null?(name==='bc'?'outline_bc':'outline'):name==='bc'?'bc_active':name==='act'?'act':'active';
    if(idMap[method]&&idMap[method]!==name)return;
    tab('desk');simulate({...q,method,tag:lastReady.tag});
  };
}
