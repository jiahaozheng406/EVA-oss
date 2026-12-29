import {$,all,live,choices,fmt} from './ui.js';

function valid(drawing) {
  const filled=drawing.flatMap((v,i)=>v!=='0'?[i]:[]);
  if(filled.length<25)return '每块拼片至少保留 25 格。';
  const pool=new Set(filled);
  const visit=[filled[0]];
  while(visit.length){
    const i=visit.pop();
    if(!pool.delete(i))continue;
    for(const k of [i-9,i+9,i-1,i+1]){
      if(Math.abs(i%9-k%9)<=1&&pool.has(k))visit.push(k);
    }
  }
  return pool.size?'方格需要沿边相连，不能只连接对角。':'';
}

export function sketchPad(db,examples,get,pause,run,replay){
  const recorded=examples.filter(x=>x.request.drawings);
  if(!recorded.length)return;
  const modal=$('sketchDialog'),form=$('sketchForm'),timer=$('sketchError');
  const board=$('boards'),options=$('sketchPreset');
  $('makePiece').hidden=false;
  $('makePiece').textContent=live?'自绘拼片':'拼片实验';
  $('sketchHeading').textContent=live?'画出两件物体，交给 EVA 归位':'拼片取放实验';
  $('sketchHint').textContent=live?'点击或拖动画格。系统将两张图案分别生成仿真刚体。橙色表示不能密封的表面。控制器从相机图像中识别物体和目标轮廓。':'当前页可查看已记录的图案。运行「启动EVA六轴自主取放.cmd」后可编辑格子并重算。';
  $('sketchCaption').textContent=live?'正角为逆时针。两件落稳后，系统用相机复核轮廓。':'图案和转角为该次仿真的输入。';
  $('runDrawing').textContent=live?'运行仿真':'查看回放';
  $('pencils').hidden=!live;
  $('shuffleGrid').hidden=!live;
  const pencils=all('[data-pen]');
  let pen='1',selected=recorded[0],touched=false;
  const tools=v=>pencils.forEach(b=>{
    pen=v;
    b.classList.toggle('active',b.dataset.pen===pen);
    b.setAttribute('aria-pressed',String(b.dataset.pen===pen));
  });
  for(const e of pencils)e.onclick=()=>tools(e.dataset.pen);
  tools('1');
  function feedback(s=''){
    timer.hidden=!s;timer.textContent=s;
  }
  function edit(){
    if(!options.querySelector('[value="mine"]'))options.add(new Option('我的拼片','mine'),0);
    options.value='mine';feedback();
  }
  const editors=['蓝片','青片'].map((what,j)=>{
    const article=document.createElement('div');
    article.className='boardCard';
    article.innerHTML='<div class="boardTitle"><b>'+what+'</b><select aria-label="'+what+'图案" id="tile'+j+'"></select><button type="button" class="textBtn" id="resetTile'+j+'">复原</button></div>'+
      '<div class="pixels" id="cells'+j+'" aria-label="'+what+'方格"></div><div class="sizes" id="dims'+j+'"></div>'+
      '<div class="tileFields"><label>格宽 / mm<input type="number" required min="10" step="0.1" max="13" id="unit'+j+'"></label>'+
      '<label>厚度 / mm<input type="number" required min="25" step="0.5" max="46" id="thick'+j+'"></label>'+
      '<label>目标转角 / °<input type="number" required min="-110" step="any" max="110" id="turn'+j+'"></label></div>';
    board.append(article);
    const id=k=>$(k+j);
    const canvas=id('cells'),pick=id('tile');
    const values=[];
    const names=Object.keys(db.drawings);
    choices(pick,[...names.map(t=>[t,t]),['custom','手绘图案']]);
    pick.lastElementChild.disabled=true;
    const buttons=Array.from({length:81},(_,i)=>{
      const b=document.createElement('button');
      b.setAttribute('aria-label',what+' '+(Math.floor(i/9)+1)+' 行 '+(i%9+1)+' 列');
      b.type='button';b.dataset.cell=i;b.disabled=!live;
      b.onclick=(e)=>{if(!e.detail)mark(i);};
      canvas.append(b);return b;
    });
    function measure(){
      const pts=values.flatMap((v,i)=>v==='0'?[]:[i]);
      const unit=+id('unit').value;
      function extent(v){
        return pts.length?fmt((Math.max(...v)-Math.min(...v)+1)*unit,1):'0';
      }
      id('dims').textContent=pts.length+' 格　'+extent(pts.map(i=>i%9))+' × '+extent(pts.map(i=>Math.floor(i/9)))+' mm';
    }
    function color(i,v){
      const b=buttons[i];
      values[i]=v;b.dataset.kind=v;
      b.setAttribute('aria-pressed',String(v!=='0'));
      b.title=['空格','可吸附','不可吸附'][+v];
    }
    function marks(text){
      [...text].forEach((v,i)=>color(i,v));
      pick.value=names.find(n=>db.drawings[n]===text)||'custom';measure();
    }
    function mark(i){
      if(!live||values[i]===pen)return;
      color(i,pen);measure();pick.value='custom';edit();
    }
    canvas.onpointerdown=e=>{
      if(!live||e.button!==0||!e.target.dataset.cell)return;
      e.preventDefault();touched=true;
      canvas.setPointerCapture(e.pointerId);mark(+e.target.dataset.cell);
    };
    canvas.onpointermove=e=>{
      if(!touched||!canvas.hasPointerCapture(e.pointerId))return;
      const b=document.elementFromPoint(e.clientX,e.clientY);
      if(b?.parentElement===canvas&&b.dataset.cell)mark(+b.dataset.cell);
    };
    canvas.onpointerup=canvas.onpointercancel=canvas.onlostpointercapture=()=>{touched=false;};
    id('unit').oninput=()=>{edit();measure();};
    for(const v of ['turn','thick'])id(v).oninput=edit;
    id('resetTile').hidden=!live;
    id('resetTile').onclick=()=>{marks(selected.request.drawings[j]);edit();};
    pick.onchange=()=>{marks(db.drawings[pick.value]);edit();};
    return {
      load(q){id('unit').value=q.units[j];id('thick').value=q.heights[j];id('turn').value=q.turns[j];marks(q.drawings[j]);},
      validate(){const error=valid(values);return error?what+'　'+error:'';},
      data(){return {drawing:values.join(''),unit:+id('unit').value,height:+id('thick').value,turn:+id('turn').value};}
    };
  });
  for(const input of all('#boards input, #boards select, .sketchParams input, .sketchParams select:not(#sketchMethod)'))input.disabled=!live;
  for(const key of ['sketchSeed','sketchLight','sketchFirst'])$(key).oninput=edit;
  $('shuffleGrid').onclick=()=>{$('sketchSeed').value=Math.floor(1e6*Math.random());edit();};
  const mono=()=>$('finish').value==='mono';
  function appearance(order='',method){
    const active=mono();
    board.classList.toggle('plain',active);
    $('dropout').hidden=!active;
    $('trackBox').hidden=!active;$('disturbance').disabled=!live;
    $('materialHint').textContent=active?'按起始画面区分左件和右件。':'颜色用于区分两块拼片。';
    all('.boardTitle b').forEach((x,j)=>x.textContent=(active?['拼片 A','拼片 B']:['蓝片','青片'])[j]);
    const menu=active?['边距大者优先','左件优先','右件优先']:['随布局生成','蓝片优先','青片优先'];
    choices($('sketchFirst'),menu.map((v,j)=>[j?j-1:'',v]),order);
    choices($('sketchMethod'),(live?(active?($('disturbance').value?db.trackMethods:$('missingDepth').value?db.monoMethods:db.monoMethods.concat(db.limitMethods)):db.drawMethods):selected.methods).map(k=>[k,db.labels[k]]),method);
    for(const key of ['finish','missingDepth'])$(key).disabled=!live;
  }
  $('finish').onchange=()=>{appearance();edit();};
  $('missingDepth').onchange=()=>{appearance($('sketchFirst').value,$('sketchMethod').value);edit();};
  $('disturbance').onchange=()=>{appearance($('sketchFirst').value,$('sketchMethod').value);edit();};
  function load(row){
    selected=row;
    const q=row.request;
    editors.forEach(shape=>shape.load(q));
    $('sketchSeed').value=q.seed;$('sketchFirst').value=q.first??'';
    $('sketchLight').value=q.noise||'normal';
    $('finish').value=q.mono?'mono':'dual';
    $('disturbance').value=q.disturbance||'';
    $('missingDepth').value=q.occlusion||'';
    appearance(q.first??'',q.method||row.methods?.[0]);
    feedback();
  }
  options.onchange=()=>{
    const row=recorded.find(x=>x.id===options.value);
    if(row)load(row);
  };
  $('makePiece').onclick=()=>{
    pause();
    const r=get(),req=r.request;
    const selectedPreset=recorded.find(x=>JSON.stringify(x.request.drawings)===JSON.stringify(req.drawings)&&x.request.seed===req.seed&&!!x.request.mono===!!req.mono&&x.request.occlusion===req.occlusion&&x.request.disturbance===req.disturbance);
    const here=!!req.drawings&&live;
    const row=here?{id:'mine',request:req}:selectedPreset||recorded[0];
    const modes=recorded.map(x=>[x.id,x.title.replace('自绘 · ','')]);
    if(here)modes.unshift(['mine','当前拼片']);
    choices(options,modes,row.id);
    load(row);modal.showModal();modal.scrollTop=0;
  };
  form.onsubmit=async event=>{
    event.preventDefault();feedback();
    const method=$('sketchMethod').value;
    if(!live){modal.close();await replay(selected.id,method,true);return;}
    for(const board of editors){
      const err=board.validate();
      if(err){feedback(err);return;}
    }
    const state=editors.map(x=>x.data());
    const req={method,seed:+$('sketchSeed').value,drawings:state.map(v=>v.drawing),units:state.map(v=>v.unit),
      heights:state.map(v=>v.height),turns:state.map(v=>v.turn),noise:$('sketchLight').value};
    if(mono()){
      req.mono=true;
      if($('disturbance').value)req.disturbance=$('disturbance').value;
      if($('missingDepth').value)req.occlusion=$('missingDepth').value;
    }
    if($('sketchFirst').value!=='')req.first=+$('sketchFirst').value;
    const el=$('runDrawing');
    el.disabled=true;el.textContent='仿真计算中…';
    try{
      const result=await run(req,true);
      if(result)modal.close();else feedback($('notice').textContent);
    }finally{el.disabled=false;el.textContent='运行仿真';}
  };
}
