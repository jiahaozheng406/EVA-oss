import {$,choices,live,tab,fmt,table,unpack} from './ui.js';

const mark=(q,d)=> {
  let html='';
  if(q.center?.[0]!=null){
    const [x,y]=q.center;
    html+='<path d="M'+(x-7)+' '+y+' h14 M'+x+' '+(y-7)+' v14" stroke="#fff" stroke-width="3"/>';
  }
  if(!d.cups.length)return html;
  const col=d.margin<0?'#ff8460':'#faffaf';
  const path=d.cups.map(a=>a.join(',')).join(' ');
  html+='<polygon points="'+path+'" stroke="#142b3f" fill="none" stroke-dasharray="6 4" stroke-width="2"/>';
  for(const [x,y] of d.cups){
    html+='<circle cx="'+x+'" cy="'+y+'" fill="none" stroke="#1a4057" stroke-width="6" r="'+q.radius+'"/><circle cx="'+x+'" cy="'+y+'" fill="none" stroke="'+col+'" stroke-width="3" r="'+q.radius+'"/>';
  }
  return html;
};

export async function gallery(db,packed,examples,replay,run){
  if(!packed){$('atlasNav').hidden=true;return;}
  const atlas=await unpack(packed),list=Object.values(atlas.items);
  const known=new Set(examples.map(x=>x.id));
  choices($('shapeFilter'),Object.entries(db.kinds).map(([k,v])=>[k,v[0]]),'tee');
  choices($('poseFilter'),atlas.fixtures.map((v,i)=>[i,String.fromCharCode(65+i)+'　'+v[0][2]+'° → '+v[1][2]+'°']));
  const names=['grasp_act','act_fk','center_act'];
  choices($('contactFilter'),names.map(m=>[m,db.labels[m]]));
  const status=d=>d.state==='no_seal'?'拒抓':(d.state==='heading'&&!d.seal?'方向点未匹配':db.states[d.state]||d.state);
  let focus=0,items;
  function draw(){
    const kind=$('shapeFilter').value,pose=+$('poseFilter').value,method=$('contactFilter').value;
    items=list.filter(r=>r.kind===kind&&r.fixture===pose).sort((a,b)=>a.j-b.j);
    const cards=$('sampleRow');
    cards.replaceChildren();
    const [a,b]=atlas.fixtures[pose];
    $('poseSummary').textContent='起点 ('+a[0]+', '+a[1]+') mm，落点 ('+b[0]+', '+b[1]+') mm。每件质量固定为 120 g，真空压力设为 18 kPa，同组使用相同的相机噪声。';
    for(const v of items){
      const d=v.data[method],node=document.createElement('button');
      node.className='sampleCard';node.classList.toggle('chosen',v.j===focus);
      node.setAttribute('aria-pressed',String(v.j===focus));
      const outcome=status(d);
      const pin=d.offset[0]!=null?'偏移 ('+fmt(d.offset[0],1)+', '+fmt(d.offset[1],1)+') mm':'无可执行吸点';
      node.innerHTML='<div class="caption"><b>'+fmt(atlas.sizes[v.j]*100,0)+'%</b><small class="'+(d.state==='ok'?'ok':'warn')+'">'+outcome+'</small></div><div class="thumb"><img alt="原始 RGB 观测" src="'+v.image+'"><svg viewBox="0 0 384 384">'+mark(v,d)+'</svg></div><span>'+pin+'</span><span>吸头转角 '+fmt(d.offset[2],1)+'°</span>';
      node.onclick=()=>{focus=v.j;draw();};
      cards.append(node);
    }
    const q=items[focus];
    $('choiceLabel').textContent=db.kinds[q.kind][0]+'　'+fmt(atlas.sizes[focus]*100,0)+'%';
    $('choiceDims').textContent=q.dims.map(n=>fmt(n,1)).join(' × ')+' mm';
    $('choiceTable').innerHTML=table(['吸点策略','偏移 X / mm','偏移 Y / mm','转角 / °','最小边距 / mm','结果','落点误差 / mm'],names.map(k=>{
      const m=q.data[k];return [db.labels[k],...m.offset.map(n=>fmt(n,1)),fmt(m.margin),status(m),fmt(m.mm,3)];
    }));
    const ok=known.has('size'+q.sid);
    $('playSize').hidden=!live&&!ok;
    $('playSize').textContent=ok?'打开这次取放':'用当前设置运行';
    $('atlasHint').hidden=live||ok;
  }
  for(const id of ['shapeFilter','poseFilter','contactFilter'])$(id).onchange=draw;
  $('playSize').onclick=async()=>{
    const q=items[focus],m=$('contactFilter').value;
    const sid='size'+q.sid;
    tab('desk');
    if(known.has(sid))await replay(sid,m,true);
    else if(live)await run({seed:q.sid,fixture:true,method:m});
  };
  draw();
}
