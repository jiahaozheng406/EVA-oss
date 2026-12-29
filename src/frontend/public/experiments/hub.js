'use strict';
const db=window.evaCatalog;
const $=id=>document.getElementById(id);
const fmt=n=>n.toLocaleString('en-US');
const rows=db.cases;
const order=['sketch','jolt_late','monoView','slope_tee','kit0','axes','load_trip','shelf0','duo2','load_offset','color0','sketchThin'];
const rank=id=>order.includes(id)?order.indexOf(id):order.length;
rows.sort((a,b)=>rank(a.id)-rank(b.id));
$('casesN').textContent=fmt(rows.length);
$('takesN').textContent=fmt(db.summary.count);
$('netN').textContent=fmt(db.vectors.cases);
$('runsN').textContent=fmt(db.attempts);
let active='全部',page=0;
const size=12;
for(const key of [active,...new Set(rows.map(item=>item.category))]){
  const b=document.createElement('button');
  b.textContent=key;
  b.onclick=()=>{active=key;show();};
  $('cats').append(b);
}
const text=(e,tag,content,cls='')=>{
  const b=document.createElement(tag);
  if(cls)b.className=cls;
  b.textContent=content;
  e.append(b);
  return b;
};
function show(offset=0){
  page=Math.max(0,offset);
  const q=$('find').value.trim().toLowerCase(),mode=$('scope').value;
  const matches=rows.filter(c=>{
    if(active!=='全部'&&c.category!==active)return false;
    const source=[c.id,c.seed,c.title,c.category,...c.takes.map(t=>[db.approaches[t.method],t.method,db.states[t.state],t.model].join(' '))].join(' ').toLowerCase();
    if(q&&!source.includes(q))return false;
    return mode==='all'||c.takes.some(t=>mode==='net'?t.model&&t.n:mode==='failed'?!t.ok:t.ok);
  });
  for(const el of $('cats').children)el.setAttribute('aria-pressed',String(el.textContent===active));
  const start=page*size;
  $('cards').replaceChildren();
  for(const c of matches.slice(start,start+size)){
    const link=document.createElement('a');
    link.className='scene';link.href='pick/index.html#'+c.id;
    link.title=c.title;
    const img=document.createElement('img');
    img.alt='';img.src='media/views/'+c.id+'.jpg';img.loading='lazy';
    img.width=480;img.height=300;link.append(img);
    if(c.takes.some(t=>t.model&&t.n))text(link,'span','模型','model');
    const info=document.createElement('div');
    info.className='text';
    const label=c.title.split(' · ');
    text(info,'h3',label.length>1?label.slice(1).join(' · '):label[0]);
    text(info,'p',c.category+'　/　#'+c.seed);
    const meta=text(info,'div','','meta');
    text(meta,'span',c.takes.length+' 条回放');
    text(meta,'b','查看样例 ↗');
    link.append(info);
    $('cards').append(link);
  }
  $('prev').disabled=!page;$('next').disabled=start+size>=matches.length;
  $('pageNote').textContent=matches.length?(start+1)+' – '+Math.min(matches.length,start+size)+' / '+matches.length+' 个场景':'没有匹配项，换个关键词试试。';
}
$('find').oninput=()=>show();$('scope').onchange=()=>show();
function turn(n){show(page+n);$('cases').scrollIntoView({block:'start'});}
$('prev').onclick=()=>turn(-1);$('next').onclick=()=>turn(1);
show();
const clip=$('clip'),dialog=$('video');
for(const btn of document.querySelectorAll('button[data-movie]'))btn.onclick=()=>{
  const which=btn.dataset.movie;
  $('videoName').textContent=document.querySelector('.videoRow button[data-movie="'+which+'"] strong').textContent;
  clip.src='media/'+which+'.mp4';
  dialog.showModal();
  clip.play().catch(()=>{});
};
$('closeMovie').onclick=()=>dialog.close();
dialog.addEventListener('close',()=>{clip.pause();clip.removeAttribute('src');clip.load();});
