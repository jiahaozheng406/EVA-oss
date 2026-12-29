import {bytes} from './view.js';

export const $ = id => document.getElementById(id);
export const all = selector => Array.from(document.querySelectorAll(selector));
export const token = document.querySelector('meta[name=local-token]')?.content;
export const live = !!token;
export const fmt = (x,n=2) => x==null||!Number.isFinite(+x)?'—':(Math.abs(+x)<.5*10**(-n)?0:+x).toFixed(n);
export const deg = r => r*180/Math.PI;
export const col = ['红','绿','蓝'];
export const duo = ['蓝','青'];
export const stepNames = ['接近','吸取','提起','复核','转向','放置','撤离','归零'];
export const stepLabels = {
  prefetch:'预接近物体',ready:'就绪',observe:'观察台面',watch:'检测滑动',approach:'接近物体',pick:'下降对准',
  probe:'三点触碰',seal:'建立真空',proof:'试提',straight:'近物直提',lift:'提升物体',scan:'倾转复核',review:'切换下视相机',
  read:'读取底面',turn:'转移与对正',put:'下降放置',settle:'短暂停稳',vent:'释放真空',
  clear:'抬起吸盘',withdraw:'撤离',home:'返回起点',done:'稳定复核',fault:'过载停机'
};
export const label = (db,name) => db.labels[name]||name;
export function choices(select,values,current){
  select.replaceChildren(...values.map(([value,text])=>new Option(text,value)));
  if(current!=null&&values.some(p=>String(p[0])===String(current)))select.value=String(current);
}
export const metric = (name,value,unit='') => `<span>${name}<b>${value}<small>${unit}</small></b></span>`;
export function table(head,body){
  return `<thead><tr>${head.map(x=>'<th>'+x+'</th>').join('')}</tr></thead><tbody>${body.map(
    arr=>'<tr>'+arr.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')}</tbody>`;
}
export function csv(name,rows){
  const blob=new Blob(['\ufeff'+rows.map(row=>row.map(x=>'"'+String(x??'').replaceAll('"','""')+'"').join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'});
  download(name,blob);
}
export function download(name,payload) {
  const a=document.createElement('a');
  const url=URL.createObjectURL(payload);
  a.href=url;a.download=name;a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1500);
}
export async function unpack(data) {
  const blob=typeof data==='string'?new Blob([bytes(data)]):data;
  const raw=blob.stream().pipeThrough(new DecompressionStream('gzip'));
  return new Response(raw).json();
}
export async function ask(path,req){
  const opt={headers:{'X-EVA':token}};
  if(req){opt.method='POST';opt.headers['Content-Type']='application/json';opt.body=JSON.stringify(req);}
  const response=await fetch(path,opt);
  if(!response.ok){
    let error='本机仿真服务未响应，请检查启动窗口。';
    if(response.status===400)error=(await response.json()).error;
    throw new Error(error);
  }
  return path==='/simulate'?unpack(await response.blob()):response.json();
}
export function tab(name) {
  for(const tag of all('[data-tab]')){
    const on=tag.dataset.tab===name;
    $(tag.dataset.tab).hidden=!on;
    tag.setAttribute('aria-selected',String(on));
  }
  window.scrollTo(0,0);
}
export function nameSet(db,r){
  if(r.request.disturbance)return '移动后的拼片归位';
  if(r.request.mono)return '同色拼片归位';
  const names=r.items.map((x,i)=>{
    if(r.request.drawings){
      const match=Object.keys(db.drawings).find(k=>db.drawings[k]===r.request.drawings[i]);
      if(match)return match;
    }
    return (db.kinds[x.kind]||db.extra[x.kind])[0];
  });
  if(r.task==='pair')return r.order.map(color=>names[r.items.findIndex(x=>x.paint===color)]).join(' → ');
  return names[0];
}
export function selectRGB(button,attr,key){
  for(const x of all(button))x.classList.toggle('active',x.dataset[attr]===key);
}
export function strategy(r){
  const m=r.info.method;
  if(r.request.mono){
    if(m==='axis_box')return '将关节修正量分别限制在 2.5° 内。放置阶段沿用吸取前的估计朝向。';
    if(m==='axis_carry')return '对每个关节单独限幅。吸住后从编码器估算吸头与拼片的实际偏差，复核后将它带入放置动作预测。';
    if(m==='track')return '预接近时再次观测。若轮廓或位置改变，重新匹配吸点和方向，再用 ACT 生成六轴动作。';
    if(m==='track_early')return '只在起步前检查移动。后续相机图像留作对照，不更新第一件的位置。';
    if(m==='track_stale')return '第一件仅凭起始画面定位。采样时刻和预接近动作与另两种策略相同。';
    if(m==='mono_color')return '按蓝、青两类区分两件物体。如果输入是两个同色物体，可能无法建立对应关系。';
    if(m==='mono_no_check')return '仅记录下视图像。不根据轮廓一致性停止，用于对照。';
    return '从深度图分开两块同色拼片。按轮廓匹配、吸取，在手时核对底面。'+(m==='mono_once'?'单视角低于阈值即停止。':'主视角不清时切换另一台固定相机复核。');
  }
  if(r.request.drawings&&m!=='outline'){
    if(m==='dial_fixed')return '对照组沿用轮廓初始方向，在放置时加上由图像测得的转角。';
    if(m==='dial_center')return '目标由图像推算。吸头直接对准质心，不做三点边缘预检。';
    if(m==='dial_mask')return '将转角分给取放两端，按几何边距选择吸点。';
    return '比较两幅图像，估算转角并均分给取放两端。吸点网络给可密封的组合排序。'+(m==='dial_trim'?'根据末端位姿误差再做一次限幅修正。':'');
  }
  if(r.ramp){
    if(m==='slope_check'||m==='slope_stack'||m==='slope_check_rule'||m==='slope_adapt')return '方向点不清楚时，先复核颜色，再测量倾角。'+(m==='slope_stack'?'用吸点网络选出三个接触点。':'用几何轮廓选择接触点。');
    if(m==='level')return '仅按测得的高度调整动作，吸头仍保持水平。';
    if(m==='hold5')return '保留其他各轴的斜面补偿，把 J5 还原为平桌模型的预测值。';
    if(m==='slope_rule')return '从深度图估计法向，按同一表面姿态求六轴逆解。';
    return (m==='slope_grip'?'吸点网络在校平图中选点。':'')+'根据深度图估计的表面方向和高度，修正 ACT 的六轴接近、吸取和提升动作。';
  }
  if(m==='center_act')return '吸盘中心对准轮廓质心，工具方向固定。使用相同的六轴 ACT 执行动作。';
  if(r.guide){
    if(m==='area')return '只按面积从小到大配对。位置和朝向由目标图测得。';
    if(m==='left')return '对照策略总把蓝色放到左侧。目标图仅用于定位。';
    return '将两个轮廓按毫米尺度对齐，在两种摆法中选择总重叠率更高的一种。点「目标图」查看。';
  }
  if(m==='trim'||m==='fine'||m==='fine_rule')return '间距小于 4 毫米时先垂直避让。'+(m==='trim'?'使用原关节伺服。':'试提时用编码器误差补偿负载引起的漂移。');
  if(m==='clear'||m==='clear_rule')return (m==='clear'?'六轴 ACT':'六轴逆解')+' 规划取放。相机估计两物间距小于 12 毫米时，先向上直提再转移。';
  if(m.startsWith('grasp_'))return '网络预测每处表面可吸附程度，再给三点组合打分。点击热图查看。';
  if(m.startsWith('rescue'))return '先判断深度轮廓是否移动。方向点不清楚时，依次启用自适应分割与视觉网络。';
  if(m==='net'||m==='net_rule')return '像素分类网络识别方向点与不可吸附区，'+(r.model?'ACT 预测六轴动作。':'逆解生成六轴动作。');
  if(m==='adaptive'||m==='adaptive_rule')return '按图像亮度自适应划分黑白方向点，'+(r.model?'ACT 预测六轴动作。':'逆解生成六轴动作。');
  if(m==='only6')return '只保留 ACT 的 J6 预测。其余关节用同阶段、同读色方向的示范均值。';
  if(m.startsWith('omit'))return '将 '+m.replace('omit','J')+' 的动作换成示范阶段均值。其他五轴和真空阀仍用 ACT，检验该轴适应场景的作用。';
  if(m==='wrist')return '同场消融。J1–J5 用逆解，J6 用 ACT，真空按阶段切换。';
  if(m==='legacy')return '原版方片规划移植到当前任务，复用相机定位与六轴逆解。';
  if(m==='center')return '吸盘中心对齐轮廓质心，固定工具方向。';
  const full=['active','rule_active','bc_active','mix','mix_bc'].includes(m);
  const joint=m.includes('bc')?'单步预测':'四步动作块';
  const head=r.model?(m.startsWith('mix')?'联合示范 · ':'')+joint:'轮廓选点 · 几何逆解';
  if(full)return head+(r.task==='pair'?'，双件复测，按底面颜色核对目标。':'，复测滑动，依据在手图像校正落点。');
  if(m==='closed')return head+'，台面校正和在手校正。';
  if(m.includes('block'))return head+'，每次读图后按整块执行。';
  if(m==='act_first')return head+'，只执行最新预测的第一步。';
  if(m==='registered')return head+'，依据台面参考点校正。';
  if(m==='inhand')return head+'，只用底部视角校正。';
  if(m==='late')return head+'，滑动后再观察。';
  if(m==='wait')return head+'，额外停留但不更新定位。';
  return head+(r.model?'，无额外复测。':'，按视觉轮廓搜索三处吸点。');
}
