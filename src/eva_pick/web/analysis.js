import {$,choices,csv,fmt,metric,table,col} from './ui.js';

const rate=x=>fmt(100*x,1)+'%';
const signed=(v,n=2)=>(v>0?'+':'')+fmt(v,n);
const ci=x=>x.map(t=>fmt(100*t,1)).join(' – ');
const drawCurve=(canvas,run)=>{
  const ratio=window.devicePixelRatio||1;
  const W=canvas.clientWidth,H=canvas.clientHeight;
  if(!W||!H)return;
  canvas.width=W*ratio;canvas.height=H*ratio;
  const c=canvas.getContext('2d');c.scale(ratio,ratio);
  const left=52,right=W-14,top=36,bottom=H-32;
  const lo=Math.floor(Math.log10(Math.max(.0001,Math.min(...run.curve.map(e=>e[1])))));
  const hi=Math.ceil(Math.log10(Math.max(...run.curve.map(e=>e[2]))));
  const x=v=>left+(v-1)/Math.max(1,run.curve.length-1)*(right-left);
  const y=v=>bottom-(Math.log10(Math.max(.0001,v))-lo)/(hi-lo)*(bottom-top);
  c.lineWidth=1;c.font='12px Segoe UI, Microsoft YaHei UI';
  for(let j=lo;j<=hi;j++){
    c.textAlign='right';c.fillStyle='#526b79';c.fillText(String(10**j),left-10,y(10**j)+4);
    c.beginPath();c.strokeStyle='#e2ebee';c.moveTo(left,y(10**j));c.lineTo(right,y(10**j));c.stroke();
  }
  c.textAlign='center';
  for(const n of [1,.25*run.epochs,.5*run.epochs,.75*run.epochs,run.epochs])c.fillText(n,x(n),H-12);
  for(const [j,color,name] of [[2,'#cd8740','P95'],[1,'#068577','平均']]){
    c.beginPath();c.strokeStyle=color;c.lineWidth=2;
    for(const row of run.curve)c.lineTo(x(row[0]),y(row[j]));
    c.stroke();c.fillStyle=color;
    const u=left+(j-1)*72;c.fillRect(u,13,14,3);c.textAlign='left';c.fillText(name,u+21,18);
  }
  c.fillStyle='#486470';c.textAlign='right';c.fillText('mm · 对数刻度',right,18);
  const best=run.best;
  c.fillStyle='#08786f';c.beginPath();c.arc(x(best.epoch),y(best.contact_mm),4,0,Math.PI*2);c.fill();
};
export function dashboard(db,stats,learn,counterSelect) {
  const runs=learn.runs;
  choices($('training'),runs.map((a,i)=>[i,(a.tag==='r2'?'联合':'单件')+' / '+a.name+' / '+a.seed]));
  function train(){
    const rec=runs[+$('training').value];
    if(!rec)return;
    const v=rec.best;
    $('learningStats').innerHTML=metric('训练轨迹',rec.demos)+metric('验证轨迹',rec.valid)+metric('最佳轮次',v.epoch,'/'+rec.epochs);
    drawCurve($('curve'),rec);
    $('trainProfile').innerHTML='<table>'+table(['当前记录','配置'],[['数据版本',rec.tag==='r2'?'单件 + 双件':'单件'],['随机种子',rec.seed],['每批决策数','224'],['优化器','AdamW'],['峰值学习率','0.0016'],['训练轮数',rec.epochs],['预测步数',rec.horizon],['验证集开关错误',v.switch_error]])+'</table>';
    $('weightsInfo').textContent=`在示范的吸取和放置关键帧上，末端平均误差 ${fmt(v.contact_mm,3)} mm，P95 为 ${fmt(v.contact_p95_mm,3)} mm。模型含 ${rec.params.toLocaleString('en-US')} 个参数，每次输出 ${rec.horizon} 步。曲线衡量示范拟合误差，实际放置误差见实验对照。`;
  }
  $('training').onchange=train;
  const total=learn.counts;
  if(stats.slope_models){
    const s=stats.slope_models[0];
    $('slopeScope').textContent='斜面姿态网络在固定 ACT 之外单独训练。用原机械臂运动学从示范姿态生成 '+s.n.toLocaleString('en-US')+' 对训练姿态和 '+s.valid.toLocaleString('en-US')+' 对验证姿态。它们只用于学习相机法向和高度对应的关节补偿，不计入完整示范条数。';
  }
  if(stats.grasp)$('gripScope').textContent='吸点网络在相机平面上估算密封条件，再对 1,989 个三吸盘组合排序。训练 '+stats.grasp.fit+' 帧，验证 '+stats.grasp.valid+' 帧。验证首选与示范完全一致的比例为 '+rate(stats.grasp.best.exact)+'。此项只衡量选点一致性。';
  $('trainingScope').textContent=`单件训练包含 ${total.fit} 条成功示范。${total.pairs?'联合训练另加入 '+total.pairs+' 个完整双件场景，每个分成两条轨迹。':''}数据按完整场景划分。每组只用验证集选模型，未参与训练的测试场景单独统计。`;
  new ResizeObserver(train).observe($('curve'));
  train();
  if(!stats?.groups)return;
  choices($('domain'),Object.entries(stats.groups).map(([k,v])=>[k,v.label]));
  const names=db.labels;
  let current,raw=[];
  function contrast(){
    const a=$('left').value,b=$('right').value;
    if(a===b){$('contrast').textContent='请选择两种不同的策略。';return;}
    const forward=current.paired[a+'/'+b];
    const r=forward||current.paired[b+'/'+a];
    if(!r){$('contrast').textContent='本组无成对记录。';return;}
    const x=forward?1:-1;
    const msg=current.items[a].ci[0]===null?'同一姿态下传感器噪声固定，按设计组合直接计数。':r.interval?'重采样区间 '+(forward?r.interval:[-r.interval[1],-r.interval[0]]).map(q=>signed(100*q,1)).join(' 至 ')+' 个百分点。':'没有胜负不同的场景，不能由此判断两种方法等效。';
    const both=r.both>0?'两者同时成功的 '+r.both+' 个场景中，落点误差差值中位数为 '+signed(x*r.placed_delta,3)+' mm，仿真时长差值中位数为 '+signed(x*r.time_delta,3)+' s。':'';
    $('contrast').innerHTML=`<div class="trainingStats">${metric('左胜',x>0?r.win:r.loss)}${metric('右胜',x>0?r.loss:r.win)}${metric('成功率差',signed(100*x*r.diff,1),'pp')}</div><p>左侧减右侧，共 ${r.n} 组。${msg}</p><p>${both}</p>`;
  }
  function show(){
    const key=$('domain').value;
    current=stats.groups[key];
    const methods=Object.keys(current.items);
    const moving=methods.includes('track');
    const mono=methods.includes('mono');
    const draw=methods.includes('dial_trim');
    const pattern=methods.includes('outline');
    const isDual=moving||mono||pattern||(methods.includes('mix')&&!methods.includes('wrist'));
    const isReject=key==='reject'||key==='negative_scale';
    const size=methods.includes('center_act');
    const slope=methods.includes('slope');
    const recover=methods.includes('slope_check');
    const optics=methods.includes('net');
    const guard=methods.includes('clear');
    const trial=methods.includes('fine');
    const defaultMethod=moving?'track':mono?'mono':draw?'dial_trim':recover?'slope_stack':slope?'slope':size?'grasp_act':pattern?'outline':trial?'fine':guard?'clear':isDual?'mix':optics?'rescue':methods.includes('wrist')?'act_fk':'active';
    const n=current.items[methods[0]].n;
    const note=moving?'三种控制器使用相同相机、预接近动作和外力过程。只改变使用哪个时刻的图像来定位首件，按两件完整归位计分。':mono?'两件同色、等面积。取放计数以稳定归位、位置角度和最终轮廓为准，跳过在手核验的对照单独标示。':isDual?'两件放好才计一次成功，误差按两件较大值统计。无标记的圆罐不计方向误差。':isReject?'正确拒抓指在下发动作前发现无法建立三点密封。尝试后吸附失败不计入正确拒抓。':'单件任务按完整取放计分。位置误差 ≤6 mm，方向误差 ≤5°，同时满足读色、吸附与稳定性条件。';
    $('domainText').textContent=`每种策略均在 ${n} 个相同场景上运行。${note}`;
    const head=['控制策略',isReject?'正确拒抓':'成功次数','比例','95% 区间','成功提起','落点中位 / mm','P95 / mm','角差 / °','时长 / s'];
    const preferred=['track','track_early','track_stale','mono','mono_act','mono_wrist','mono_rule','mono_bc','mono_color','dial_trim','dial','dial_fixed','dial_mask','dial_rule','dial_wrist','dial_single','dial_bc','dial_center','slope_stack','slope','slope_grip','outline','fine','clear','mix','rescue','active','grasp_act','net','adaptive','act_fk','act','wrist','bc','bc_active','mix_bc','rule_active','geometry','legacy'];
    const order=Array.from(new Set([...preferred.filter(m=>methods.includes(m)),...methods]));
    const rows=order.map(name=>{
      const r=current.items[name];
      return [names[name],r.ok+' / '+r.n,rate(r.ok/r.n),r.ci[0]===null?'—':ci(r.ci)+'%',r.lifted,fmt(r.mm,3),fmt(r.p95,3),fmt(r.yaw,2),fmt(r.seconds)];
    });
    $('summary').innerHTML=table(head,rows);
    $('summary').querySelector('tbody tr').classList.add('active');
    raw=[head,...rows];
    const top=current.items[order[0]];
    const failures=Object.entries(top.states).filter(([k])=>k!=='ok'&&(!isReject||k!=='no_seal')).map(([k,n])=>(size&&k==='heading'?'方向点未匹配':db.states[k]||k)+' '+n).join('，');
    $('scoreNote').textContent=(size?'四组固定姿态下的组合计数，不估计独立抽样区间。':'比例区间按 Wilson 法估计。')+'误差和时长仅统计成功场景，失败保留在分母内。'+(failures?names[order[0]]+' 未通过的原因包括 '+failures+'。':'');
    $('versus').innerHTML='<select aria-label="左侧控制器" id="left"></select> 对 <select aria-label="右侧控制器" id="right"></select>';
    const opts=order.map(k=>[k,names[k]]);
    choices($('left'),opts,defaultMethod);choices($('right'),opts,moving?(key==='tracking_early'?'track_stale':'track_early'):mono?(key==='mono_one'?'mono_once':'mono_color'):draw?'dial_fixed':recover?'slope':slope?'hold5':size?'center_act':pattern?'area':guard?'mix':optics?'act_fk':isDual?'active':methods.includes('wrist')?'wrist':'rule_active');
    $('left').onchange=contrast;$('right').onchange=contrast;contrast();
    const data=isDual?stats.repeat_dual:stats.repeat;
    $('repeatTitle').textContent=optics?'像素分类验证':'不同随机初始化';
    if(slope){
      $('repeatTitle').textContent=recover?'方向点复核':'吸盘倾角和关节补偿';
      if(recover){
        $('repeat').innerHTML='<p>新场景采用未用于第一次坡度测试的尺寸和角度。方向点识别失败时，在下发动作之前检查同一张图，不重新采集或重做失败任务。</p><div class="trainingStats">'+metric('仅斜面补偿',current.items.slope.ok,' / '+n)+metric('加视觉复核',current.items.slope_check.ok,' / '+n)+metric('再加网络选点',current.items.slope_stack.ok,' / '+n)+'</div>';
      }else{
        const v=stats.repeat_slope.slope;
        $('repeat').innerHTML='<p>顶面法向误差中位数 '+fmt(top.slope_normal,3)+'°，吸取动作的 J5 指令范围 '+fmt(top.j5_pick_min,1)+'° 至 '+fmt(top.j5_pick_max,1)+'°。全部控制器使用相同的最低唇口检查和探触力保护。</p>'+
        '<div class="scroll"><table>'+table(['策略','吸头与测量法向夹角中位','P95'],order.map(k=>[names[k],fmt(current.items[k].align_deg,3)+'°',fmt(current.items[k].alignment_95,3)+'°']))+'</table></div>'+
        '<p>固定基础 ACT，另取跨角度、光照的子集复测。补偿层初始种子为 '+[31,47,73].map(s=>s+' 时 '+v[s].ok+'/'+v[s].n).join('，')+'。</p>';
      }
      return;
    }
    if(size){
      $('repeatTitle').textContent='只改变形状和尺寸';
      $('repeat').innerHTML='<p>每种物体采用 5 种尺寸，每个尺寸测试 4 组起止姿态。质量、真空压力与相同姿态下的相机噪声固定。三个方法共用同一 ACT 权重，改变的是吸盘如何选点。</p><p>在「吸点图谱」中可以直接查看每个尺寸的原始观测、吸点偏移、角度和物理结果。</p>';
      return;
    }
    if(key==='axis'){
      $('repeatTitle').textContent='只替换一个关节通道会怎样？';
      const data=Array.from({length:6},(_,j)=>{
        const m=current.items['omit'+(j+1)];
        return ['J'+(j+1),fmt(top.axes[j],1)+'°',m.picked,m.ok];
      });
      $('repeat').innerHTML='<p>独立取放场景中，每次将指定关节的输出换成训练集同阶段和同读色方向的均值，其余仍由 ACT 预测。下表给出完整策略的运动幅度中位数，以及替换后的结果。</p><div class="scroll"><table>'+table(['通道','原运动幅度','吸住','完成'],data)+'</table></div><p>这项人为干预会破坏关节协调。仅 J6 学习的强对照仍用逆解计算前五轴，和均值替换是不同实验。</p>';
      return;
    }
    if(moving){
      const t=stats.monitoring[key];
      $('repeatTitle').textContent='何时需要更新吸点？';
      $('repeat').innerHTML='<p>第一张图用于预测接近姿态。完成 11% 的关节行程后，系统再次检查台面。前后质心位移超过 0.55 毫米，或任一轮廓交并比低于 94.5%，就用新图像重新选点。</p>'+
        '<div class="trainingStats">'+metric('起步前更新',t.earlier,' / '+t.n)+metric('接近后更新',t.later,' / '+t.n)+metric('实际最大位移中位',fmt(t.true_mm,2),' mm')+'</div>'+
        '<p>'+t.equal+' 组的预接近动作和四幅深度图通过一致性核对。所有策略均执行相同的观测过程，额外用时中位数为 '+fmt(t.additional_s,3)+' 秒。实际位移只在实验结束后统计，模型看不到物体坐标真值。</p>';
      return;
    }
    if(mono){
      const t=stats.sensors.one,b=stats.sensors.both;
      $('repeatTitle').textContent='下视深度缺失时，是否切换视角？';
      $('repeat').innerHTML='<p>从每档抽取前四组，共 '+t.n+' 组。拿起第一件后让主视角的右半深度失效。其中 '+t.completed_prefix+' 组到达复核位，三种策略在复核前的指令一致。另有 '+t.overload+' 组在首次吸取时触发过载。</p>'+
        '<div class="trainingStats">'+metric('只看一次后放稳',t.no,'/'+t.n)+metric('换视角并核验成功',t.checked,'/'+t.n)+metric('不核验直接放稳',t.blind,'/'+t.n)+'</div>'+
        '<p>主视角与预计轮廓的交并比中位数为 '+fmt(t.raw*100,1)+'%，复核后为 '+fmt(t.after*100,1)+'%。另在同一批场景中遮掉两个视角，'+b.hold+' 组停在复核位并保持吸附，'+b.before+' 组在复核前停止。跳过核验的对照只计物理终态。</p>';
      return;
    }
    if(draw){
      const a=current.items.dial_trim;
      const repeat=stats.draw_repeat.dial_trim;
      const x=stats.draw_stops;
      $('repeatTitle').textContent='训练之外的新轮廓';
      $('repeat').innerHTML='<p>每组两片顶面等面积。先从相机图像估计旋转量，把转角分配给吸取和放置两个方向，再由模型生成关节动作。第一行使用一次限幅修正，下方同时保留未修正的 ACT。两片的轮廓交并比都须达到 80%。</p>'+
        '<div class="trainingStats">'+metric('两处定位正确',a.goal_count,' / '+n)+metric('视觉转角误差中位',fmt(a.registered_turn,2),'°')+metric('较差交并比中位',a.overlap==null?'—':fmt(a.overlap*100,1),'%')+'</div>'+
        '<p>另取各档转角的前 6 个场景复测。使用相同吸点评分网络和三次独立训练的 ACT，成功数分别为 '+[31,47,73].map(s=>repeat[s].ok+'/'+repeat[s].n).join('、')+'。</p>'+
        '<p>另外两组只核验动作前的停止。窄条无法覆盖三吸盘，正确停止 '+x.ribbon.dial_trim.identified+'/'+x.ribbon.dial_trim.n+' 组。两件轮廓相同，因配对存在歧义而停止 '+x.ambiguous.dial_trim.identified+'/'+x.ambiguous.dial_trim.n+' 组。两组均不计入取放成功率。</p>';
      return;
    }
    if(pattern){
      const x=stats.switch;
      $('repeatTitle').textContent='只改变目标图';
      $('repeat').innerHTML='<p>两件顶面面积按同一数值设计。相机拍摄无颜色提示的目标轮廓，分别估计落点与角度。归位后再拍一张图，要求两件的轮廓交并比均达到 80%。</p>'+
        '<div class="trainingStats">'+metric('两处定位正确',current.items.outline.goal_count,' / '+n)+metric('较差交并比中位',fmt(100*current.items.outline.overlap,1),'%')+metric('定位偏差中位',fmt(current.items.outline.goal_mm,3),'mm')+'</div><p>另做 '+x.scenes+' 组配对检查。交换目标位置后，'+x.prefix+' 组前四步相同，'+x.reroute+' 组改变放置指令，'+x.both+' 组两种摆法均完成。移去一个轮廓后，'+x.no_action+' 组在取物前停止。</p>';
      return;
    }
    if(trial){
      const f=current.items.fine;
      $('repeatTitle').textContent='直提与试提补偿';
      const a=['clear','trim','fine'].map(k=>{const v=current.items[k];return [names[k],v.clears,fmt(v.first_drift,3),fmt(v.first_drift95,3)]});
      $('repeat').innerHTML='<p>用新生成的双件场景比较 '+stats.gap_limit+' mm 直提、'+stats.gap_fine+' mm 直提和小间距试提补偿。只根据视觉估计和编码器反馈控制。</p><div class="scroll"><table>'+table(['策略','直提次数','试提漂移中位','P95'],a)+'</table></div><p>漂移按首次试提的最大水平位移统计，单位 mm。较早的直提版本未记录这一项。当前分组补偿峰值 '+fmt(f.bias_max,3)+' N·m。</p>';
      return;
    }
    if(guard){
      const row=current.items.clear;
      $('repeatTitle').textContent='先直提，还是直接转移？';
      $('repeat').innerHTML='<p>从俯视 RGB-D 图像测两件包装的最短水平间距。估计距离小于 '+stats.gap_limit+' mm 时，在试提后增加垂直避让，再回到原动作。实验设定的真实间距不作为控制输入。</p>'+
        '<div class="trainingStats">'+metric('实际直提',row.clears,' / '+row.n)+metric('直提段中位',fmt(row.straight,3),'s')+metric('最大水平漂移',fmt(row.max_lateral,3),'mm')+'</div><p>两种控制器共用相同的保护逻辑。直提段用时不等于整段任务的增加时间，同场差值见左侧。</p>';
      return;
    }
    if(key.startsWith('shelf')){
      $('repeatTitle').textContent='公开物体参数测试';
      $('repeat').innerHTML='<p>使用 YCB 物体表中 7 至 10 号食品包装的尺寸和质量。只有物理参数来自公开数据，外形简化为平面盒体或圆罐，颜色随机分配。未使用 YCB 图像、扫描网格或测试样本训练模型。</p><p>金枪鱼罐 171 g　布丁盒 187 g　果冻盒 97 g　午餐肉罐 370 g</p>';
      return;
    }
    if(optics){
      $('repeat').innerHTML='<p>本分组使用独立图像，在同一帧上比较固定阈值、自适应阈值和神经网络。原始识别、自适应颜色和像素网络均只用首帧。动态复测与视觉复核允许二次观察。下表为像素分类网络的独立验证结果。</p>'+(stats.optics?'<div class="scroll">'+table(['像素类别','交并比'],Object.entries({surface:'主体',black:'黑点',white:'白点',stripe:'条带'}).map(([k,v])=>[v,rate(stats.optics.best[k])]))+'</div>':'');
      return;
    }
    if(data){
      const series=Object.entries(data).map(([k,v])=>[names[k],...[31,47,73].map(s=>v[s].ok+'/'+v[s].n)]);
      $('repeat').innerHTML='<div class="scroll">'+table(['策略','31','47','73'],series)+'</div><p>固定复测子集，'+(isDual?'从双件四种条件中分层抽取。':'从已见形状、未见形状与复合扰动中分层抽取。')+'三个编号为独立训练的随机种子。同一场景不重复计入总体结果。</p>';
    }
  }
  $('domain').onchange=show;show();
  $('saveStats').onclick=()=>csv('EVA-'+$('domain').value+'.csv',raw);
  const diagnostic=stats.input_diagnostic;
  $('diagnostics').hidden=!diagnostic;
  if(diagnostic){
    const rows=[['pixels','图像分支'],['geometry','视觉几何量'],['encoder','关节编码器'],['visual_packet','图像与视觉几何量']].map(([k,name])=>[name,...[1,3,5].map(t=>fmt(diagnostic[t+'_swap_'+k].change_mm[0],3))]);
    $('sensitivity').innerHTML='<p>对 '+diagnostic.records+' 段单件动作，把指定输入换成另一场景的值，观察六轴 ACT 输出对应的末端位置变化。表中为变化量中位数，单位 mm。图像分支与相机解算出的几何量分开测试。</p><div class="scroll"><table>'+table(['替换输入','吸取','读色','落点'],rows)+'</table></div><p>这是对预测指令的离线检验。图像本身也参与定位和选点，不能把只替换网络图像分支的结果理解为相机可省略。</p>';
  }
  const speed=stats.latency;
  $('timings').hidden=!speed;
  if(speed){
    const rows=Object.entries(speed.actors).map(([k,m])=>[names[k],...m.wall_ms.map(x=>fmt(x,2))]);
    $('speeds').innerHTML='<p>复用 '+speed.scenes+' 组观测与关节状态，每组每种策略随机交错执行 '+speed.repetitions+' 次。统计八次决策合计用时，先取每组中位数，再跨组汇总。</p><div class="scroll"><table>'+table(['控制器','中位 / ms','P95 / ms'],rows)+'</table></div><p>本机 CPU 计时包含特征构造、控制器求解或推理，不含前端识别、吸点搜索、物理步进与渲染。</p>';
  }
  const q=stats.counter;
  if(q){
    $('counter').innerHTML=`<p>仅改变物体底部标签。${q.total} 个初始场景中，${q.same_prefix} 组在读色前四步的控制指令完全相同，${q.different} 组在读色后产生了三条不同的轨迹。成功放置 ${q.ok} / ${q.attempted} 次。点击下方图像复看同一物体。</p><div class="counterCases"></div>`;
    if(stats.order){
      const tip=document.createElement('p');
      tip.textContent='双件优先级测试在同一图像上分别先取蓝色和青色。'+stats.order.groups+' 组中有 '+stats.order.correct_pairs+' 组两种顺序均完成且首段动作不同。';
      $('counter').append(tip);
    }
    const target=$('counter').querySelector('.counterCases');
    for(const [k,im] of (stats.colors||[]).entries()){
      const b=document.createElement('button');
      b.innerHTML=`<img alt="${col[k]}色底图" src="${im.reader}">${col[k]}色　${fmt(im.heading,0)}°`;
      b.onclick=()=>counterSelect(k);target.append(b);
    }
  }
}
