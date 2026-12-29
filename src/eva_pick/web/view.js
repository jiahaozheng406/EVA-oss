import * as T from '../../frontend/node_modules/three/build/three.module.js';
import { OrbitControls } from '../../frontend/node_modules/three/examples/jsm/controls/OrbitControls.js';
import { toCreasedNormals } from '../../frontend/node_modules/three/examples/jsm/utils/BufferGeometryUtils.js';

export function bytes(text) {
  const raw = atob(text), a = new Uint8Array(raw.length);
  for (let i = 0; i < a.length; ++i) a[i] = raw.charCodeAt(i);
  return a;
}

const V = (...p) => new T.Vector3(...p);
const unit = x => x * .001;
const palette = [0x318ae9,0x16b8a6,0x9363d6,0x317eb0];
const lamps = [0xef5b50,0x3abd78,0x4082f7];
const metal = (color, options={}) => new T.MeshStandardMaterial({color,metalness:.05,roughness:.55,...options});
const flat = (color, options={}) => new T.MeshBasicMaterial({color,...options});
const box = (x,y,z) => new T.BoxGeometry(x,y,z);
const disk = (r,h) => new T.CylinderGeometry(r,r,h,56).rotateX(Math.PI/2);
function mesh(parent,geometry,material,xyz=[0,0,0]) {
  let obj=new T.Mesh(geometry,material);
  obj.castShadow=material.isMeshStandardMaterial && !material.transparent;
  obj.receiveShadow=!!material.isMeshStandardMaterial;
  obj.position.set(...xyz);
  parent.add(obj);
  return obj;
}
function assembly(part){
  const g=new T.BufferGeometry();
  g.setAttribute('position',new T.BufferAttribute(new Float32Array(bytes(part.v).buffer),3));
  g.setIndex(new T.BufferAttribute(new Uint16Array(bytes(part.f).buffer),1));
  return toCreasedNormals(g,.72);
}
function dispose(root){
  root.traverse(p=>{
    if(p.geometry)p.geometry.dispose();
    if(p.material){if(p.material.map)p.material.map.dispose();p.material.dispose();}
  });
  root.clear();
}
function part(parent,p,z,h,mat){
  const [mode,x,y,a,b]=p;
  const g=mode==='box'?box(.002*a,.002*b,h):disk(unit(a),h);
  return mesh(parent,g,mat,[unit(x),unit(y),z]);
}
function paintBlock(item,showMark){
  const group = new T.Group(), h=unit(item.height);
  for (const p of item.parts) part(group,p,-.5*h,h,metal(palette[item.paint]));
  for (const p of item.forbidden) part(group,p,.00006,.0001,metal(0xf4aa3f));
  if(showMark){
    item.marks.forEach(([x,y],i)=>mesh(group,disk(.0044,.0001),metal(i?0xf5fdff:0x192c3c),[unit(x),unit(y),.00017]));
    const [u,v]=item.marks[0].map((x,i)=>(x+item.marks[1][i])*.0005);
    mesh(group,box(.036,.012,.00012),metal(0x182a3d),[u,v,-h-.00012]);
    mesh(group,box(.03,.009,.00012),flat(lamps[item.code]),[u,v,-h-.00024]);
  }
  return group;
}
function outline(item,pose,color,z){
  const group=new T.Group();
  for (const p of item.parts) part(group,p,.00015,.00028,flat(color,{opacity:.34,transparent:true,depthWrite:false}));
  const r=.001*Math.max(item.width,item.length)*.62;
  const arrow=new T.ArrowHelper(V(1,0,0),V(0,0,.0011),r,color,.015,.012);
  group.add(arrow);
  group.position.set(unit(pose[0]),unit(pose[1]),z+.0004);
  group.rotation.z=pose[2]*Math.PI/180;
  return group;
}
function label(text){
  const c=document.createElement('canvas');c.width=512;c.height=96;
  const ctx=c.getContext('2d');ctx.font='bold 66px Arial';ctx.textAlign='center';ctx.fillStyle='#f0f8fc';
  ctx.fillText(text,256,71);
  const m=new T.CanvasTexture(c);m.colorSpace=T.SRGBColorSpace;
  let g=new T.PlaneGeometry(.130,.0244);
  let t=new T.Mesh(g,new T.MeshBasicMaterial({map:m,transparent:true,depthWrite:false}));
  t.rotation.z=-Math.PI/2;
  return t;
}

export function stage(holder,asset) {
  const scene=new T.Scene(),camera=new T.PerspectiveCamera(33,1,.006,6);
  const renderer=new T.WebGLRenderer({antialias:true,alpha:true,preserveDrawingBuffer:true,powerPreference:'high-performance'});
  renderer.setPixelRatio(Math.min(1.8,window.devicePixelRatio||1));
  renderer.shadowMap.enabled=true;renderer.shadowMap.type=T.PCFShadowMap;
  const canvas=renderer.domElement;
  canvas.setAttribute('aria-label','原型六轴机械臂及三吸盘的 3D 运动轨迹');
  holder.appendChild(canvas);
  camera.up.set(0,0,1);
  const ctl=new OrbitControls(camera,canvas);
  ctl.enableDamping=false;ctl.minDistance=.135;ctl.maxDistance=2.7;ctl.maxPolarAngle=1.57;
  const hemi=new T.HemisphereLight(0xf3fbff,0xfff1db,1.50);hemi.position.set(0,0,1);scene.add(hemi);
  const sun=new T.DirectionalLight(0xfffcf4,2.14);
  sun.position.set(-.57,-.69,1.5);sun.castShadow=true;
  Object.assign(sun.shadow.camera,{left:-.72,right:.72,bottom:-.72,top:.72,near:.2,far:3.25});
  sun.shadow.mapSize.set(1536,1536);sun.shadow.bias=-.00014;sun.shadow.normalBias=.00065;scene.add(sun);
  const rim=new T.DirectionalLight(0xc7eaff,.92);
  rim.position.set(.5,.8,.52);scene.add(rim);
  const floor=mesh(scene,box(7,7,.008),metal(0xced9df),[0,0,-.0042]);
  floor.castShadow=false;
  const grid=new T.GridHelper(4,80,0xb6c6d0,0xbfcdd6);grid.rotation.x=Math.PI/2;
  grid.material.transparent=true;grid.material.opacity=.55;scene.add(grid);
  const arm=new T.Group(),dynamic=[],working=new T.Group();scene.add(arm,working);
  const steel=metal(0x677788,{metalness:.46,roughness:.31});
  const shell=metal(0xe1e8ed,{metalness:.13,roughness:.48});
  const mats={steel,shell,teal:metal(0x259b99),metal:metal(0xd2dae1,{metalness:.58,roughness:.31}),seal:metal(0x303f50)};
  const linkMats=[steel,shell,shell,shell,shell,shell,steel];
  for(const [j,link] of asset.links.entries()){
    const mount=new T.Group(),joint=new T.Group();mount.matrixAutoUpdate=false;
    mount.matrix.set(...link.mount);
    (dynamic[j-1]||arm).add(mount);mount.add(joint);dynamic.push(joint);
    mesh(joint,assembly(asset.meshes[link.name]),linkMats[j]);
  }
  const tool=new T.Group();dynamic[6].add(tool);
  for(const p of asset.gripper){
    const [a,b,c]=p.size;
    const geom=p.form==='box'?box(2*a,2*b,2*c):p.form==='sphere'?new T.SphereGeometry(a,20,10):disk(a,2*b);
    const node=mesh(tool,geom,mats[p.style]||steel,p.xyz);
    node.quaternion.set(p.quat[1],p.quat[2],p.quat[3],p.quat[0]);
  }
  const tcp=new T.Object3D();tcp.position.z=asset.tool;tool.add(tcp);
  const rings=asset.cups.map(([x,y,z])=>mesh(tool,new T.TorusGeometry(.0089,.0012,9,38),flat(0x16ffd4),[x,y,z-.0026]));
  const platforms=[];
  for (let j=0;j<2;++j){
    const y=.17*(j?1:-1);
    const deck=new T.Group();
    scene.add(deck);deck.position.set(-.24,y,asset.table);
    const slab=mesh(deck,box(.334,.218,.036),metal(j?0x305c5b:0x344555),[0,0,-.018]);
    platforms.push({deck,slab});
    const top=.00005;
    for (const sign of [-1,1]){
      for(let k=0;k<13;++k)mesh(deck,box(.0013,.004*(k%3===0?2:1),.00011),flat(0x90abae),[-.15+k*.025,sign*.103,top]);
    }
    const sign=j?1:-1;
    mesh(scene,box(.044,.04,.012),metal(0x253641),[-.223,sign*.034,.006]);
    mesh(scene,disk(.014,.0012),metal(0x132e42),[-.223,sign*.034,.0126]);
    mesh(scene,disk(.009,.0003),flat(0x3babb9),[-.223,sign*.034,.0134]);
    const stamp=label(j?'02  PLACE':'01  PICK');
    stamp.position.set(.145,0,top+.00016);deck.add(stamp);
  }
  const marks=asset.tags.map(([x,y,h])=>mesh(scene,disk(.005,h),metal(0xde544a),[x,y,h/2]));
  const preset={
    main:[[-1.05,-.435,.702],[-.169,-.006,.13],35.8],
    side:[[-.39,-1.08,.545],[-.166,-.05,.168],33],
    top:[[-.221,-.018,1.165],[-.168,0,.036],38],
    hand:[[-.28,-.278,.125],[0,0,0],33]
  };
  let view='main',point=V(-.22,0,.2),showTrack=true,armTrace,ghost,run,objects=[],readAt=0;
  let follow=false;
  function fov(){
    camera.fov=preset[view][2]*Math.min(1.7,Math.max(1,1.31/camera.aspect));
    camera.updateProjectionMatrix();
  }
  function draw(){renderer.render(scene,camera);}
  function cam(k){
    view=k;follow=k==='hand';
    const [eye,look]=preset[k];camera.position.set(...eye);
    ctl.target.copy(follow?point:V(...look));
    if(follow)camera.position.add(point);
    fov();ctl.update();draw();
  }
  function size(){
    const w=holder.clientWidth,h=holder.clientHeight;
    if(!w||!h)return;
    renderer.setSize(w,h,false);camera.aspect=w/h;fov();draw();
  }
  ctl.addEventListener('change',draw);
  new ResizeObserver(size).observe(holder);size();cam('main');
  const quat=new T.Quaternion();
  return {
    cam,draw,
    trace(v){showTrack=v;if(armTrace)armTrace.visible=v;draw();},
    reset(rec){
      dispose(working);
      const {deck,slab}=platforms[0],r=rec.ramp;
      deck.position.set(...(r?r.center:[-.24,-.17,asset.table]));
      const q=r?.quat??[1,0,0,0];deck.quaternion.set(q[1],q[2],q[3],q[0]);
      slab.scale.z=r?r.thickness/.036:1;slab.position.z=-(r?.thickness??.036)/2;
      run=rec;const dual=rec.task==='pair';
      objects=run.items.map(item=>paintBlock(item,!dual));
      for(const item of objects)working.add(item);
      const pts=rec.frames.map(s=>V(...s.slice(33,36)));
      armTrace=new T.Line(new T.BufferGeometry().setFromPoints(pts),
        new T.LineBasicMaterial({color:0x008d88,transparent:true,opacity:.94}));
      armTrace.visible=showTrack;working.add(armTrace);
      ghost=new T.Group();working.add(ghost);
      if(dual){
        for(const [i,item] of run.items.entries()){
          if(rec.request.missing&&i===1)continue;
          ghost.add(outline(item,rec.slots[rec.request.mono?i:item.paint],rec.guide?0xff8bd6:palette[item.paint],asset.table));
        }
      }else if(rec.packets[0]?.target){
        ghost.add(outline(run.items[0],rec.packets[0].target,0x8affe1,asset.table));
      }
      readAt=rec.events.find(e=>e.kind==='scan_result')?.t??Infinity;
      marks.forEach(m=>m.visible=['drift','slide','combined'].includes(rec.noise));
    },
    pose(i,w,time){
      const a=run.frames[i],b=run.frames[Math.min(i+1,run.frames.length-1)];
      for(let j=1;j<=6;++j)dynamic[j].rotation.z=a[j]*(1-w)+w*b[j];
      for(const [j,obj] of objects.entries()){
        const start=7+j*7;
        obj.position.set(a[start],a[start+1],a[start+2]).lerp(V(...b.slice(start,start+3)),w);
        obj.quaternion.set(a[start+4],a[start+5],a[start+6],a[start+3]).normalize();
        obj.quaternion.slerp(quat.set(b[start+4],b[start+5],b[start+6],b[start+3]).normalize(),w);
      }
      ghost.visible=run.task!=='sort'||time>=readAt;
      rings.forEach((v,j)=>v.visible=!!a[21+j]);
      armTrace.geometry.setDrawRange(0,i+1);
      arm.updateMatrixWorld(true);
      const p=V().setFromMatrixPosition(tcp.matrixWorld);
      if(follow){camera.position.add(p.clone().sub(point));ctl.target.copy(p);ctl.update();}
      point=p;draw();return p.toArray();
    }
  };
}
