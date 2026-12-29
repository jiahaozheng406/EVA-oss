"""Export a side-by-side, time-locked movie from evaluated EVA simulations."""

import argparse
import hashlib
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np
from playwright.sync_api import sync_playwright

from . import CACHE, OUT, PUBLIC
from .dataset import save
from .ui_check import bind, browser, stable

DEST = OUT / "EVA-六轴联动对照.mp4"
DIR = CACHE / "compare_film"
RATE = 25
SPEED = 1.5
CASES = [
  (
    "size8119000",
    "grasp_act",
    "center_act",
    "尺寸变化与吸点选择",
    "T 形拼片 · 84%",
    "小尺寸拼片的下半段较窄。左侧将吸点沿物体坐标系的 Y 轴移动 12 mm，右侧直接对准质心。",
  ),
  (
    "slope_book",
    "slope",
    "hold5",
    "倾斜托盘上的笔记本",
    "托盘倾角 9.5°",
    "深度图给出表面法向。左侧取物时第 5 轴调至 9.38°，右侧去掉这一轴的补偿，接触力超限后停止。",
  ),
  (
    "slope_light",
    "slope_stack",
    "slope",
    "强光下的十字积木",
    "识别失败复现 · 6°",
    "两侧使用同一张受反光干扰的图像。左侧复核方向点所在区域后继续取放，右侧无法确定朝向。",
  ),
  (
    "kit0",
    "outline",
    "area",
    "按目标图拼放两件物体",
    "等面积的 T 形和 L 形",
    "每取一件都重新拍照。左侧按轮廓配对，右侧只比较面积，两个拼片被送到了彼此的目标位置。",
  ),
  (
    "load_offset",
    "fine",
    "trim",
    "紧邻食品罐的试提控制",
    "碰撞复现 · 间隔 0.8 mm",
    "在这组故障复现中，编码器反馈补偿使首次试提的最大横移由 0.96 mm 降至 0.67 mm。",
  ),
]
CSS = """
html,body{overflow:hidden!important;scrollbar-gutter:auto!important}
.inset{position:absolute;width:142px;right:14px;top:14px;border:2px solid white;border-radius:10px;overflow:hidden;text-align:center;box-shadow:0 3px 13px #001c2324;color:white;font-size:15px;line-height:29px;background:#143245}
.inset svg{display:block;width:100%;height:138px;background:#333}
.jointRead b{color:#00887c;font-size:15px;margin-right:5px}
.jointRead{display:flex;justify-content:space-between;font:19px/30px Consolas;color:#183e55}
#ab{outline:none;max-height:100%;max-width:100%;width:1600px;height:900px;border-radius:0;margin:0;padding:0 44px;background:#eff4f6;overflow:hidden}
#ab>.caption,#ab .syncControls,#syncBody>p,.bar{display:none}
#topFilm{height:124px;display:flex;align-items:center;gap:28px;color:#102d3e}
#topFilm>strong{font-size:35px;letter-spacing:.01em}
#topFilm>b{font:700 23px Consolas;color:#00796e;border-right:1px solid #aec7c9;padding-right:24px;letter-spacing:.03em}
#topFilm>span{color:#486574;font-size:22px}
#topFilm>em{font:18px Consolas;letter-spacing:.04em;color:#106766;margin-left:auto}
#syncBody .syncRooms{gap:24px}
.syncPane{background:white;border:1px solid #cbdbdf;border-radius:17px}
.syncPane>.caption,.syncPane>[id^="syncMeta"]{padding:17px 22px;line-height:30px;font-size:23px}
.syncPane>[id^="syncMeta"]{font-size:20px;color:#315468;font-variant-numeric:tabular-nums}
.syncStage{aspect-ratio:auto;height:483px}
.syncStage>span,.syncStage>small{font-size:18px;padding:8px 12px;left:16px}
.syncStage>span{top:15px}.syncStage>small{bottom:15px;font:16px Consolas}
#bottomFilm{height:149px;display:flex;gap:24px;align-items:center;color:#183d4d;font-size:24px}
#bottomFilm>b{white-space:nowrap;color:#07756d;font:600 20px Consolas;padding:6px 15px 6px 0;border-right:1px solid #aec7c9}
#bottomFilm>div{position:absolute;bottom:23px;width:calc(100% - 88px);height:5px;border-radius:5px;background:#d7e5ea}
#bottomFilm i{display:block;transform-origin:left;height:100%;background:#00887c;border-radius:5px}
"""
JS = """()=>{
  const $=s=>document.querySelector(s);
  $('#ab').insertAdjacentHTML('afterbegin','<div id="topFilm"><b></b><strong></strong><span></span><em>MuJoCo　/　1.5×</em></div>');
  $('#ab').insertAdjacentHTML('beforeend','<div id="bottomFilm"><b></b><span></span><div><i></i></div></div>');
  let cache=[];
  window.cue=([id,c])=>{
    const records=evaPick.dual.records();
    $('#topFilm>b').textContent='EVA   /   0'+id;
    $('#topFilm>strong').textContent=c[3];
    $('#topFilm>span').textContent=c[4];
    $('#bottomFilm>b').textContent='#'+records[0].seed;
    $('#bottomFilm>span').textContent=c[5];
    cache=records.map((r,i)=>{
      const meta=$('#syncMeta'+i),status=$('#syncStatus'+i),pane=$('#syncView'+i).parentElement;
      const inset=pane.querySelector('.inset')||document.createElement('section');
      inset.className='inset';pane.append(inset);
      const v=r.packets[0], guide=r.guide?.image;
      const rings=!guide&&v.px?v.px.map(([x,y])=>'<circle cx="'+x+'" cy="'+y+'" r="'+v.radius+'" stroke="#003238" stroke-width="8" fill="none"/><circle cx="'+x+'" cy="'+y+'" r="'+v.radius+'" stroke="#edff9c" stroke-width="4" fill="none"/>').join(''):'';
      const region=guide||r.task==='pair'?'0 0 384 384':'65 65 254 254';
      inset.innerHTML='<svg viewBox="'+region+'"><image x="0" y="0" width="384" height="384" href="'+(guide||v.top)+'"/>'+rings+'</svg>'+(guide?'目标图像':rings?'初始吸点':'初始图像');
      return [meta,status,meta.innerHTML,status.textContent,status.className];
    });
    return records.map(r=>[r.info.method,r.frames.at(-1)[0],r.info.feed,r.seed,r.info.state]);
  };
  window.syncShot=([time,duration])=>{
    evaPick.dual.seek(time);
    evaPick.dual.records().forEach((r,i)=>{
      const [meta,status,original,outcome,cl]=cache[i],end=r.frames.at(-1)[0];
      const f=r.frames;
      if(time>=end-.00001){
        meta.innerHTML=original;
        status.textContent=outcome;status.className=cl;
        return;
      }
      status.textContent='运行中';status.className='';
      const k=Math.max(0,f.findLastIndex(v=>v[0]<=time)),a=f[k],b=f[k+1]||a;
      const w=(time-a[0])/Math.max(1e-6,b[0]-a[0]);
      meta.innerHTML='<section class="jointRead">'+a.slice(1,7).map((v,j)=>'<span><b>J'+(j+1)+'</b>'+((v+w*(b[j+1]-v))*180/Math.PI).toFixed(1)+'°</span>').join('')+'</section>';
    });
    $('#bottomFilm i').style.transform='scaleX('+Math.min(1,time/duration)+')';
    return document.querySelector('#bottomFilm').getBoundingClientRect().bottom;
  };
}"""


def check(path, frames):
  stream = cv2.VideoCapture(str(path))
  assert stream.isOpened()
  assert abs(stream.get(cv2.CAP_PROP_FPS) - RATE) < 1e-4
  samples = []
  n = 0
  while True:
    ok, v = stream.read()
    if not ok:
      break
    assert v.shape == (900, 1600, 3)
    if n % 5 == 0:
      frame = cv2.resize(v[194:674], (160, 48), interpolation=cv2.INTER_AREA)
      assert all(chunk.std() > 14 for chunk in np.hsplit(frame, 2))
      samples.append(frame.astype(float))
    n += 1
  stream.release()
  assert n == frames
  movement = np.abs(np.diff(samples, axis=0)).mean(axis=(1, 2, 3))
  assert np.count_nonzero(movement > 0.4) > len(movement) * 0.45
  return dict(
    frames=n,
    checked_pairs=len(samples),
    seconds=n / RATE,
    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
  )


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--frames", action="store_true")
  p.add_argument("--preview", action="store_true")
  a = p.parse_args()
  DIR.mkdir(parents=True, exist_ok=True)
  src = (CACHE / "preview" if a.preview else PUBLIC) / "index.html"
  stream = None
  errors = []
  log = []
  count = 0
  with sync_playwright() as pw:
    br = browser(pw)
    page = br.new_page(viewport={"width": 1600, "height": 900})
    bind(page, errors)
    page.goto(src.as_uri(), timeout=120000)
    stable(page)
    page.add_style_tag(content=CSS)
    page.evaluate(JS)
    if not a.frames:
      if DEST.exists():
        raise FileExistsError(DEST)
      stream = subprocess.Popen(
        [
          imageio_ffmpeg.get_ffmpeg_exe(),
          "-hide_banner",
          "-loglevel",
          "error",
          "-f",
          "image2pipe",
          "-framerate",
          str(RATE),
          "-vcodec",
          "mjpeg",
          "-i",
          "pipe:0",
          "-an",
          "-c:v",
          "libx264",
          "-pix_fmt",
          "yuv420p",
          "-crf",
          "16",
          "-threads",
          "3",
          "-preset",
          "veryfast",
          "-movflags",
          "+faststart",
          str(DEST),
        ],
        stdin=subprocess.PIPE,
      )
    try:
      for index, case in enumerate(CASES, start=1):
        page.evaluate("([k,m])=>evaPick.replay(k,m)", case[:2])
        page.evaluate("evaPick.dual.open()")
        assert page.locator("#syncBody").is_visible()
        metadata = page.evaluate("arg=>cue(arg)", [index, case])
        assert [x[0] for x in metadata] == list(case[1:3]), metadata
        assert metadata[0][2:4] == metadata[1][2:4]
        assert metadata[0][-1] == "ok" and metadata[1][-1] != "ok"
        duration = max(v[1] for v in metadata)
        page.evaluate(
          "new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))"
        )
        ticks = round(duration * RATE / SPEED)
        tail = round(RATE * 1.6)
        log.append(
          dict(
            id=case[0],
            caption=case[3:],
            frame=count,
            length=ticks + tail,
            runs=metadata,
          )
        )
        for n in range(ticks + 1) if stream else [round(ticks * 0.24), ticks]:
          bottom = page.evaluate("arg=>syncShot(arg)", [duration * n / ticks, duration])
          assert 830 < bottom <= 900, bottom
          jpg = page.screenshot(type="jpeg", quality=95, timeout=60000)
          if stream:
            for _ in range(1 if n < ticks else tail):
              stream.stdin.write(jpg)
              count += 1
          else:
            (DIR / f"{index}_{n}.jpg").write_bytes(jpg)
        print(case[0], count, flush=True)
        page.evaluate("document.querySelector('#ab').close()")
        page.evaluate(
          "new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))"
        )
    finally:
      if stream:
        stream.stdin.close()
        if stream.wait(timeout=200):
          raise ValueError("Encoding error")
      br.close()
  assert not errors, errors
  if not a.frames:
    result = check(DEST, count)
    save(OUT / "compare_film.json", dict(**result, rate=RATE, speed=SPEED, items=log))
    print(result, flush=True)


if __name__ == "__main__":
  main()
