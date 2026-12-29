"""H.264 visual replay, using the actual simulator trajectory archives."""

import argparse
import subprocess

import cv2
import imageio_ffmpeg
from playwright.sync_api import sync_playwright

from . import CACHE, HERE, OUT
from .dataset import load, save
from .export import bundle, one
from .ui_check import browser, stable

DIR = CACHE / "cinema"
DEST = OUT / "EVA-六轴视觉取放.mp4"
RATE = 25
SPEED = 1.25


def menu():
  return [
    one("learn", "异形拼片", dict(kind="tee", seed=1710002, scale=0.9), "grasp_act"),
    one("before", "补训前", dict(seed=3941100, pair=2, scale=0.92), "active"),
    one("after", "补训后", dict(seed=3941100, pair=2, scale=0.92), "mix"),
    one("food", "食品包装", dict(seed=8890500, pair=8, scale=1.0), "mix"),
    one(
      "pickRed",
      "底色分拣",
      dict(kind="parcel", scale=1.0, seed=2510400, code=0),
      "active",
    ),
    one(
      "pickBlue",
      "底色分拣",
      dict(kind="parcel", scale=1.0, seed=2510400, code=2),
      "active",
    ),
    one("thin", "拒抓", dict(seed=3951137, kind="narrow", scale=1.0), "active"),
  ]


LABELS = [
  [
    "异形拼片的三点吸附",
    "未见形状",
    "T 形拼片",
    "物体表面热图由视觉网络预测。模型给三吸盘组合排序，再由 ACT 预测六轴动作。",
    "热图越亮，预测密封条件越好",
  ],
  [
    "同一场景  /  补训前",
    "仅用单件示范训练",
    "先取青色，再取蓝色",
    "相框与双圆收纳盒没有定位标记。先取双圆盒，再拍照取相框。虚线圈为接触时的吸盘投影。",
    "第二次取物前重新观察台面",
  ],
  [
    "同一场景  /  补训后",
    "加入双件示范",
    "物体位置和顺序保持不变",
    "联合训练增加了 574 条取放示范。第一件留在目标区，机械臂返回后再取另一件。",
    "同一场景 · 两次连续取放",
  ],
  [
    "食品包装的连续归位",
    "YCB 标称尺寸与质量",
    "金枪鱼罐与布丁盒",
    "圆罐 171 克，纸盒 187 克。采用简化的平面外形，无定位点。圆罐只检查落点。",
    "按颜色选取 · 在手复核",
  ],
  [
    "读取底色，决定落点",
    "条件分拣  /  第一组",
    "先抓取，再读取底面",
    "将纸盒倾转至读色相机。获取底图前，控制器接收不到目的地。",
    "等待底部图像",
  ],
  [
    "只改变底色，目标随之改变",
    "条件分拣  /  第二组",
    "同一纸盒，同一起始位置",
    "前四步六轴指令保持相同。读取新颜色后，再预测转向和放置动作。",
    "等待底部图像",
  ],
  [
    "没有足够的接触面时",
    "拒抓测试",
    "细长书签",
    "三个吸盘必须同时密封。可用区域太窄时，系统在执行取物动作前停止。",
    "无安全吸点 · 未下发抓取指令",
  ],
]


INIT = """()=>{
  const h=document.createElement('div'); h.id='filmHead';
  h.innerHTML='<b>EVA</b><strong></strong><i></i><span>六轴联动　/　MuJoCo 仿真　/　1.25×</span>';
  document.body.prepend(h);
  const card=document.createElement('article');card.id='filmCard';card.className='card';
  card.innerHTML='<small></small><strong></strong><p></p><div></div>';
  document.querySelector('aside').append(card);
  const badge=document.createElement('div');badge.id='tcpTag';
  document.querySelector('#scene').append(badge);
  window.filmUI=(index,time,duration,text)=>{
    const r=evaPick.current(),info=r.info,ended=time>=duration-.001;
    evaPick.seek(time);
    if(index===0&&document.querySelector('#qualityBtn').classList.contains('active')===false)document.querySelector('#qualityBtn').click();
    const phase=r.frames[r.frames.findLastIndex(x=>x[0]<=time)]?.[21]?'三点吸附中':'真空关闭';
    h.querySelector('strong').textContent=text[0];
    h.querySelector('i').textContent='0'+(index+1)+'  /  07';
    h.style.setProperty('--fill',100*(index+time/duration)/7+'%');
    card.querySelector('small').textContent=text[1];card.querySelector('strong').textContent=text[2];card.querySelector('p').textContent=text[3];
    const status=card.querySelector('div');
    const read=r.events.find(e=>e.kind==='scan_result');
    const tagged=r.task==='sort'&&read&&time>=read.t;
    status.textContent=tagged?(['红','绿','蓝'][info.route]+'色标签 · 目标朝向 '+info.target_yaw.toFixed(0)+'°'):text[4];
    if(ended){
      status.textContent=info.success?(r.task==='pair'?'最大偏差 ':'落点误差 ')+info.placement_mm.toFixed(2)+' mm  /  '+info.angle_deg.toFixed(2)+'°':index===6?text[4]:'第二件三点密封失败';
    }
    status.className=ended&&!info.success?'error':'';
    badge.textContent=ended?(info.success?'放置完成':index===6?'拒绝取物':'在接触检查时停止'):phase;
    badge.className=ended&&!info.success?'warn':'';
  };
}"""


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--frames", action="store_true")
  p.add_argument("--refresh", action="store_true")
  args = p.parse_args()
  cv2.setNumThreads(1)
  bundle(DIR / "index.html", menu(), {}, DIR, args.refresh)
  records = load(DIR / "log.json")
  assert [r["state"] for r in records.values()] == [
    "ok",
    "edge",
    "ok",
    "ok",
    "ok",
    "ok",
    "no_seal",
  ], records
  proc = None
  timeline = []
  frame_no = 0
  errors = []
  with sync_playwright() as p:
    br = browser(p)
    page = br.new_page(viewport={"width": 1600, "height": 900})
    page.on("pageerror", lambda e: errors.append(str(e)[:140]))
    page.goto((DIR / "index.html").as_uri(), timeout=120000)
    stable(page)
    page.add_style_tag(content=(HERE / "web" / "film.css").read_text(encoding="utf8"))
    page.evaluate(INIT)
    page.evaluate("new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))")
    if not args.frames:
      if DEST.exists():
        raise FileExistsError(DEST)
      proc = subprocess.Popen(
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
      for i, (case, description) in enumerate(zip(menu(), LABELS)):
        page.evaluate("([k,m])=>evaPick.replay(k,m)", [case["id"], case["methods"][0]])
        end = page.evaluate("evaPick.current().info.seconds")
        play_count = round(end / SPEED * RATE)
        pad = round(RATE * (2.6 if i == 6 else 1.35))
        timeline.append(
          dict(
            case=case["id"],
            method=case["methods"][0],
            frame=frame_no,
            end=end,
            frames=play_count + pad,
          )
        )
        shots = range(play_count + 1) if proc else [int(0.38 * play_count), play_count]
        for j in shots:
          t = min(end, j * end / max(play_count, 1))
          page.evaluate("a=>filmUI(...a)", [i, t, end, description])
          page.evaluate(
            "Promise.all([...document.querySelectorAll('#images img:not([hidden])')].map(x=>x.decode()))"
          )
          data = page.screenshot(type="jpeg", quality=95, timeout=90000)
          if not proc:
            (DIR / (case["id"] + f"_{j}.jpg")).write_bytes(data)
          else:
            for _ in range(1 if j < play_count else pad):
              proc.stdin.write(data)
              frame_no += 1
        print(i + 1, case["id"], frame_no, flush=True)
    finally:
      if proc:
        proc.stdin.close()
        if proc.wait(timeout=200):
          raise ValueError("Video encoding error")
      br.close()
  if errors:
    raise ValueError(errors)
  if not args.frames:
    save(
      OUT / "film.json",
      dict(
        fps=RATE,
        speed=SPEED,
        frames=frame_no,
        length=frame_no / RATE,
        cases=timeline,
        sources=records,
      ),
    )


if __name__ == "__main__":
  main()
