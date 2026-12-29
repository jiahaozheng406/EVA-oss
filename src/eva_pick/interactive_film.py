"""Capture two live, paired local simulations from the actual drawing editor."""

import argparse
import gzip
import json
import subprocess
import threading

import cv2
import imageio_ffmpeg
import numpy as np
from playwright.sync_api import sync_playwright

from . import CACHE, HERE, OUT, live
from .compare_film import RATE, check
from .dataset import save
from .film import INIT
from .ui_check import bind, browser, stable

DEST = OUT / "EVA-自绘与同色抓取.mp4"
DIR = CACHE / "interactive_film"

# Use the same time as the physics trace. The two form submissions run locally;
# the browser only seeks after a complete simulation has been returned.
PANELS = [
  (
    "同色拼片的定位与抓取",
    "01  /  04",
    "两件均无定位标记",
    "先取心形拼片",
    "相机从深度图中分离物体，再按目标轮廓配对。比较三只吸盘到边缘的距离，优先取余量较大的拼片。",
  ),
  (
    "在手轮廓复核与转向",
    "02  /  04",
    "下方相机 · 缺失右半幅",
    "切换观察视角",
    "预计轮廓与实测深度的交并比低于 84% 时，先保持吸附，再用另一视角复核。通过后才能转运。",
  ),
  (
    "避开已放物体，再取第二件",
    "03  /  04",
    "新一轮取放 · 重新观测",
    "猫耳拼片逆时针转 90°",
    "第一件落稳后重新拍照，估计吸点与朝向。ACT 分块预测六轴角度与真空开关。",
  ),
  (
    "两个视角都缺失一半深度",
    "04  /  04",
    "对照实验 · 起始画面相同",
    "复核失败时保持吸附",
    "布局、模型和前四步关节指令不变。仅让第二视角也缺失半幅深度，观察机械臂会不会继续放置。",
  ),
]
PLAY = """([time,panel,details,cam,layer])=>{
  const $=s=>document.querySelector(s);
  const r=evaPick.current(), v=r.info;
  if(cam)evaPick.cam(cam);
  if(layer)$('[data-layer="'+layer+'"]').click();
  evaPick.seek(time);
  const f=r.frames.findLast(row=>row[0]<=time);
  const held=f[21]>.5;
  const end=r.frames.at(-1)[0];
  const done=time>=end-.0001;
  const bad=panel===3;
  const head=$('#filmHead'), card=$('#filmCard'), badge=$('#tcpTag');
  head.querySelector('strong').textContent=details[0];
  head.querySelector('i').textContent=details[1];
  head.querySelector('span').textContent='EVA 六轴联动　/　MuJoCo 仿真　/　1×';
  head.style.setProperty('--fill',100*(bad?.8+.2*time/end:.8*time/end)+'%');
  card.querySelector('small').textContent=details[2];
  card.querySelector('strong').textContent=details[3];
  card.querySelector('p').textContent=details[4];
  const at=card.querySelector('div'), percent=n=>(n*100).toFixed(1)+'%';
  const checks=r.packets[0].checks, read=r.events.find(e=>e.kind==='scan_result').t;
  at.className=bad&&done?'error':'';
  if(done&&!bad)at.textContent='两件归位　最大落点误差 '+v.placement_mm.toFixed(2)+' mm';
  else if(panel===2)at.textContent='已按轮廓配对　/　第二件';
  else if(time>=read)at.textContent='深度核验　'+percent(checks[0].ratio)+' → '+percent(checks[1].ratio);
  else if(panel===1||bad)at.textContent='通过条件　交并比 ≥ 84%';
  else at.textContent='心形拼片　/　目标顺时针转 72°';
  badge.textContent=done?(bad?'保持吸附 · 停止转运':'两件放置完成'):held?'三点吸附中':'真空关闭';
  badge.className=bad&&done?'warn':'';
  return {floor:Math.max(card.getBoundingClientRect().bottom,$('.play').getBoundingClientRect().bottom),
      overflow:card.scrollHeight-card.clientHeight};
}"""


def encode(dest):
  return subprocess.Popen(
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
      "2",
      "-preset",
      "veryfast",
      "-movflags",
      "+faststart",
      str(dest),
    ],
    stdin=subprocess.PIPE,
  )


def record(page, archive, stream):
  for name in ("film.css", "interactive.css"):
    page.add_style_tag(content=(HERE / "web" / name).read_text(encoding="utf8"))
  page.evaluate(INIT)
  page.evaluate("evaPick.pause()")
  count = 0
  log = {}
  labels = []

  def snap(key, hold=1):
    nonlocal count
    if key:
      page.evaluate(
        "new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))"
      )
      overflow = page.evaluate(
        "[...document.querySelectorAll('dialog[open]')].map(e=>[e.id,e.scrollWidth-e.clientWidth,e.scrollHeight-e.clientHeight])"
      )
      assert all(w <= 1 and h <= 1 for _, w, h in overflow), overflow
      labels.append([key, count])
    img = page.screenshot(type="jpeg", quality=95, timeout=90000)
    if stream:
      for _ in range(hold):
        stream.stdin.write(img)
    elif key:
      (DIR / (key + ".jpg")).write_bytes(img)
    count += hold

  def click(key):
    page.evaluate("(id)=>document.querySelector(id).click()", key)

  def verify_run(key):
    stable(page)
    page.locator("#sketchDialog").wait_for(state="hidden", timeout=30000)
    page.evaluate("evaPick.pause()")
    got = page.evaluate("""()=>{const r=evaPick.current();return {feed:r.info.feed,
      request:r.request, model:r.model,state:r.info.state,actions:r.actions,ends:r.frames.at(-1)[0],
      events:r.events, overlap:r.info.final_overlap,placement:r.info.placement_mm,
      first:r.info.first, checks:r.packets.map(p=>p.checks.map(v=>v.ratio))};}""")
    truth = json.loads(gzip.decompress(archive.get(key)))
    assert got["feed"] == truth["info"]["feed"] and got["model"] == truth["model"]
    assert got["state"] == truth["info"]["state"] and got["first"] == 1
    assert got["request"]["drawings"] == truth["request"]["drawings"]
    np.testing.assert_allclose(got["actions"], truth["actions"], atol=2e-6, rtol=0)
    log[key] = got
    return got["ends"]

  def take(t, panel, cam="", layer=""):
    sizes = page.evaluate(PLAY, [t, panel, PANELS[panel], cam, layer])
    assert sizes["floor"] <= 900 and sizes["overflow"] <= 1, sizes

  def segment(name, start, end, panel, cam, layer):
    print(name, count, flush=True)
    n = round(end * RATE) - round(start * RATE)
    ids = range(n) if stream else [0, n // 2, n - 1]
    for i in ids:
      take(
        start + (end - start) * i / n,
        panel,
        cam if not i else "",
        layer if not i else "",
      )
      key = name + str(i) if i in (0, n // 2, n - 1) else ""
      snap(key)

  # Redraw the heart through the very same pointer/keyboard editor as the user.
  click("#makePiece")
  page.locator("#sketchPreset").select_option("monoView")
  cells = '#cells1 [data-kind="1"]'
  active = page.locator(cells).evaluate_all("a=>a.map(x=>+x.dataset.cell)")
  assert len(active) == 49
  click('[data-pen="0"]')
  page.locator(cells).evaluate_all("xs=>xs.forEach(b=>b.click())")
  click('[data-pen="1"]')
  assert page.locator(cells).count() == 0
  snap("draw_empty", 14)
  for y in range(1, 9):
    page.evaluate(
      """ids=>ids.forEach(i=>document.querySelector('#cells1 [data-cell="'+i+'"]').click())""",
      [i for i in active if i // 9 == y],
    )
    snap("draw_" + str(y), 6 if y < 8 else 37)
  assert page.locator(cells).count() == 49
  click("#runDrawing")
  duration = verify_run("monoView_mono")
  segment("pick", 0, 3.16, 0, "main", "top")
  take(3.16, 1)
  click("#traceJoint")
  page.locator("#jStep").select_option("3")
  assert page.locator("#jControls tbody tr").count() == 6
  snap("trace", 90)
  click("#jTrace .close")
  segment("scan", 3.16, 4.36, 1, "side", "top")
  take(4.36, 1)
  click("#showCheck")
  page.evaluate(
    "Promise.all([...document.querySelectorAll('#viewLegs img')].map(i=>i.decode()))"
  )
  # Only show the first observation in this time slice.
  page.add_style_tag(
    content="#verifyView.inProgress #viewLegs section:nth-child(2),#verifyView.inProgress #verifyOutcome{display:none}"
  )
  page.evaluate("document.getElementById('verifyView').classList.add('inProgress')")
  snap("read1", 70)
  click("#verifyView .close")
  page.evaluate("document.getElementById('verifyView').classList.remove('inProgress')")
  segment("drop", 4.36, 8.53, 1, "main", "guide")
  segment("cat", 8.53, 11.64, 2, "main", "quality")
  segment("wrist", 11.64, 13.12, 2, "side", "top")
  segment("turn", 13.12, 15.2, 2, "main", "guide")
  segment("done", 15.2, duration, 2, "top", "top")
  take(duration, 2)
  snap("placed", 37)
  click("#makePiece")
  page.locator("#missingDepth").select_option("both")
  snap("both", 26)
  click("#runDrawing")
  stop = verify_run("monoDark_mono")
  a, b = log.values()
  assert a["feed"] == b["feed"] and b["actions"] == a["actions"][:4]
  segment("hold", 0, stop, 3, "main", "top")
  take(stop, 3)
  click("#showCheck")
  page.evaluate(
    "Promise.all([...document.querySelectorAll('#viewLegs img')].map(i=>i.decode()))"
  )
  snap("blocked", 55)
  click("#verifyView .close")
  take(stop, 3)
  snap("stop", 39)
  return count, log, labels


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--frames", action="store_true")
  a = p.parse_args()
  cv2.setNumThreads(1)
  DIR.mkdir(parents=True, exist_ok=True)
  target = DIR / "interactive.mp4"
  if not a.frames and (target.exists() or DEST.exists()):
    raise FileExistsError(target)
  errors = []
  with sync_playwright() as pw, live.Host(0) as server:
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    br = browser(pw)
    stream = None
    try:
      page = br.new_page(viewport={"width": 1600, "height": 900})
      bind(page, errors)
      page.goto("http://" + server.address + "/", timeout=120000)
      stable(page)
      if not a.frames:
        stream = encode(target)
      count, log, labels = record(page, server.archive, stream)
    finally:
      br.close()
      server.shutdown()
      th.join(15)
      if stream:
        stream.stdin.close()
        if stream.wait(timeout=200):
          raise ValueError("Encoding error")
  assert not errors, errors
  if not a.frames:
    result = check(target, count)
    save(
      OUT / "interactive_film.json",
      dict(**result, rate=RATE, speed=1, simulations=log, cuts=labels),
    )
    target.rename(DEST)
    print(result, flush=True)


if __name__ == "__main__":
  main()
