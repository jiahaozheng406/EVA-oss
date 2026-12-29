"""Browser regression: real Three.js, recorded TCP, direct local RPC and training."""

import argparse
import json
import os
import re
import threading
from http.client import HTTPConnection
from pathlib import Path

from playwright.sync_api import sync_playwright

from . import CACHE, OUT, PUBLIC, live
from .dataset import save


def browser(p):
  edge = (
    Path(os.environ.get("PROGRAMFILES(X86)", "C:/Program Files (x86)"))
    / "Microsoft/Edge/Application/msedge.exe"
  )
  args = [
    "--disable-background-networking",
    "--disable-sync",
    "--disable-extensions",
    "--disable-default-apps",
    "--no-first-run",
    "--disable-component-update",
    "--use-angle=d3d11",
  ]
  return p.chromium.launch(
    headless=True, executable_path=str(edge) if edge.is_file() else None, args=args
  )


def stable(page):
  page.locator("#boot").wait_for(state="hidden", timeout=120000)
  page.locator("#busy").wait_for(state="hidden", timeout=120000)
  assert not page.locator("#notice").is_visible(), page.locator(
    "#notice"
  ).text_content()


def validation(server):
  def post(path, body, origin=None, token=None):
    h = HTTPConnection("127.0.0.1", server.server_port, timeout=60)
    head = {
      "Content-Type": "application/json",
      "Origin": origin or "http://" + server.address,
      "X-EVA": token or server.token,
    }
    h.request("POST", path, json.dumps(body), head)
    r = h.getresponse()
    r.read()
    h.close()
    return r.status

  assert len(server.page) < 20_000_000
  assert len(server.archive.keys) >= 1
  before = next(iter(server.archive.keys)).decode("ascii")
  h = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
  h.request("GET", "/record/" + before)
  response = h.getresponse()
  assert response.status == 403
  response.read()
  h.close()
  assert post("/simulate", {}, origin="https://example.org") == 403
  assert post("/simulate", {}, token="denied") == 403
  assert post("/simulate", {"unknown": 1}) == 400
  assert (
    post(
      "/simulate", {"kind": "book", "method": "active", "seed": 1, "source": [0, 0, 0]}
    )
    == 400
  )
  assert (
    post(
      "/train",
      {"epochs": 1000000, "device": "cuda", "name": "bc", "collection": "mixed"},
    )
    == 400
  )
  assert (
    post(
      "/train",
      {"epochs": 20, "device": "cuda", "name": "../../file", "collection": "mixed"},
    )
    == 400
  )
  assert (
    post("/simulate", {"kind": "tin", "method": "act", "seed": 4, "tag": "../file"})
    == 400
  )


def bind(page, errors):
  page.on("pageerror", lambda e: errors.append(str(e)[:160]))
  page.on(
    "console",
    lambda msg: errors.append(msg.text[:160]) if msg.type == "error" else None,
  )


def shot(page, f):
  page.screenshot(path=str(f), timeout=60000)


def compare_runs(page, dest, live_mode=False):
  if not live_mode:
    page.evaluate("evaPick.replay('kit0','outline')")
    page.locator("#guideBtn").click()
    page.locator("#viewTop").click()
    assert page.locator("#magnified svg text").count() == 2
    page.locator("#focusImage .close").click()
    page.evaluate("evaPick.seek(4.16)")
    shot(page, dest / "pattern.png")
    page.locator("#flipGoal").click()
    stable(page)
    assert page.evaluate("evaPick.current().request.flip")
    page.evaluate("evaPick.replay('kit0','outline')")
  page.locator("#compare").click()
  page.locator("#syncBody").wait_for(state="visible", timeout=40000)
  n = page.evaluate(
    "evaPick.dual.records().map(r=>[r.info.feed,r.info.method,r.info.n])"
  )
  assert n[0][0] == n[1][0], n
  assert page.locator("#syncBody canvas").count() == 2
  page.locator("#syncPlay").click()
  page.locator("#syncTime").filter(has_text=re.compile(r"^0\.[1-9]|^[1-9]")).wait_for(
    timeout=10000
  )
  page.locator("#syncPlay").click()
  page.locator("#syncCam").select_option("top")
  page.locator("#syncCam").select_option("main")
  page.evaluate("evaPick.dual.seek(15.9)")
  shot(page, dest / ("compare_live.png" if live_mode else "compare.png"))
  if not live_mode:
    assert n[1][1] == "area", n
    page.locator("#challenger").select_option("outline_single")
    page.wait_for_function(
      "evaPick.dual.records().length>1 && evaPick.dual.records()[1].info.method==='outline_single'"
    )
    page.evaluate("evaPick.dual.seek(11.8)")
    assert "结束" in page.locator("#syncStep1").inner_text()
  page.locator("#ab .close").click()
  assert page.locator("#ab").is_hidden()
  if not live_mode:
    page.locator('[data-layer="top"]').click()
  return n


def trace(page, dest):
  page.evaluate("evaPick.replay('sketch','dial_trim')")
  page.locator("#traceJoint").click()
  page.locator("#jStep").select_option("7")
  page.locator("#jBack").click()
  assert page.locator("#jStep").input_value() == "6"
  assert page.locator("#jInputs tbody tr").count() == 3
  values = page.locator("#jControls tbody tr").evaluate_all(
    "a=>a.map(b=>Array.from(b.cells).map(c=>c.innerText))"
  )
  expected = page.evaluate(
    "evaPick.current().actions[6].slice(0,6).map(x=>x*180/Math.PI)"
  )
  assert (
    len(values) == 6
    and max(abs(float(r[3]) - v) for r, v in zip(values, expected)) <= 0.00051
  )
  shot(page, dest / "six_axes.png")
  page.locator("#jNext").click()
  assert page.locator("#jStep").input_value() == "7"
  assert page.locator("#jInputs tbody tr").count() == 4
  page.locator("#jTrace .close").click()
  page.evaluate("evaPick.replay('sketch','dial_wrist')")
  page.locator("#traceJoint").click()
  assert page.locator("#jControls tbody").inner_text().count("几何逆解") == 5
  page.locator("#jTrace .close").click()
  page.evaluate("evaPick.replay('sketch','dial_rule')")
  page.locator("#traceJoint").click()
  assert page.locator("#jProposals").is_hidden()
  page.locator("#jTrace .close").click()


def moving_test(page, dest, online=False):
  page.locator("#makePiece").click()
  page.locator("#sketchPreset").select_option("jolt_late")
  assert page.locator("#disturbance").input_value() == "late"
  assert page.locator("#sketchMethod").input_value() == "track"
  if online:
    page.locator("#disturbance").select_option("")
    assert page.locator("#sketchMethod").input_value() == "mono"
    page.locator("#disturbance").select_option("late")
    assert page.locator("#sketchMethod").input_value() == "track"
  page.locator("#runDrawing").click()
  stable(page)
  assert page.evaluate(
    "evaPick.current().info.success&&evaPick.current().info.refresh===3"
  )
  page.locator("#showWatch").click()
  assert page.locator("#monGrid .current").inner_text().startswith("预接近后")
  assert page.locator("#monGrid img").count() == 4
  assert page.locator("#monCommand tbody tr").count() == 4
  page.evaluate(
    "Promise.all([...document.querySelectorAll('#monGrid img')].map(i=>i.decode()))"
  )
  shot(page, dest / ("monitor_live.png" if online else "monitor.png"))
  page.locator("#monitorView .close").click()
  page.locator("#compare").click()
  page.locator("#syncBody").wait_for(state="visible", timeout=90000)
  assert page.evaluate("evaPick.dual.records().map(r=>r.info.state)") == [
    "ok",
    "bottom_shape",
  ]
  page.locator("#ab .close").click()
  page.locator("#makePiece").click()
  page.locator("#sketchPreset").select_option("load_trip")
  assert page.locator("#sketchMethod").input_value() == "axis_carry"
  page.locator("#runDrawing").click()
  stable(page)
  assert page.evaluate(
    "evaPick.current().info.state==='ok' && evaPick.current().info.n===16"
  )
  return page.evaluate("evaPick.current().info.carry_deg")


def mono_test(page, dest, online=False):
  page.locator("#makePiece").click()
  page.locator("#sketchPreset").select_option("monoView")
  assert page.locator("#finish").input_value() == "mono"
  assert page.locator("#missingDepth").input_value() == "one"
  assert page.locator("#sketchMethod").input_value() == "mono"
  if online:
    page.locator("#finish").select_option("dual")
    assert page.locator("#dropout").is_hidden()
    page.locator("#finish").select_option("mono")
    assert page.locator("#sketchMethod").input_value() == "mono"
    colors = page.locator('.pixels [data-kind="1"]').evaluate_all(
      "xs=>new Set(xs.map(b=>getComputedStyle(b).backgroundColor)).size"
    )
    assert colors == 1, colors
    shot(page, dest / "mono_editor.png")
  page.locator("#runDrawing").click()
  stable(page)
  assert page.evaluate(
    "evaPick.current().info.extra_views===1 && evaPick.current().info.success===1"
  )
  page.evaluate("evaPick.seek(6.1)")
  page.locator("#showCheck").click()
  assert page.locator("#viewLegs img").count() == 3
  assert (
    page.locator("#viewLegs .warn").count() == 1
    and page.locator("#viewLegs .ok").count() == 2
  )
  page.evaluate(
    "Promise.all([...document.querySelectorAll('#viewLegs img')].map(i=>i.decode()))"
  )
  shot(page, dest / ("mono_verify_live.png" if online else "mono_verify.png"))
  page.locator("#verifyView .close").click()
  page.locator("#guideBtn").click()
  assert "件" in page.locator("#contactText").inner_text()
  shot(page, dest / ("mono_live.png" if online else "mono_pair.png"))
  outcome = page.evaluate(
    "r=>[evaPick.current().info.state,evaPick.current().info.initial_check,evaPick.current().info.check0]"
  )
  page.locator('[data-layer="top"]').click()
  if not online:
    page.evaluate("evaPick.replay('monoDark','mono')")
    assert page.evaluate(
      "evaPick.current().info.state==='bottom_shape' && evaPick.current().info.n===4"
    )
    assert "保持吸附" in page.locator("#judge").inner_text()
    page.evaluate("evaPick.replay('monoLight','mono_color')")
    assert page.evaluate("!evaPick.current().actions.length")
    assert page.locator("#showCheck").is_hidden()
  return outcome


def draw_test(page, dest, online=False):
  page.locator("#makePiece").click()
  assert page.locator("#cells0 button").count() == 81
  assert page.locator("#cells1 button").count() == 81
  assert page.locator("#tile0").input_value() == "猫耳"
  if not online:
    assert page.locator("#cells0 button").first.is_disabled()
    page.locator("#sketchPreset").select_option("sketchCar")
    assert page.locator("#tile0").input_value() == "积木车"
    page.locator("#runDrawing").click()
    stable(page)
    assert page.evaluate("evaPick.current().request.seed===9415005")
    page.evaluate("evaPick.replay('sketch','dial_trim')")
    page.locator("#guideBtn").click()
    page.evaluate("evaPick.seek(10.86)")
    shot(page, dest / "draw_op.png")
    assert page.evaluate("evaPick.current().info.final_overlap>.95")
    assert page.evaluate("evaPick.current().base_actions.length===16")
    page.locator('[data-layer="top"]').click()
    page.evaluate("evaPick.replay('sketchSame','dial_trim')")
    assert "配对不确定" in page.locator("#result").inner_text()
    page.evaluate("evaPick.replay('sketchThin','dial_trim')")
    assert "拒抓" in page.locator("#result").inner_text()
    return
  assert page.locator("#cells1 button").first.is_enabled()
  shot(page, dest / "draw.png")
  page.locator('[data-pen="0"]').click()
  cell = page.locator('#cells0 [data-cell="0"]')
  cell.click()
  assert cell.get_attribute("data-kind") == "0"
  page.locator('[data-pen="2"]').click()
  cell.click()
  assert cell.get_attribute("data-kind") == "2"
  page.locator("#resetTile0").click()
  assert cell.get_attribute("data-kind") == "1"
  page.locator('[data-pen="1"]').click()
  page.locator('#cells0 [data-cell="4"]').click()
  page.locator("#runDrawing").click()
  assert "沿边" in page.locator("#sketchError").inner_text()
  page.locator("#resetTile0").click()
  page.locator('#cells0 [data-cell="2"]').click()
  page.locator("#turn1").fill("-68")
  page.locator("#thick0").fill("32")
  page.locator("#runDrawing").click()
  stable(page)
  page.locator("#sketchDialog").wait_for(state="hidden", timeout=15000)
  status = page.evaluate("""()=>{
    const r=evaPick.current();
    return [r.request.drawings[0][2],r.items[0].height,r.info.n,r.info.state,r.info.delta1,r.info.max_refine];
  }""")
  assert (
    status[:4] == ["1", 32, 16, "ok"]
    and abs(status[4] + 68) < 1
    and status[-1] <= 2.50001
  ), status
  page.locator("#compare").click()
  page.locator("#syncBody").wait_for(state="visible", timeout=70000)
  assert page.evaluate("evaPick.dual.records()[1].info.method==='dial_fixed'")
  page.evaluate("evaPick.dual.seek(10.83)")
  shot(page, dest / "draw_compare.png")
  page.locator("#ab .close").click()
  page.locator("#makePiece").click()
  assert page.locator('#cells0 [data-cell="2"]').get_attribute("data-kind") == "1"
  assert page.locator("#thick0").input_value() == "32"
  page.locator("#sketchDialog .close").click()
  return status


def inspect(page, dest, quick):
  assert page.locator("#fresh").is_hidden()
  names = page.evaluate("evaPick.examples.map(e=>[e.id,e.methods])")
  errors = []
  tested = []
  for key, methods in names:
    for m in methods[:1] if quick else methods:
      page.evaluate("([k,m])=>evaPick.replay(k,m)", [key, m])
      state = page.evaluate("""()=>{
        const r=evaPick.current(),f=r.frames;
        const sample=[];
        for(let i=0;i<=2;i++){
          const v=f[Math.floor((f.length-1)*i/2)],p=evaPick.seek(v[0]);
          sample.push(Math.hypot(...p.map((n,k)=>n-v[33+k]))*1000);
        }
        return [r.info.method,r.info.state,sample,r.info.feed,r.info.n,r.task];
      }""")
      if m != state[0] or state[1] == "unknown":
        raise AssertionError((key, m, state))
      assert page.locator("#commands tbody tr").count() == state[4]
      assert page.locator("#stage canvas").count() == 1
      errors.extend(state[2])
      tested.append([key, *state[:2]])
  assert max(errors) < 0.001
  pair = compare_runs(page, dest)
  ids = {key for key, _ in names}
  if "jolt_late" in ids:
    moving_test(page, dest)
  if "monoView" in ids:
    mono_test(page, dest)
    page.evaluate("evaPick.replay('duo2','mix')")
  if "sketch" in ids:
    draw_test(page, dest)
    trace(page, dest)
  if "slope_tee" in ids:
    page.evaluate("evaPick.replay('slope_tee','slope_grip')")
    page.evaluate("evaPick.seek(1.93)")
    page.locator("#rectBtn").click()
    assert page.locator("#cups circle").count() >= 6
    assert page.evaluate("Math.abs(evaPick.current().info.j5_pick)>7")
    shot(page, dest / "slope.png")
    page.locator("#qualityBtn").click()
    assert "越亮" in page.locator("#contactText").inner_text()
    page.locator('[data-layer="top"]').click()
  if "slope_light" in ids:
    page.evaluate("evaPick.replay('slope_light','slope_stack')")
    assert page.evaluate("evaPick.current().info.vision_source==='region'")
    page.locator("#maskBtn").click()
    assert page.locator("#rgb").is_visible()
    page.locator('[data-layer="top"]').click()
  if "size8119000" in ids:
    page.locator("#atlasNav").click()
    assert page.locator("#sampleRow button").count() == 5
    assert "12.0" in page.locator("#sampleRow button").first.inner_text()
    shot(page, dest / "contacts.png")
    page.locator("#shapeFilter").select_option("hollow")
    page.locator("#poseFilter").select_option("2")
    assert "拒抓" in page.locator("#sampleRow").inner_text()
    page.locator("#contactFilter").select_option("center_act")
    # Each cup is a dark outline and a colored ring at the same coordinates.
    counts = page.locator("#sampleRow svg").evaluate_all("""nodes=>nodes.map(svg=>{
      const rings=[...svg.querySelectorAll('circle')];
      const distinct=new Set(rings.map(x=>[x.cx.baseVal.value,x.cy.baseVal.value].join(',')));
      return [rings.length,distinct.size,rings.every(x=>x.r.baseVal.value>0)];
    })""")
    assert counts == [[6, 3, True]] * 5, counts
    page.locator("#poseFilter").select_option("0")
    page.locator("#shapeFilter").select_option("tee")
    page.locator("#contactFilter").select_option("grasp_act")
    page.locator("#playSize").click()
    stable(page)
    assert page.evaluate("evaPick.current().request.seed===8119000")
  page.evaluate("evaPick.replay(evaPick.examples[0].id)")
  page.evaluate("evaPick.seek(4.60)")
  shot(page, dest / "workspace.png")
  page.locator("#graphSwitch").click()
  assert "力矩" in page.locator("#graphTitle").inner_text()
  page.locator("#graphSwitch").click()
  if page.locator("#snapHistory").is_visible():
    page.locator('[data-photo="0"]').click()
    assert page.locator("#after").is_visible()
    page.locator('[data-photo="1"]').click()
    assert "2" in page.locator("#cameraTitle").inner_text()
    page.locator('[data-photo="auto"]').click()
  page.locator('[data-view="top"]').click()
  page.locator('[data-view="main"]').click()
  page.locator('[data-layer="depth"]').click()
  page.locator("#viewTop").click()
  assert page.locator("#magnified img").is_visible()
  page.locator("#focusImage .close").click()
  page.locator('[data-layer="top"]').click()
  page.locator('[data-tab="scores"]').click()
  choices = page.locator("#domain option").evaluate_all("o=>o.map(e=>e.value)")
  for domain in choices:
    page.locator("#domain").select_option(domain)
    assert "undefined" not in page.locator("#scores").inner_text()
    assert page.locator("#summary tbody tr").count() >= 2
  page.locator("#domain").select_option(choices[0])
  shot(page, dest / "scores.png")
  page.locator(".counterCases button").nth(1).click()
  stable(page)
  assert page.evaluate("evaPick.current().info.route") == 1
  page.locator('[data-tab="train"]').click()
  assert page.locator("#training option").count() >= 9
  page.evaluate("new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))")
  shot(page, dest / "learning.png")
  page.locator('[data-tab="desk"]').click()
  for w, h in ((390, 844), (820, 1060), (1270, 755)):
    page.set_viewport_size({"width": w, "height": h})
    page.evaluate("new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))")
    assert page.evaluate("document.body.scrollWidth<=innerWidth")
    shot(page, dest / f"w{w}.png")
    if "sketch" in ids:
      page.locator("#makePiece").click()
      assert page.evaluate(
        "document.getElementById('sketchDialog').scrollWidth<=document.getElementById('sketchDialog').clientWidth+1"
      )
      if w == 390:
        shot(page, dest / "draw390.png")
      page.locator("#sketchDialog .close").click()
  return dict(
    variants=tested,
    groups=choices,
    max_tcp_mm=max(errors),
    samples=len(errors),
    compared=pair,
  )


def interact(page, root, train):
  assert page.locator("#fresh").is_visible()
  made = (
    draw_test(page, root, True) if page.locator("#makePiece").is_visible() else None
  )
  tracking = None
  if page.evaluate("evaPick.examples.some(v=>v.id==='jolt_late')"):
    tracking = moving_test(page, root, True)
  mono = None
  if page.evaluate("evaPick.examples.some(v=>v.id==='monoView')"):
    mono = mono_test(page, root, True)
  page.locator("#fresh").click()
  page.locator("#task").select_option("pair")
  page.locator("#duoKind").select_option("8")
  assert (
    page.locator("#scale").is_disabled()
    and page.locator("#scale").input_value() == "100"
  )
  page.locator("#seed").fill("8890500")
  page.locator("#first").select_option("0")
  page.locator("#modelSelect").select_option("mix")
  page.locator("#params [type=submit]").click()
  stable(page)
  a = page.evaluate("evaPick.current().info")
  page.locator("#rerun").click()
  stable(page)
  assert page.evaluate("evaPick.current().info.feed") == a["feed"]
  assert a["first"] == a["read_0"] == 0 and a["n"] == 16, a
  page.locator("#swap").click()
  stable(page)
  b = page.evaluate("evaPick.current().info")
  assert b["first"] == b["read_0"] == 1 and b["feed"] == a["feed"] and b["n"] == 16, b
  page.evaluate("evaPick.seek(5.5)")
  shot(page, root / "live.png")
  page.locator("#fresh").click()
  page.locator("#seed").fill("5520002")
  page.locator("#duoKind").select_option("10")
  page.locator("#first").select_option("")
  page.locator("#gap").select_option("0.8")
  page.locator("#modelSelect").select_option("fine")
  page.locator("#params [type=submit]").click()
  stable(page)
  test = page.evaluate("evaPick.current().info")
  assert test["cleared"] == 1 and test["bias_steps"] > 0 and test["success"]
  live_pair = compare_runs(page, root, True)
  page.locator("#fresh").click()
  page.locator("#task").select_option("kit")
  page.locator("#kitList").select_option("0")
  page.locator("#seed").fill("6310000")
  page.locator("#modelSelect").select_option("outline")
  page.locator("#params [type=submit]").click()
  stable(page)
  one = page.evaluate("evaPick.current().info")
  assert one["goal_ok"] and one["success"]
  page.locator("#flipGoal").click()
  stable(page)
  two = page.evaluate("evaPick.current().info")
  assert (
    one["source_feed"] == two["source_feed"]
    and one["goal_feed"] != two["goal_feed"]
    and two["success"]
  )
  page.locator("#fresh").click()
  page.locator("#cue").select_option("missing")
  page.locator("#params [type=submit]").click()
  stable(page)
  assert page.evaluate(
    "evaPick.current().info.state==='template' && !evaPick.current().actions.length"
  )
  page.locator("#fresh").click()
  page.locator("#task").select_option("ramp")
  page.locator("#kind").select_option("cross")
  page.locator("#slope").fill("6")
  page.locator("#azimuth").fill("-113")
  page.locator("#scale").fill("100")
  page.locator("#noise").select_option("light")
  page.locator("#seed").fill("8440340")
  page.locator("#modelSelect").select_option("slope_stack")
  page.locator("#params [type=submit]").click()
  stable(page)
  ramp = page.evaluate("evaPick.current().info")
  assert (
    ramp["success"] and ramp["vision_source"] == "region" and ramp["adapter_calls"] == 3
  )
  page.locator("#fresh").click()
  page.locator("#task").select_option("sort")
  page.locator("#noise").select_option("normal")
  page.locator("#kind").select_option("parcel")
  page.locator("#seed").fill("2510400")
  page.locator("#scale").fill("100")
  page.locator("#code").select_option("2")
  page.locator("#modelSelect").select_option("active")
  page.locator("#manual").check()
  page.locator("#params [type=submit]").click()
  stable(page)
  first = page.evaluate("evaPick.current().info")
  assert first["route"] == 2 and first["n"] == 8, first
  page.locator("#method").select_option("wrist")
  stable(page)
  second = page.evaluate("evaPick.current().info")
  assert second["feed"] == first["feed"] and second["method"] == "wrist"
  page.locator("#method").select_option("net")
  stable(page)
  page.locator("#maskBtn").click()
  assert page.evaluate("evaPick.current().packets[0].classified.startsWith('data:')")
  shot(page, root / "vision.png")
  result = dict(
    dual=[a["state"], b["state"]],
    single=first["state"],
    wrist=second["state"],
    compared=live_pair,
    pattern=[one["state"], two["state"]],
    slope=ramp["state"],
    partial="template",
    fine=test["state"],
    drawing=made,
    mono=mono,
    compensated_degrees=tracking,
  )
  if train:
    page.locator('[data-tab="train"]').click()
    page.locator('#fitForm select[name="collection"]').select_option("mixed")
    page.locator('#fitForm select[name="name"]').select_option("act_fk")
    page.locator('#fitForm select[name="epochs"]').select_option("40")
    page.locator("#fitForm button").click()
    print("Live training entered", flush=True)
    page.locator("#apply").wait_for(state="visible", timeout=1500000)
    shot(page, root / "trained.png")
    page.locator("#apply").click()
    stable(page)
    assert page.evaluate(
      "evaPick.current().model.startsWith('user') && evaPick.current().model.endsWith('/act_fk_31')"
    )
    assert page.evaluate(
      "evaPick.current().info.n===8 && evaPick.current().info.success===1"
    )
    result["retrained"] = page.evaluate(
      "({name:evaPick.current().model,outcome:evaPick.current().info.state})"
    )
  return result


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--preview", action="store_true")
  p.add_argument("--train", action="store_true")
  p.add_argument("--quick", action="store_true")
  a = p.parse_args()
  root = CACHE / ("browser_preview" if a.preview else "browser")
  root.mkdir(parents=True, exist_ok=True)
  loc = CACHE / "preview" if a.preview else PUBLIC
  live.PUBLIC = loc
  errors = []
  with sync_playwright() as b:
    br = browser(b)
    page = br.new_page(viewport={"width": 1440, "height": 992})
    bind(page, errors)
    page.goto((loc / "index.html").as_uri(), timeout=120000)
    stable(page)
    rec = inspect(page, root, a.quick)
    print("Offline checks", len(rec["variants"]), rec["max_tcp_mm"], flush=True)
    page.close()
    with live.Host(0) as server:
      thread = threading.Thread(target=server.serve_forever, daemon=True)
      thread.start()
      try:
        validation(server)
        page = br.new_page(viewport={"width": 1440, "height": 992})
        bind(page, errors)
        page.goto("http://" + server.address + "/", timeout=120000)
        stable(page)
        rec["live"] = interact(page, root, a.train)
        rec["archive"] = dict(
          standalone=(loc / "index.html").stat().st_size,
          live_shell=len(server.page),
          records=len(server.archive.keys),
        )
        assert rec["archive"]["records"] == sum(
          len(example["methods"]) for example in page.evaluate("evaPick.examples")
        )
        page.close()
      finally:
        server.shutdown()
        thread.join(15)
    rec["browser"] = br.version
    br.close()
  assert not errors, errors
  save(root / "checks.json", rec)
  if not a.preview and not a.quick:
    save(OUT / "browser.json", rec)
  print(rec["live"], flush=True)


if __name__ == "__main__":
  main()
