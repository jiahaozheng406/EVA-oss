"""Offline replay bundle. --preview writes an intermediate page under the workspace cache."""

import argparse
import gzip
import json
import subprocess

import cv2
import numpy as np

from eva_twin import ROOT

from . import CACHE, HERE, OUT, PUBLIC, atlas
from .bench import ROOT as SAMPLE
from .capture import Lab, b64, encode, model, pack
from .dataset import fingerprint, load, read, save
from .objects import ID, KINDS, NEG, NOVEL
from .pair_scene import DUOS
from .stencil import KITS
from .study import charts, check_colors, group

PREVIEW = CACHE / "preview"
FINAL = CACHE / "release"


def one(id_, title, spec, *methods):
  return dict(id=id_, title=title, request=spec, methods=list(methods))


def colors():
  return [
    one(
      "color" + str(code),
      "同物异色 · " + label + "标纸盒",
      dict(seed=2510400, kind="parcel", scale=1.0, code=code),
      "active",
    )
    for code, label in enumerate("红绿蓝")
  ]


def ramps():
  return [
    one(
      "slope_light",
      "斜面强光 · 十字积木",
      dict(
        seed=8440340, kind="cross", slope=6.0, azimuth=-113.0, scale=1.0, noise="light"
      ),
      "slope_stack",
      "slope",
      "slope_adapt",
      "slope_check",
      "slope_check_rule",
    ),
    one(
      "slope_tee",
      "斜面到平桌 · T 形拼片 9°",
      dict(seed=9145009, kind="tee", slope=9.0, azimuth=109.0, scale=0.97),
      "slope_grip",
      "slope",
      "hold5",
      "slope_rule",
      "level",
    ),
    one(
      "slope_book",
      "斜面到平桌 · 笔记本 9.5°",
      dict(seed=8410633, kind="book", slope=9.5, azimuth=97.0, scale=1.07),
      "slope",
      "hold5",
      "level",
      "slope_rule",
      "slope_grip",
    ),
    one(
      "slope_box",
      "斜面到平桌 · 纸盒 9.5°",
      dict(seed=8415632, kind="parcel", slope=9.5, azimuth=-72.0, scale=1.07),
      "slope_grip",
      "slope",
      "hold5",
      "level",
      "slope_rule",
    ),
    one(
      "slope_0",
      "斜面等高对照 · 托盘 0°",
      dict(seed=8410601, kind="book", slope=0.0, azimuth=97.0, scale=1.07),
      "slope",
      "hold5",
      "level",
      "slope_rule",
    ),
  ]


def drawings():
  from .sketch import OPTIONS
  from .sketch_scene import example

  return [
    one("sketch", "自绘 · 猫耳与心形", example(), *OPTIONS),
    one(
      "sketchHouse",
      "自绘 · 小屋与猫耳",
      example(9415004, "小屋", "猫耳", (75, -85), (13, 11)),
      "dial_trim",
      "dial",
      "dial_fixed",
      "dial_bc",
      "dial_rule",
      "outline",
    ),
    one(
      "sketchCar",
      "自绘 · 积木车与船锚",
      example(9415005, "积木车", "船锚", (55, 72), (13, 13)),
      "dial_trim",
      "dial",
      "dial_fixed",
      "dial_mask",
      "dial_rule",
      "outline",
    ),
    one(
      "sketchHook",
      "自绘 · 收纳扣与积木车",
      example(9415012, "收纳扣", "积木车", (-100, 97), (12, 11)),
      "dial_trim",
      "dial",
      "dial_fixed",
      "dial_rule",
      "outline",
    ),
    one(
      "sketchThin",
      "自绘 · 窄边拒抓",
      example(9415013, "收纳扣", "窄边框", (-70, 67), (12, 11), first=0),
      "dial_trim",
      "dial_center",
      "outline",
    ),
    one(
      "sketchSame",
      "自绘 · 相同轮廓",
      example(9415010, "猫耳", "猫耳", (35, -55), (12, 12)),
      "dial_trim",
      "outline",
    ),
  ]


def dynamic():
  from .sketch_scene import example
  from .tracking import TITLES

  menu = []
  for mode, title in (
    ("late", "接近途中滑动"),
    ("early", "起步前滑动"),
    ("static", "静止对照"),
  ):
    menu.append(
      one(
        "jolt_" + mode, "动态 · " + title, example(mono=True, disturbance=mode), *TITLES
      )
    )
  cases = load(OUT / "mono/scenes.json")
  trouble = next(row["request"] for row in cases if row["request"]["seed"] == 9723001)
  menu.append(
    one(
      "load_trip",
      "同色 · 试提过载复现",
      dict(**trouble, mono=True),
      "axis_carry",
      "mono",
      "axis_box",
      "mono_act",
      "mono_wrist",
      "mono_rule",
      "mono_bc",
    )
  )
  return menu


def same_color():
  from .sketch_scene import example

  keys = ("mono", "mono_act", "mono_rule", "mono_wrist", "mono_bc", "mono_color")
  return [
    one(
      "monoView",
      "同色 · 在手换视角",
      example(mono=True, occlusion="one"),
      "mono",
      "mono_once",
      "mono_no_check",
      "mono_rule",
    ),
    one("monoShape", "同色 · 全轮廓配对", example(mono=True), *keys),
    one(
      "monoDark",
      "同色 · 两视角均缺失",
      example(mono=True, occlusion="both"),
      "mono",
      "mono_once",
      "mono_no_check",
    ),
    one(
      "monoLight",
      "同色 · 强光与大角度",
      example(9415005, "积木车", "船锚", (55, 72), (13, 13), noise="light", mono=True),
      *keys,
    ),
  ]


def fixtures():
  return [
    one(
      f"size{atlas.code(k, j, 0)}",
      f"尺寸 {s:.0%} · " + KINDS[k][0],
      dict(seed=atlas.code(k, j, 0), fixture=True),
      "grasp_act",
      "act_fk",
      "center_act",
    )
    for k in ("tee", "case", "parcel", "book", "bridge", "frame")
    for j, s in enumerate(atlas.SIZES)
  ]


def gallery():
  groups = {}
  rows = read(atlas.ROOT / "results.csv")
  for kind, ids in atlas.jobs():
    with np.load(atlas.ROOT / "raw" / (kind + ".npz"), allow_pickle=False) as f:
      for sid in ids:
        selected = [r for r in rows if int(r["seed"]) == sid]
        assert len(selected) == len(atlas.METHODS)
        rec = selected[0]

        def val(r, k):
          return float(r[k]) if r[k] else None

        details = {}
        for r in selected:
          details[r["method"]] = dict(
            state=r["state"],
            picked=int(r["picked"]),
            seal=int(r["planned"]),
            mm=val(r, "placement_mm"),
            offset=[val(r, k) for k in ("offset_x", "offset_y", "angle")],
            margin=val(r, "min_edge"),
            cups=[[val(r, f"cup{i}_x"), val(r, f"cup{i}_y")] for i in (1, 2, 3)]
            if r["cup1_x"]
            else [],
            count=int(r["candidates"] or 0),
          )
        groups[sid] = dict(
          sid=sid,
          kind=kind,
          fixture=int(rec["fixture"]),
          j=int(rec["size_index"]),
          image=encode(f[f"{sid}_rgb"], 84),
          data=details,
          dims=[val(rec, k) for k in ("width", "length", "object_height")],
          radius=val(rec, "radius"),
          center=[val(rec, k) for k in ("u", "v")],
        )
  return dict(sizes=atlas.SIZES, fixtures=atlas.FIXTURES, items=groups)


def axes():
  return one(
    "axes",
    "关节消融 · 六轴与单轴对照",
    dict(seed=7155200, kind="tee", scale=0.95),
    "act_fk",
    "wrist",
    "only6",
    *(f"omit{i + 1}" for i in range(6)),
    "geometry",
  )


def guides(count):
  examples = []
  methods = ("outline", "outline_rule", "outline_single", "outline_bc", "left", "area")
  for i, (a, b, _) in enumerate(KITS[:count]):
    examples.append(
      one(
        f"kit{i}",
        "看图归位 · " + KINDS[a][0] + "与" + KINDS[b][0],
        dict(kit=i, seed=6310000 + i * 5000),
        *methods,
      )
    )
  examples[1:1] = [
    one(
      "kit0flip",
      "看图归位 · 对调两个目标",
      dict(kit=0, seed=6310000, flip=True),
      *methods,
    ),
    one(
      "kit0missing",
      "完整性检查 · 少一个目标",
      dict(kit=0, seed=6310000, missing=True),
      "outline",
    ),
  ]
  return examples


def closeups():
  return [
    one(
      "load_offset",
      "试提补偿 · 0.8 毫米重罐",
      dict(seed=5520002, pair=len(DUOS) + 2, scale=1.0, gap=0.8),
      "fine",
      "trim",
      "mix",
      "clear",
      "fine_rule",
    ),
    one(
      "tight_failure",
      "失败复现 · 0.65 毫米重罐",
      dict(seed=5720005, pair=len(DUOS) + 2, scale=1.0, gap=0.65),
      "fine",
      "trim",
      "mix",
      "clear",
    ),
    one(
      "clearance",
      "近物避让 · 两件食品轻碰复现",
      dict(seed=4635006, pair=len(DUOS) + 5, scale=1.0, noise="combined"),
      "clear",
      "mix",
      "clear_rule",
      "rule_active",
    ),
    one(
      "gap_test",
      "间距测试 · 仅相距 0.8 毫米",
      dict(seed=5515001, pair=len(DUOS) + 1, scale=1.0, gap=0.8),
      "clear",
      "mix",
      "clear_rule",
      "rule_active",
    ),
  ]


def preview():
  return [
    one(
      "duo",
      "双色归位 · 相框与收纳盒",
      dict(seed=3941100, pair=2, scale=0.92),
      "mix",
      "grasp_act",
      "active",
      "geometry",
    ),
    one(
      "piece",
      "拼放 · L 形拼片",
      dict(seed=3951137, kind="el", scale=1.0),
      "active",
      "legacy",
      "wrist",
    ),
    one(
      "thin", "拒抓 · 细长书签", dict(seed=3951137, kind="narrow", scale=1.0), "active"
    ),
    one(
      "shelf0", "食品 · 金枪鱼罐与布丁盒", dict(seed=8890500, pair=8, scale=1.0), "mix"
    ),
    one(
      "light_compare",
      "光照 · 三种识别方法",
      dict(seed=880705, kind="book", noise="light"),
      "net",
      "rescue",
    ),
    *colors(),
    *closeups(),
    *guides(1),
    axes(),
    *ramps()[:2],
  ]


def full():
  from .challenge import ROOT as EXP

  dual = read(EXP / "dual" / "results.csv")
  main = read(SAMPLE / "main" / "results.csv")

  def first(rows, **fields):
    return next(a for a in rows if all(a[k] == str(v) for k, v in fields.items()))

  def recipe(r):
    return dict(
      seed=int(r["seed"]), kind=r["kind"], scale=float(r["scale"]), noise=r["noise"]
    )

  menu = []
  for i in (2, 0, 1, 4, 6, 3, 5, 7):
    a = first(dual, kind="+".join(DUOS[i]), method="mix", split="plain", success=1)
    menu.append(
      one(
        f"duo{i}",
        "双色 · " + "与".join(KINDS[k][0] for k in DUOS[i]),
        dict(seed=int(a["seed"]), pair=i, scale=float(a["scale"])),
        "mix",
        "active",
        "rule_active",
        "mix_bc",
        "grasp_act",
      )
    )
  for k in ID + NOVEL:
    s = "known" if k in ID else "new_shape"
    rows = [
      a for a in main if a["kind"] == k and a["split"] == s and a["method"] == "active"
    ]
    # An illustrative rotation, independent of controller error. Scores use all cases.
    a = max(
      rows, key=lambda x: abs(float(x["angle"] or 0)) + abs(float(x["offset_x"] or 0))
    )
    menu.append(
      one(
        k,
        {"desk": "收纳", "puzzle": "拼放", "sort": "分拣"}[a["task"]]
        + " · "
        + KINDS[k][0],
        recipe(a),
        "active",
        "legacy",
        "geometry",
        "wrist",
        "act",
        "grasp_act",
      )
    )
  menu[1:1] = (
    drawings()[:1]
    + dynamic()[:1]
    + same_color()[:1]
    + ramps()[1:2]
    + guides(1)
    + drawings()[1:]
    + same_color()[1:]
    + dynamic()[1:]
    + [axes()]
    + ramps()[:1]
    + ramps()[2:]
    + guides(len(KITS))[3:]
    + closeups()
  )
  menu += colors()
  for s, title in [
    ("drift", "相机偏移"),
    ("slide", "拍照后滑动"),
    ("combined", "复合扰动"),
    ("light", "光照变化"),
    ("payload", "低真空重载"),
    ("new_size", "新尺寸"),
  ]:
    cases = [a for a in main if a["split"] == s and a["method"] == "active"]
    sample = next(
      (
        a
        for a in cases
        if a["success"] == ("0" if s in ("light", "payload", "new_size") else "1")
      ),
      cases[0],
    )
    tag = "失败复现" if not int(sample["success"]) else "扰动"
    menu.append(
      one(
        s,
        tag + " · " + title,
        recipe(sample),
        "active",
        "act_fk",
        "rule_active",
        "closed",
        "rescue",
      )
    )
  for k in NEG:
    a = first(main, kind=k, split="reject", method="active")
    menu.append(one(k, "拒抓 · " + KINDS[k][0], recipe(a), "active", "legacy"))
  for method in ("mix", "active"):
    failure = next(
      (a for a in dual if a["method"] == method and a["success"] == "0"), None
    )
    if failure is None:
      continue
    menu.append(
      one(
        "dual_fail_" + method,
        "双件失败 · " + ("补训后" if method == "mix" else "补训前"),
        dict(
          seed=int(failure["seed"]),
          pair=int(failure["shard"].split("_")[0]),
          scale=float(failure["scale"]),
          noise=failure["noise"],
        ),
        method,
        "rule_active",
      )
    )
  menu.append(
    one(
      "recover",
      "回归 · 相框与双圆收纳盒",
      dict(seed=3941100, pair=2, scale=0.92),
      "mix",
      "active",
      "rule_active",
      "grasp_act",
    )
  )
  shelf = read(EXP / "shelf" / "results.csv")
  from .shelf import BINS, NAMES

  for j, pair in enumerate(BINS):
    s = next(
      r
      for r in shelf
      if r["shard"].startswith(f"{j:02d}_")
      and r["method"] == "mix"
      and r["split"] == "shelf"
    )
    menu.append(
      one(
        "shelf" + str(j),
        "食品 · " + "与".join(NAMES[k][0].replace("YCB ", "") for k in pair),
        dict(pair=len(DUOS) + j, seed=int(s["seed"]), scale=1.0),
        "mix",
        "active",
        "rule_active",
        "grasp_act",
      )
    )
  sensory = read(OUT / "optics" / "challenge" / "results.csv")
  ids = {
    r["seed"] for r in sensory if r["method"] == "act_fk" and r["state"] == "marker"
  }
  best = next(
    (
      r
      for r in sensory
      if r["method"] == "net" and r["seed"] in ids and r["success"] == "1"
    ),
    sensory[0],
  )
  menu.append(
    one(
      "light_compare",
      "光照 · 三种识别方法",
      recipe(best),
      "net",
      "adaptive",
      "act_fk",
      "net_rule",
      "rescue",
    )
  )
  return menu + fixtures()


def embedded_atlas():
  # A portable copy includes the original RGB atlas inside the standalone
  # page. Recover the identical table without changing the underlying scores.
  from .live import Archive

  old = Archive(PUBLIC / "index.html")
  start = b'<script type="application/json" id="payload">'
  payload = old.shell.split(start, 1)[1].split(b"</script>", 1)[0]
  return json.loads(payload)["atlas"]


def bundle(dst, menu, scores, folder, refresh=False):
  folder.mkdir(parents=True, exist_ok=True)
  data = dict(menu=menu, model=b64(pack(model())), training=b64(pack(charts())))
  if (atlas.ROOT / "results.csv").exists():
    data["atlas"] = (
      b64(pack(gallery()))
      if (atlas.ROOT / "raw" / "tee.npz").exists()
      else embedded_atlas()
    )
  verified = (
    load(OUT / "recordings.json")["checks"] if folder == CACHE / "verified" else {}
  )
  archive = None
  illustration = []
  lab = Lab()
  log = {}
  try:
    for case in menu:
      for m in case["methods"]:
        key = case["id"] + "_" + m
        req = dict(**case["request"], method=m)
        p = folder / (key + ".gz")
        if verified:
          if not p.exists():
            from .live import Archive

            if archive is None:
              archive = Archive(PUBLIC / "index.html")
            clip = archive.get(key)
            if not clip:
              raise ValueError("Missing embedded recording: " + key)
            p.write_bytes(clip)
          if fingerprint(p) != verified[key]["verified_sha256"]:
            raise ValueError("Recording hash mismatch: " + key)
        if not p.exists() or refresh:
          rec = lab.run(req)
          packet = pack(rec)
          p.write_bytes(packet)
        else:
          packet = p.read_bytes()
          rec = json.loads(gzip.decompress(packet))
          if rec["request"] != req:
            raise ValueError("Refresh bundles: " + key)
        if key in log:
          raise ValueError("Duplicate recording " + key)
        r = rec["info"]
        log[key] = dict(
          request=req,
          feed=r["feed"],
          state=r["state"],
          n=r["n"],
          errors=[r["placement_mm"], r["angle_deg"]],
        )
        if case["id"].startswith("color"):
          illustration.append(
            dict(reader=rec["packets"][0]["reader"], heading=r["target_yaw"])
          )
        print(key, r["state"], flush=True)
  finally:
    lab.close()
  data["scores"] = b64(pack(dict(**scores, colors=illustration)))
  save(folder / "log.json", log)
  src = HERE / "web"
  deps = ROOT / "src" / "frontend" / "node_modules"
  app = folder / "bundle.js"
  subprocess.run(
    [
      "node",
      str(deps / "rolldown" / "bin" / "cli.mjs"),
      str(src / "app.js"),
      "--format",
      "iife",
      "--minify",
      "--file",
      str(app),
    ],
    cwd=ROOT,
    check=True,
  )
  license_text = (deps / "three" / "LICENSE").read_text(encoding="utf8")
  js = ("/*" + license_text + "*/\n" + app.read_text(encoding="utf8")).replace(
    "</script", "<\\/script"
  )
  body = (
    (src / "index.html")
    .read_text(encoding="utf8")
    .replace("/*STYLES*/", (src / "style.css").read_text(encoding="utf8"))
    .replace(
      "__PAYLOAD__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    )
    .replace("/*CODE*/", js)
  )
  dst.parent.mkdir(exist_ok=True, parents=True)
  # Each recording is a separate, non-executable HTML data block. The
  # local host serves just the requested one. Never form a second 75 MB
  # Unicode copy to inject JavaScript or the replay archive.
  start, end = body.split("<!--RECORDINGS-->")
  tmp = dst.with_suffix(".building")
  with tmp.open("wb") as page:
    page.write(start.encode("utf8"))
    for key in log:
      if not all(c.isascii() and (c.isalnum() or c in "_-.") for c in key):
        raise ValueError("Recording identifier")
      page.write(f'<script type="application/x-eva" id="take_{key}">'.encode("ascii"))
      page.write(b64((folder / (key + ".gz")).read_bytes()).encode("ascii"))
      page.write(b"</script>\n")
    page.write(end.encode("utf8"))
  tmp.replace(dst)
  print("Bundle", len(log), dst.stat().st_size, flush=True)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--preview", action="store_true")
  p.add_argument("--refresh", action="store_true")
  args = p.parse_args()
  cv2.setNumThreads(1)
  if args.preview:
    rows = [
      r
      for file in (SAMPLE / "main" / "known" / "records").glob("*.csv")
      for r in read(file)
    ]
    stats = dict(
      groups=dict(known=group("known", rows)),
      counter=check_colors(read(SAMPLE / "counter" / "results.csv")),
    )
    bundle(PREVIEW / "index.html", preview(), stats, PREVIEW, args.refresh)
  else:
    bundle(
      PUBLIC / "index.html",
      full(),
      load(OUT / "metrics.json"),
      (
        CACHE / "refreshed"
        if args.refresh
        else CACHE / "verified"
        if (OUT / "recordings.json").exists()
        else FINAL
      ),
      args.refresh,
    )


if __name__ == "__main__":
  main()
