"""Prepare browser observations, recorded torques and measured free-body poses."""

import base64
import gzip
import json
from dataclasses import replace

import cv2
import mujoco as mj
import numpy as np

from eva_twin import assets
from eva_twin import part as P
from eva_twin.arm import LINKS

from . import atlas, quota
from .axis_trials import LABELS as AXIS
from .axis_trials import Intervention
from .clearance import TITLES as CLEAR
from .clearance import ClearBench
from .control import STEPS, tip
from .deploy import DUAL, ENRICHED, TITLES, model_file, policy
from .grip import PITCH, SIDE
from .incline import BASE as RAMP_BASE
from .incline import TITLES as SLOPE
from .incline import InclineBench
from .incline_model import PLANE_HEIGHT
from .incline_optics import CORE as FALLBACK
from .incline_optics import TITLES as RECHECK
from .incline_optics import run as recheck
from .incline_scene import HALF_THICKNESS
from .incline_scene import case as ramp_case
from .incline_scene import quat as ramp_quat
from .incline_vision import CENTER as PLANE_CENTER
from .layout import arrange
from .learned_grip import TITLES as RANK
from .learned_grip import run as rank_episode
from .monochrome import ACTOR as MONO_ACTOR
from .monochrome import TITLES as MONO
from .monochrome import MonoBench, tray
from .near import GAPS, ORIGINAL
from .objects import CODES, KINDS, NEG, PAINT, custom
from .pair import PairBench
from .pair_scene import DUOS
from .precision import ORIGINAL as PRECISE_BASE
from .precision import TITLES as PRECISE
from .precision import FineBench
from .sensing import (
  BASE as BRANCH,
)
from .sensing import (
  TITLES as NAMES,
)
from .sensing import (
  SensingBench as Bench,
)
from .sensing import (
  run as optical,
)
from .shelf import BINS, pantry
from .shelf import NAMES as STOCK
from .sketch import ACTOR as DRAW_ACTOR
from .sketch import OPTIONS as DRAW_OPTIONS
from .sketch import TITLES as DRAW_TITLES
from .sketch import DrawingBench
from .sketch_scene import PRESETS
from .sketch_scene import arrange as drawing_pair
from .stencil import KITS, StencilBench, kit
from .stencil import ORIGINAL as SHAPE_BASE
from .stencil import TITLES as SHAPE
from .tight import GAPS_NEW, spacing
from .tracking import PHASES as JOLTS
from .tracking import TITLES as TRACK
from .tracking import TrackBench
from .vision import CONTACTS, FOCAL, NOMINAL
from .world import EYE, SURVEY, TABLE, build

RAMP = {**SLOPE, **RECHECK}
SPACING = tuple(sorted(GAPS + GAPS_NEW))
WRAPPERS = {
  **ORIGINAL,
  **BRANCH,
  **SHAPE_BASE,
  **DRAW_ACTOR,
  **MONO_ACTOR,
  **dict.fromkeys(TRACK, "mix"),
  **dict.fromkeys(quota.TITLES, "mix"),
  **PRECISE_BASE,
  **RAMP_BASE,
  **{k: RAMP_BASE[v] for k, v in FALLBACK.items()},
  "center_act": "act_fk",
  **dict.fromkeys(AXIS, "act_fk"),
}


def deployment(method):
  return WRAPPERS.get(method, method)


NOISE = {
  "normal": "标准台面",
  "drift": "相机偏移",
  "slide": "拍照后滑动",
  "combined": "偏移 + 滑动",
  "light": "光照变化",
  "payload": "低真空重载",
}
TASKS = {
  "desk": "桌面收纳",
  "sort": "底色分拣",
  "puzzle": "异形拼放",
  "reject": "拒抓测试",
  "pair": "双色归位",
}
STATES = {
  "ok": "完成",
  "plane": "未能确认承载面",
  "legacy_pad": "固定吸盘无可行解",
  "grasp_network": "吸点输出异常",
  "template": "目标图不完整",
  "unmatched": "轮廓匹配不确定",
  "coverage": "放置轮廓复核未通过",
  "no_seal": "没有安全吸点",
  "edge": "吸盘跨越边界",
  "unsealed": "接触不完整",
  "overload": "吸附过载",
  "proof": "试提未通过",
  "position": "位置超差",
  "heading": "方向超差",
  "extent": "轮廓越界",
  "marker": "方向标记缺失",
  "reader_pose": "读色姿态超差",
  "barcode": "底色不明确",
  "misread": "颜色复核失败",
  "color": "下视颜色不明",
  "missing": "未找到指定颜色",
  "bottom_shape": "在手轮廓不匹配",
  "ambiguous": "颜色存在歧义",
  "wrong_object": "取错物体",
  "disturbed": "碰动已归位物体",
  "unstable": "放置不稳",
  "contact_force": "接触力超限",
  "collision": "发生碰撞",
  "joint_limit": "超出关节限位",
  "saturation": "驱动力矩饱和",
  "approach_guard": "接近姿态超限",
  "workspace": "超出工作空间",
  "sensor": "图像无效",
  "depth": "深度不足",
  "empty": "未发现物体",
  "valve_guard": "真空时序异常",
  "lift_guard": "提升高度异常",
  "probe_limit": "下探超限",
  "transfer_guard": "转移姿态异常",
  "reach": "目标不可达",
  "solver": "求解器告警",
}
CUSTOM_KEYS = {
  "disturbance",
  "mono",
  "occlusion",
  "drawings",
  "units",
  "turns",
  "heights",
  "fixture",
  "slope",
  "azimuth",
  "seed",
  "kind",
  "scale",
  "noise",
  "pair",
  "kit",
  "flip",
  "missing",
  "gap",
  "first",
  "task",
  "code",
  "source",
  "goal",
  "method",
  "tag",
}


def b64(data):
  return base64.b64encode(data).decode("ascii")


def pack(data):
  return gzip.compress(
    json.dumps(
      data,
      ensure_ascii=False,
      allow_nan=False,
      separators=(",", ":"),
      default=lambda x: x.tolist(),
    ).encode("utf8"),
    compresslevel=5,
    mtime=0,
  )


def encode(im, quality=91):
  if im is None:
    return None
  if im.ndim == 3:
    im = im[:, :, ::-1]
  ok, buffer = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, quality])
  if not ok:
    raise OSError("Image encoding")
  return "data:image/jpeg;base64," + b64(buffer.tobytes())


def model():
  from .objects import object_of

  raw = assets.load()
  m = build(object_of("book"))
  props = []
  for i in range(m.ngeom):
    if m.body(m.geom_bodyid[i]).name != "tool" or m.geom_group[i] == 3:
      continue
    g = m.geom(i)
    kinds = {
      mj.mjtGeom.mjGEOM_CYLINDER: "cylinder",
      mj.mjtGeom.mjGEOM_BOX: "box",
      mj.mjtGeom.mjGEOM_SPHERE: "sphere",
    }
    props.append(
      dict(
        xyz=g.pos,
        quat=g.quat,
        size=g.size,
        style=m.mat(m.geom_matid[i]).name,
        form=kinds[m.geom_type[i]],
      )
    )
  return dict(
    meshes={
      n: dict(v=b64(v.astype("<f4").tobytes()), f=b64(f.astype("<u2").tobytes()))
      for n, (v, f) in raw.items()
    },
    links=[dict(name=k.name, mount=k.mount.ravel()) for k in LINKS],
    gripper=props,
    cups=P.CUPS,
    tool=P.TOOL,
    table=TABLE,
    tags=SURVEY,
    inks=CODES,
    colors=PAINT,
    tasks=TASKS,
    states=STATES,
    labels={
      **TITLES,
      **NAMES,
      **RANK,
      **CLEAR,
      **PRECISE,
      **SHAPE,
      **DRAW_TITLES,
      **MONO,
      **TRACK,
      **quota.TITLES,
      **AXIS,
      **RAMP,
      "center_act": "质心直吸 + ACT",
    },
    slopeMethods=tuple(RAMP),
    gaps=SPACING,
    kitMethods=tuple(SHAPE),
    drawings=PRESETS,
    drawMethods=DRAW_OPTIONS,
    monoMethods=tuple(MONO),
    trackMethods=tuple(TRACK),
    limitMethods=tuple(quota.TITLES),
    kits=[(a, b) for a, b, _ in KITS],
    kinds=KINDS,
    extra={**STOCK, "sketch0": ["自绘蓝片"], "sketch1": ["自绘青片"]},
    normalPairs=len(DUOS),
    methods=(*ENRICHED, *RANK, *BRANCH, *AXIS, "center_act"),
    pairMethods=(*DUAL, *PRECISE, *CLEAR, *RANK),
    pairs=(*DUOS, *BINS),
    noise=NOISE,
    steps=STEPS,
  )


def specimen(c):
  a = c.item
  return dict(
    kind=a.kind,
    scale=c.scale,
    height=a.height,
    parts=a.pieces,
    forbidden=a.forbidden,
    marks=() if c.task == "pair" else a.marks,
    paint=c.paint,
    code=c.code,
    width=a.width,
    length=a.length,
    mass=c.mass,
    pressure=c.pressure,
  )


def packet(p):
  k = p.get("obs")
  g = p.get("grasp")
  cal = p.get("calibration") or {}
  dep = p.get("depth")
  out = dict(
    top=encode(p["rgb"]),
    reader=encode(p.get("read")),
    placed=encode(p.get("post")),
    target=p.get("target"),
    original=encode(p.get("initial")),
    classified=encode(p.get("classified")),
    calibration=cal,
    refit=p.get("refit"),
    color=p.get("color"),
    time=p.get("start", 0.0),
    round=p.get("round", False),
  )
  if "mask_expected" in p:

    def overlay(key):
      expected = p[key + "expected"]
      seen = p[key + "seen"]
      image = np.full((*expected.shape, 3), (28, 49, 64), dtype="u1")
      image[seen & expected] = [46, 199, 170]
      image[expected & ~seen] = [255, 170, 72]
      image[~expected & seen] = [207, 144, 248]
      return encode(image, 97)

    out["checks"] = []
    if "primary_ratio" in p:
      out["checks"].append(dict(overlay=overlay("primary_"), ratio=p["primary_ratio"]))
    out["checks"].append(dict(overlay=overlay("mask_"), ratio=p["similarity"]))
  if dep is not None:
    h = (
      np.where((dep > 4540) & (dep < 5470), (5470.0 - dep) * 0.26, 0)
      .clip(0, 255)
      .astype("u1")
    )
    out["depth"] = encode(cv2.applyColorMap(h, cv2.COLORMAP_VIRIDIS)[:, :, ::-1], 90)
  if k is not None and g is not None:
    out.update(
      center=k.center,
      yaw=k.yaw,
      topMM=k.top,
      px=k.project(g.cups),
      radius=NOMINAL / k.pitch_mm,
      centroid=k.mass_center_px,
      margins=g.margins,
      valid=g.valid_count,
      rel=g.rel,
      roll=g.roll,
      command=cal.get("goal", g.pose),
      pitch=k.pitch_mm,
    )
  if "scoremap" in p:
    f = p["scoremap"]
    raw = f["heat"][::-1].copy()
    im = cv2.resize(
      (raw * 255).astype("u1"), (384, 384), interpolation=cv2.INTER_LINEAR
    )
    img = cv2.applyColorMap(im, cv2.COLORMAP_VIRIDIS)[:, :, ::-1]
    u = CONTACTS[f["index"]] * np.array([1.0, -1.0]) * (384 / (PITCH * SIDE)) + 192.0
    out.update(
      quality=encode(img, 95),
      rank_px=u,
      rank_radius=NOMINAL * 384 / (PITCH * SIDE),
      veto=f["veto"],
    )
  return out


def capture(b, c, data, options, tag=None):
  dual = hasattr(c, "items")
  name = options["method"]
  if name in RANK:
    path = model_file("mix" if dual else "act_fk") if name == "grasp_act" else None
  else:
    path = model_file(
      deployment(name),
      tag=tag or ("r2" if name in ("dial_wrist", "mono_wrist") else None),
    )
  items = c.items if dual else (c,)
  packets = data["packets"] if dual else [data]
  frames = []
  phases = []
  for k, phase, q, speed, tau, on, newton in b.records:
    if not phases or phases[-1][1] != phase:
      phases.append([k * b.dt, phase])
    frames.append(
      np.r_[
        k * b.dt,
        q[:6],
        q[6:13],
        q[13:20] if dual else np.zeros(7),
        np.asarray(on).reshape(-1, 3).sum(0),
        newton,
        tau,
        tip(q[:6])[:3, 3],
      ]
    )
  info = data["info"]
  camera = [packet(v) for v in packets]
  plane = data.get("plane")
  platform = None
  if hasattr(c, "slope"):
    platform = dict(
      center=[*list(PLANE_CENTER * 0.001), PLANE_HEIGHT],
      quat=ramp_quat(c.surface()),
      thickness=2 * HALF_THICKNESS,
    )
  if plane is not None:
    v = camera[0]
    o = plane.obs
    xyz = plane.world(o.center)
    v.update(rectified=encode(o.tint), normal=plane.normal, thickness=plane.thickness)
    if "grasp" in data:
      grip = data["grasp"]
      v.update(
        center=xyz[:2],
        topMM=xyz[2],
        centroid=plane.project(o.center),
        px=plane.project(grip.cups),
        rect_px=v["px"],
        rect_radius=v["radius"],
        rect_centroid=v["centroid"],
        radius=NOMINAL * FOCAL / (EYE * 1000.0 - xyz[2]),
      )
  touches = [e["t"] for e in data["events"] if e["kind"] == "touch"]
  # Display measured contacts only on a stationary, calibrated table.
  # These follow-the-fact overlays never enter inference or validity checks.
  if c.noise in ("normal", "light", "payload"):
    for i, touch in enumerate(touches):
      if i >= len(packets) or "grasp" not in packets[i]:
        continue
      obs = packets[i]["obs"]
      g = packets[i]["grasp"]
      row = min(frames, key=lambda v: abs(v[0] - touch))
      fk = tip(row[1:7])
      projected = (P.CUPS[:, :2] @ fk[:2, :2].T + fk[:2, 3]) * 1.0e3
      if plane is not None:
        world = (P.CUPS[:, :2] @ fk[:3, :2].T + fk[:3, 3]) * 1000.0
        projected = (world - np.r_[PLANE_CENTER, plane.height]) @ plane.rotation[
          :, :2
        ] + PLANE_CENTER
        camera[i]["rect_measured"] = obs.project(projected)
      camera[i].update(
        touch=touch,
        measured=obs.project(projected) if plane is None else plane.project(projected),
        measuredMargins=obs.clearance(projected[None])[0],
        contactDelta=float(np.linalg.norm(projected.mean(0) - g.pose[:2])),
        sampleTime=float(row[0]),
      )

  guide = None
  if "guide" in data:
    guide = dict(image=encode(data["guide"]["image"], 95), match=data["guide"]["match"])
  if "monitor" in data:
    rec = data["monitor"]
    camera[0]["monitor"] = {
      **{k: v for k, v in rec.items() if k != "views"},
      "pictures": [encode(rgb, 94) for rgb, _ in rec["views"]],
    }
  predictions = data.get("predictions", data.get("calls", []))
  return dict(
    request=options,
    guide=guide,
    seed=options.get("seed", c.seed),
    ramp=platform,
    noise=c.noise,
    task="pair" if dual else c.task,
    items=[specimen(x) for x in items],
    slots=c.slots if dual else None,
    order=data.get("order", c.order) if dual else None,
    packets=camera,
    frames=np.round(frames, 7),
    phases=phases,
    info=info,
    events=data["events"],
    actions=np.round(data["actions"], 7),
    times=np.round(data["times"], 4),
    predictions=[(t, np.round(a.astype(float), 7)) for t, a in predictions],
    base_actions=np.round(data["raw"], 7)
    if path is not None or name in RAMP or name in AXIS
    else None,
    final=data.get("final"),
    model=path.parent.parent.name + "/" + path.parent.name if path else None,
    convention="s, J1:J6 rad, item 1 xyz m WXYZ, item 2 xyz m WXYZ, contacts 1:3, N 1:3, torque Nm 1:6, TCP xyz m",
  )


def integer(v, lo, hi):
  if type(v) is not int or not lo <= v <= hi:
    raise ValueError("Integer out of range")
  return v


def number(v, lo, hi):
  if type(v) not in (int, float) or not lo <= v <= hi:
    raise ValueError("Value out of range")
  return float(v)


def point(values, sign):
  if values is None:
    return None
  if type(values) is not list or len(values) != 3:
    raise ValueError("Expected x,y,angle")
  x = number(values[0], -258, -174)
  y = number(values[1], -205, -135) if sign < 0 else number(values[1], 135, 205)
  a = number(values[2], -45, 45) if sign < 0 else number(values[2], -55, 55)
  if not 240 <= np.hypot(x, y) <= 302:
    raise ValueError("Outside arm annulus")
  return (x, y, a)


def task(options):
  if type(options) is not dict or set(options) - CUSTOM_KEYS:
    raise ValueError("Unknown inputs")
  seed = integer(options.get("seed"), 0, 9999999)
  noise = options.get("noise", "normal")
  if type(noise) is not str or noise not in NOISE:
    raise ValueError("Noise type")
  method = options.get("method")
  if "drawings" in options:
    allowed = {
      "disturbance",
      "mono",
      "occlusion",
      "seed",
      "drawings",
      "turns",
      "units",
      "heights",
      "first",
      "noise",
      "flip",
      "missing",
      "tag",
      "method",
    }
    if (
      set(options) - allowed
      or type(options.get("mono", False)) is not bool
      or (
        "disturbance" in options
        and (not options.get("mono") or options["disturbance"] not in JOLTS)
      )
      or method
      not in (
        TRACK
        if "disturbance" in options
        else ({**MONO, **quota.TITLES} if not options.get("occlusion") else MONO)
        if options.get("mono")
        else DRAW_OPTIONS
      )
      or (
        "occlusion" in options
        and (not options.get("mono") or options["occlusion"] not in ("one", "both"))
      )
      or "turns" not in options
      or type(options.get("missing", False)) is not bool
    ):
      raise ValueError("自绘拼片参数或控制器不匹配")
    builder = tray if options.get("mono") else drawing_pair
    return builder(
      **{
        k: v
        for k, v in options.items()
        if k not in ("missing", "tag", "method", "mono", "occlusion", "disturbance")
      }
    )
  if set(options) & {"turns", "heights", "units", "mono", "occlusion", "disturbance"}:
    raise ValueError("请先指定两个拼片图案")
  if "fixture" in options:
    if (
      options["fixture"] is not True
      or method not in (*ENRICHED, *BRANCH, *RANK, *AXIS, "center_act")
      or set(options) - {"fixture", "seed", "method", "tag"}
    ):
      raise ValueError("固定姿态实验不支持更改其他条件")
    return atlas.specimen(seed)
  if "slope" in options:
    if (
      method not in RAMP
      or set(options)
      - {"kind", "slope", "azimuth", "seed", "noise", "method", "scale", "tag"}
      or options.get("kind") not in KINDS
      or noise not in ("normal", "light")
    ):
      raise ValueError("斜面参数无效")
    axis = options.get("azimuth")
    axis = None if axis is None else number(axis, -180.0, 180.0)
    return ramp_case(
      seed,
      options["kind"],
      number(options["slope"], 0, 10.5),
      axis,
      number(options.get("scale", 1.0), 0.87, 1.08),
      noise,
    )
  if "azimuth" in options:
    raise ValueError("方位角仅适用于斜面")
  if options.get("kit") is not None:
    if (
      method not in SHAPE
      or noise == "payload"
      or set(options)
      - {"kit", "method", "seed", "noise", "first", "flip", "missing", "tag"}
    ):
      raise ValueError("目标图参数无效")
    if any(type(options.get(k, False)) is not bool for k in ("flip", "missing")):
      raise ValueError("目标图开关无效")
    first = None if options.get("first") is None else integer(options["first"], 0, 1)
    return kit(
      seed,
      integer(options["kit"], 0, len(KITS) - 1),
      noise,
      first,
      options.get("flip", False),
    )
  if any(k in options for k in ("kit", "flip", "missing")):
    raise ValueError("需要选择轮廓配对任务")
  if options.get("pair") is not None:
    if (
      method not in (*DUAL, *RANK, *CLEAR, *PRECISE)
      or noise == "payload"
      or set(options)
      - {"seed", "scale", "noise", "method", "pair", "first", "tag", "gap"}
    ):
      raise ValueError("Pair options")
    index = integer(options["pair"], 0, len(DUOS) + len(BINS) - 1)
    first = None if options.get("first") is None else integer(options["first"], 0, 1)
    if "gap" in options:
      gap = number(options["gap"], min(SPACING), max(SPACING))
      if gap not in SPACING or index < len(DUOS) or noise != "normal":
        raise ValueError("设定间距仅适用于标准台面的食品组合")
      number(options.get("scale", 1.0), 1.0, 1.0)
      try:
        c = spacing(seed, index - len(DUOS), gap)
      except ValueError as exc:
        raise ValueError("当前间距下放不下这组物体，请更换场景编号") from exc
      return c if first is None else replace(c, order=(first, 1 - first))
    if index >= len(DUOS):
      number(options.get("scale", 1.0), 1.0, 1.0)
      return pantry(seed, index - len(DUOS), noise, first)
    return arrange(
      seed, index, number(options.get("scale", 0.92), 0.86, 0.98), noise, first
    )
  kind = options.get("kind")
  mode = options.get("task")
  if (
    type(kind) is not str
    or kind not in KINDS
    or method not in (*ENRICHED, *BRANCH, *RANK, *AXIS, "center_act")
    or "first" in options
    or "gap" in options
  ):
    raise ValueError("Unknown object or policy")
  if mode is not None and (kind in NEG or mode not in ("desk", "sort", "puzzle")):
    raise ValueError("Task")
  obj = custom(
    seed,
    kind,
    number(options.get("scale", 1.0), 0.84, 1.16),
    point(options.get("source"), -1),
    point(options.get("goal"), 1),
    mode,
    noise,
  )
  if obj.task == "sort" and options.get("goal") is not None:
    raise ValueError("Slots depend on observed color")
  if options.get("code") is not None:
    obj = replace(obj, code=integer(options["code"], 0, 2))
  return obj


class Lab:
  def __init__(self):
    self.bench = None

  def close(self):
    if self.bench is not None:
      self.bench.close()
    self.bench = None

  def run(self, options, tag=None):
    c = task(options)
    if options.get("tag") != tag:
      raise ValueError("Training version")
    cls = PairBench if hasattr(c, "items") else Bench
    if options["method"] in RAMP:
      cls = InclineBench
    if options["method"] in CLEAR:
      cls = ClearBench
    if options["method"] in PRECISE:
      cls = FineBench
    if "kit" in options:
      cls = StencilBench
    if "drawings" in options:
      cls = (
        TrackBench
        if "disturbance" in options
        else MonoBench
        if options.get("mono")
        else DrawingBench
      )
    if type(self.bench) is not cls:
      self.close()
      self.bench = cls()
    if cls is FineBench:
      self.bench.integrate = options["method"] != "trim"
    if options["method"] in RECHECK:
      data = recheck(self.bench, c, options["method"], record=True, tag=tag)
    elif cls is InclineBench:
      data = self.bench.run(c, options["method"], record=True, tag=tag)
    elif options["method"] in AXIS:
      if tag is not None:
        raise ValueError("关节消融使用固定权重")
      data = self.bench.run(c, Intervention(options["method"]), record=True)
    elif options["method"] in quota.MODES:
      feed = self.bench.observe(c, options.get("missing", False))
      data = quota.run(
        self.bench,
        c,
        feed,
        quota.MODES[options["method"]],
        tag=tag,
        first=options.get("first"),
        browser=True,
      )
    elif cls in (TrackBench, MonoBench):
      data = self.bench.run(
        c,
        options["method"],
        record=True,
        tag=tag,
        first=options.get("first"),
        missing=options.get("missing", False),
        occlusion=options.get("occlusion", False),
        **({"disturbance": options["disturbance"]} if cls is TrackBench else {}),
      )
    elif cls in (StencilBench, DrawingBench):
      data = self.bench.run(
        c,
        options["method"],
        record=True,
        missing=options.get("missing", False),
        tag=tag,
      )
    elif options["method"] in RANK:
      if tag is not None:
        raise ValueError("This study uses fixed weights")
      data = rank_episode(self.bench, c, options["method"], record=True)
    elif options["method"] in BRANCH:
      if tag is not None:
        raise ValueError("This vision ablation uses fixed action weights.")
      data = optical(self.bench, c, options["method"], record=True)
    else:
      name = options["method"]
      actor = policy(deployment(name), tag=tag)
      if name == "center_act":
        actor.name = "center"
      data = self.bench.run(c, actor, record=True)
      data["info"]["method"] = name
    if options.get("fixture"):
      data["info"].update(sensor_seed=c.seed, seed=options["seed"])
    return capture(self.bench.b, c, data, options, tag=tag)
