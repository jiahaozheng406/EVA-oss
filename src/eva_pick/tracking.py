"""One EVA. Re-observe the source mat during a guarded ACT approach.

The bench applies an external wrench for a finite time. The motion detector
receives only two pairs of calibrated images. It has no timing signal from
the disturbance injector. All alternatives share the physical prefix.
"""

from dataclasses import dataclass

import mujoco as mj
import numpy as np

from .control import Command, Inputs, guard
from .deploy import policy
from .episode import digest
from .monochrome import MonoBench, bind, prepare, regions
from .pair_scene import PairPlant
from .sketch import refine
from .stencil import project
from .vision import Reject
from .world import EDGE, snap

TITLES = {
  "track": "接近中复测 + ACT",
  "track_early": "起步前复测 + ACT",
  "track_stale": "仅首帧定位 + ACT",
}
PHASES = ("static", "early", "late")
MOVE_MM = 0.55
OVERLAP = 0.945
APPROACH_FRACTION = 0.11


@dataclass(frozen=True)
class Shift:
  moved: bool
  mm: float
  iou: float


def change(a, b):
  """Unordered foreground silhouette plus horizontally sorted centroids."""
  try:
    u, v = regions(*a), regions(*b)
  except Reject:
    return Shift(True, -1.0, 0.0)
  if len(u) != 2 or len(v) != 2:
    return Shift(True, -1.0, 0.0)
  shifts = [np.linalg.norm(x.center - y.center) for x, y in zip(u, v)]
  overlap = [
    np.count_nonzero(x.surface & y.surface) / np.count_nonzero(x.surface | y.surface)
    for x, y in zip(u, v)
  ]
  mm = float(max(shifts))
  iou = float(min(overlap))
  return Shift(mm > MOVE_MM or iou < OVERLAP, mm, iou)


def decide(views, method):
  if method not in TITLES:
    raise ValueError(method)
  first = change(views[0], views[1])
  before = 2 if first.moved else 0
  late = change(views[before], views[3])
  return (
    (
      0
      if method == "track_stale"
      else (3 if method == "track" and late.moved else before)
    ),
    first,
    late,
  )


def approach(source, target, pitch, enc, first=None, tag=None, seed=31):
  obs, goals, match = bind(source, target)
  candidates = [
    prepare(obj, goals[match["order"][k]], match["delta"][k])
    for k, obj in enumerate(obs)
  ]
  if first is None:
    first = int(np.argmax([np.min(x[1].margins) for x in candidates]))
  o, g, _, goal = candidates[first]
  ctx = Inputs.start(o, g, Command(pitch, "desk", goal))
  actor = policy("mix", seed=seed, tag=tag)
  actor.filter_fn = refine
  q, valve, raw = actor.next(ctx, 0, enc)
  guard(q, 0, ctx)
  if valve > 0.5:
    raise Reject("valve_guard")
  return first, q, float(valve), raw, g.pose


class Pulse(PairPlant):
  trigger = None

  def arm(self, mode):
    if mode not in PHASES:
      raise ValueError(mode)
    self.trigger = None
    if mode == "static":
      return
    # A common in-plane force per unit mass models a short jolt of the
    # support. No pose or velocity is assigned. Friction controls the result.
    rng = np.random.default_rng(6711321 + self.task.seed)
    angle = rng.uniform(-np.pi, np.pi)
    a = rng.uniform(12.3, 14.7)
    direction = a * np.array([np.cos(angle), np.sin(angle)])
    self.force = (
      np.array([i.mass * 0.001 for i in self.task.items])[:, None] * direction
    )
    self.trigger = (
      self.steps + 1 if mode == "early" else self.steps + int(rng.integers(152, 218))
    )

  def step(self, q, qd, qdd):
    if self.trigger is not None:
      if self.steps == self.trigger:
        self.d.xfrc_applied[self.ids, :2] = self.force
        self.event("impulse")
      if self.steps == self.trigger + 18:
        self.d.xfrc_applied[self.ids, :2] = 0
        self.trigger = None
    super().step(q, qd, qdd)


class TrackBench(MonoBench):
  def reset(self, c, record=False):
    if getattr(self, "resume", False):
      # MonoBench normally starts from home. Continue the very same MjData.
      assert self.b.task is c and self.b.record == record
      self.resume = False
      return self.b
    if self.b is None or self.b.items != tuple(v.item for v in c.items):
      self.close()
      self.b = Pulse(c, record)
      self.r = mj.Renderer(self.b.m, EDGE, EDGE)
    else:
      self.b.trigger = None
      self.b.record = record
      self.b.reset(c)
    return self.b

  def run(
    self,
    c,
    method,
    feed=None,
    record=False,
    *,
    first=None,
    missing=False,
    occlusion=False,
    tag=None,
    seed=31,
    disturbance="late",
  ):
    if method not in TITLES or disturbance not in PHASES:
      raise ValueError("Invalid monitoring policy")
    b = self.reset(c, record)
    src, target = (
      feed
      if feed is not None
      else (snap(b, self.r, "pick", True), project(b, self.r, missing))
    )
    views = [src]
    times = [float(b.d.time)]
    before = b.d.qpos[:6].copy()
    stage = None
    try:
      pick, q, valve, raw, point = approach(
        src, target, c.pitch[0], before, first, tag, seed
      )
      stage = b.command + APPROACH_FRACTION * (q - b.command)
    except Reject:
      pass
    if stage is None:
      data = super().run(
        c,
        "mono",
        (src, target),
        record,
        first=first,
        missing=missing,
        occlusion=occlusion,
        tag=tag,
        seed=seed,
      )
      info = data["info"]
      # A preflight rejection is kept as an attempted scene. A secondary
      # guard failure in the stock controller can also yield a rejected keyframe.
      info.update(
        method=method,
        refresh=0,
        early_mm=None,
        late_mm=None,
        late_iou=None,
        monitor=0,
        overhead=0.0,
      )
      return data
    b.arm(disturbance)
    b.hold(0.056, "watch")
    views.append(snap(b, self.r, "pick", True, shot=21))
    times.append(float(b.d.time))
    # Match elapsed time across interventions. An early re-read is retained
    # only if the first probe sees movement. Otherwise view #2 is diagnostic.
    b.hold(0.19, "watch")
    views.append(snap(b, self.r, "pick", True, shot=22))
    times.append(float(b.d.time))
    if not b.move(stage, "prefetch", seconds=0.46):
      raise RuntimeError("Unloaded approach failed")
    b.hold(0.028, "watch")
    views.append(snap(b, self.r, "pick", True, shot=23))
    times.append(float(b.d.time))
    assert b.trigger is None
    index, early, late = decide(views, method)
    chosen = views[index]
    if index:
      b.event("relocalize", value=index)
    self.resume = True
    data = super().run(
      c,
      "mono",
      (chosen, target),
      record,
      first=pick,
      missing=missing,
      occlusion=occlusion,
      tag=tag,
      seed=seed,
    )
    assert not self.resume
    r = data["info"]
    r.update(
      method=method,
      refresh=index,
      early_mm=early.mm,
      late_mm=late.mm,
      late_iou=late.iou,
      delayed=int(index != 0),
      monitor_ms=times[-1] * 1000.0,
      monitor=1,
      overhead=times[-1] - times[0],
      active_feed=r["feed"],
      feed=digest(*src, target),
      source_feed=digest(*src),
      prefix_sha=digest(before, q, stage, *[z for _, z in views]),
    )
    # The prefix is a partial approach, outside the 16 task keyframes.
    data["monitor"] = dict(
      views=views,
      times=times,
      first=pick,
      command=stage,
      valve=valve,
      q=q,
      raw=raw,
      encoder=before,
      point=point,
      used=index,
      begin=times[2],
    )
    if index:
      data["packets"][0]["initial"] = src[0]
    return data
