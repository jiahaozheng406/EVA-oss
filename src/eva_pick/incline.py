"""Pick on an inclined tray, read the underside and deliver to a horizontal target.

The simulator owns fixture transforms. The controller receives a fitted
surface, an ordinary task request and live joint encoders. Only the named
analytic baseline solves IK for absolute poses.
"""

import time
from dataclasses import replace

import mujoco as mj
import numpy as np

from eva_twin.arm import LIMITS, solve
from eva_twin.motion import SEED
from eva_twin.part import CUP, CUPS, TOOL

from .control import DURATIONS, VALVE, Command, Inputs, execute, expert, jacobian, tip
from .deploy import policy
from .episode import Bench, digest, separation
from .grip import propose
from .incline_model import change, predict
from .incline_scene import SlopePlant
from .incline_vision import estimate
from .objects import PITCH
from .vision import Reject, choose, observe, read_tag
from .world import EDGE, STATION, snap

TITLES = {
  "slope": "ACT · 斜面姿态补偿",
  "slope_grip": "吸点网络 + 斜面 ACT",
  "slope_rule": "斜面逆解",
  "level": "ACT · 仅补高度",
  "hold5": "斜面 ACT · 不补 J5",
}
BASE = {k: "geometry" if k == "slope_rule" else "act_fk" for k in TITLES}


def approach(ctx, g, t, plane):
  x = plane.world(g.pose[:2])
  dz = (x[2] - plane.obs.top) / 1000.0
  target = ctx.spec(t)
  target[:3, 3] += change(plane.normal, dz, t == 1)
  target[:3, :3] = plane.rotation @ target[:3, :3]
  return target


class Controller:
  def __init__(self, name, ctx, plane, grasp, seed=31, tag=None):
    self.name = name
    self.normal = plane.normal
    self.position = plane.world(grasp.pose[:2]) * 0.001
    self.dz = self.position[2] - ctx.obs.top * 0.001
    self.goals = [approach(ctx, grasp, t, plane) for t in range(3)]
    self.net = policy(BASE[name], 31, tag=tag)
    self.seed = seed

  def next(self, ctx, t, enc):
    if self.name == "slope_rule":
      if t < 3:
        ref = SEED.copy()
        ref[5] = np.deg2rad(22.0 - ctx.grasp.pose[2])
        q = solve(self.goals[t], ref, tool_z=TOOL, margin=0.010)
        if q is None:
          raise Reject("reach")
      else:
        q = expert(ctx, t)
      return q, float(VALVE[t]), q.copy()
    base, p, _ = self.net.next(ctx, t, enc)
    if t >= 3:
      return base, p, base.copy()
    n = np.array([0.0, 0.0, 1.0]) if self.name == "level" else self.normal
    q = predict(base, n, self.dz, t == 1, self.seed)
    if self.name == "hold5":
      q[4] = base[4]
    return q, p, base


def shift(q, axis, distance):
  # Local compliant search only, no absolute inverse solve.
  dq = np.linalg.solve(jacobian(q), np.r_[axis * distance, 0.0, 0.0, 0.0])
  if (
    not np.isfinite(dq).all()
    or max(abs(dq)) > 0.23
    or np.any(abs(q + dq) >= LIMITS[:, 1] - 0.001)
  ):
    raise Reject("probe_limit")
  return dq


def pick(b, q, gate, normal, center):
  if not gate > 0.5:
    raise Reject("valve_guard")
  if not np.isfinite(q).all() or np.any(abs(q) >= LIMITS[:, 1] - 0.001):
    raise Reject("joint_limit")
  frame = tip(q)
  xyz = frame[:3, 3]
  gap = float((xyz - center) @ normal)
  lips = CUPS[:, :2] @ frame[:3, :2].T
  # Estimate signed clearance of the lowest lip before starting the probe.
  edge = CUP * np.linalg.norm(frame[:3, :2].T @ normal)
  lowest = gap + min(lips @ normal) - edge
  if lowest <= 0.0001 or gap > 0.0135 or -frame[2, 2] < np.cos(np.deg2rad(13.0)):
    raise Reject("approach_guard")
  if not (-0.38 < xyz[0] < -0.095 and abs(xyz[1]) < 0.26):
    raise Reject("workspace")
  if not b.move(q, "pick", seconds=DURATIONS[1]):
    raise Reject("overload")
  if b.bad_contacts:
    raise Reject("collision")
  dz = gap + 0.0013
  dq = shift(q, normal, -dz)
  n = int(np.ceil(max(0.36, dz / 0.012) / b.dt))
  u = np.arange(1, n + 1) / n
  curve = u**2 * (3 - 2 * u)
  v = 6 * u * (1 - u) / (n * b.dt)
  a = 6 * (1 - 2 * u) / (n * b.dt) ** 2
  b.phase = "probe"
  for j, w in enumerate(curve):
    pose = q + w * dq
    b.step(pose, v[j] * dq, a[j] * dq)
    b.command = pose
    if b.bad_contacts:
      raise Reject("collision")
    if b.cup_force > 9.0:
      raise Reject("contact_force")
    if b.touch.all():
      b.event("touch", travel_mm=float(1000 * dz * w))
      if not b.engage():
        raise Reject("edge")
      break
  else:
    raise Reject("unsealed")
  b.hold(0.032, "seal")
  if b.broken:
    raise Reject("overload")
  if not b.move(b.command + shift(b.command, normal, 0.010), "proof", seconds=0.32):
    raise Reject("overload")
  b.hold(0.04, "proof")
  if b.broken:
    raise Reject("overload")
  if b.bad_contacts:
    raise Reject("collision")
  if np.any(b.d.warning.number):
    raise Reject("solver")
  if b.saturated:
    raise Reject("saturation")
  if b.min_limit <= 0:
    raise Reject("joint_limit")


def degrees(a, b):
  return float(np.rad2deg(np.arccos(np.clip(a @ b, -1, 1))))


def grade(b, r, c, d, renderer):
  R = b.d.xmat[b.sample].reshape(3, 3)
  yaw = float(np.rad2deg(np.arctan2(R[1, 0], R[0, 0])))
  speed = float(np.linalg.norm(b.d.qvel[6:9]))
  r.update(
    placement_mm=float(np.linalg.norm(b.d.qpos[6:8] * 1000 - c.target[:2])),
    angle_deg=separation(yaw, c.target[2]),
    tilt_deg=degrees(R[:, 2], np.array([0.0, 0.0, 1.0])),
    height_mm=float(1000 * (b.d.qpos[8] - b.z0)),
    speed_m_s=speed,
  )
  flat = (
    "receiver" in b.supported
    and not b.holding
    and not b.broken
    and not b.bad_contacts
    and abs(r["height_mm"]) <= 2.0
    and r["tilt_deg"] < 3
    and speed < 0.01
  )
  r["landed"] = int(flat)
  final = snap(b, renderer, "place", True)
  d["post"] = final[0]
  try:
    obs = observe(*final, view="place")
    r["vision_verify"] = 1
    r["post_mm"] = float(np.linalg.norm(obs.center - c.target[:2]))
  except Reject:
    pass
  if not flat:
    raise Reject("unstable")
  if r["route"] != c.code:
    raise Reject("misread")
  if r["placement_mm"] > 6.0:
    raise Reject("position")
  if r["angle_deg"] > 5.0:
    raise Reject("heading")
  r.update(state="ok", success=1)


class InclineBench(Bench):
  def reset(self, c, record=False):
    if self.b is None or self.b.c.item != c.item:
      self.close()
      self.b = SlopePlant(c, record=record)
      self.r = mj.Renderer(self.b.m, EDGE, EDGE)
    else:
      self.b.record = record
      self.b.reset(c)
    return self.b

  def run(self, c, name, feed=None, record=False, seed=31, tag=None):
    b = self.reset(c, record)
    if feed is None:
      feed = snap(b, self.r, "pick", True)
    start = time.perf_counter()
    d = dict(
      rgb=feed[0],
      depth=feed[1],
      read=None,
      target=None,
      actions=[],
      encoder=[],
      raw=[],
      fields=[],
      times=[],
      predictions=[],
    )
    r = dict(
      seed=c.seed,
      kind=c.kind,
      scale=c.scale,
      task=c.task,
      noise=c.noise,
      method=name,
      feed=digest(*feed),
      slope=c.slope,
      azimuth=c.azimuth,
      seen=0,
      planned=0,
      picked=0,
      lifted=0,
      read=0,
      vented=0,
      landed=0,
      success=0,
      vision_verify=0,
      state="unknown",
      where=-1,
      n=0,
      route=None,
      route_expected=c.code,
      angle=None,
      offset_x=None,
      offset_y=None,
      candidates=None,
      min_edge=None,
      placement_mm=None,
      angle_deg=None,
      tilt_deg=None,
      height_mm=None,
      speed_m_s=None,
      post_mm=None,
      estimated_slope=None,
      normal_error=None,
      thickness_error=None,
      plane_mm=None,
      pick_error=None,
      normal_alignment=None,
      j5_pick=None,
      before_contact_drift=None,
      learned_steps=0,
      physical_calls=0,
      adapter_calls=0,
      delayed=0,
      calibrated=0,
      refit=0,
      vetoes=0,
      policy_ms=0.0,
      q_correction=0.0,
    )
    t = -1
    try:
      plane = estimate(*feed)
      obs = plane.obs
      r.update(
        seen=1,
        estimated_slope=degrees(plane.normal, np.array([0.0, 0.0, 1.0])),
        plane_mm=plane.residual,
      )
      d.update(plane=plane, obs=obs)
      if name == "slope_grip":
        g, quality = propose(obs)
        r["vetoes"] = int(quality["veto"])
        d["scoremap"] = quality
      else:
        g = choose(obs)
      r.update(
        planned=1,
        angle=g.roll,
        offset_x=g.rel[0],
        offset_y=g.rel[1],
        min_edge=float(min(g.margins)),
        candidates=g.valid_count,
      )
      xyz = plane.world(g.pose[:2])
      at_world = replace(g, pose=np.r_[xyz[:2], g.pose[2]])
      ctx = Inputs.start(obs, at_world, Command.of(c))
      d.update(grasp=g)
      controller = Controller(name, ctx, plane, g, seed, tag)
      for t in range(8):
        enc = b.d.qpos[:6].copy()
        tic = time.perf_counter()
        q, gate, base = controller.next(ctx, t, enc)
        if name != "slope_rule":
          r["learned_steps"] += 1
          r["physical_calls"] += 1
          r["adapter_calls"] += int(t < 3)
          d["predictions"].append((t, controller.net.predictions[-1][1]))
        r["policy_ms"] += (time.perf_counter() - tic) * 1.0e3
        r["n"] += 1
        r["q_correction"] = max(
          r["q_correction"], float(np.rad2deg(abs(q - base).max()))
        )
        d["actions"].append(np.r_[q, gate])
        d["raw"].append(base)
        d["fields"].append(ctx.fields())
        d["encoder"].append(enc)
        d["times"].append(b.d.time)
        if t == 1:
          tcp = tip(q)
          r.update(
            j5_pick=float(np.rad2deg(q[4])),
            normal_alignment=degrees(-tcp[:3, 2], plane.normal),
            pick_error=float(
              np.linalg.norm(tcp[:3, 3] - controller.goals[1][:3, 3]) * 1000
            ),
          )
          pick(b, q, gate, plane.normal, controller.position)
          r["picked"] = int(b.holding)
        else:
          execute(b, q, t, gate, ctx)
        if t == 2:
          r["lifted"] = int(b.holding and not b.supported)
          if not r["lifted"]:
            raise Reject("proof")
        if t == 3:
          fk = tip(b.d.qpos[:6])
          pitch = np.arctan2(fk[1, 2], -fk[2, 2])
          if (
            abs(pitch - PITCH * ctx.command.sign) > 0.06982
            or np.linalg.norm(fk[:3, 3] - STATION) > 0.017
          ):
            raise Reject("reader_pose")
          image = snap(b, self.r, "reader" + str(int(ctx.command.sign > 0)))
          d["read"] = image
          route, _ = read_tag(image)
          ctx = ctx.reveal(route, image)
          r.update(route=route, read=1)
          d["target"] = ctx.target
          b.event("scan_result", value=route)
        if t == 5:
          r["vented"] = int(not b.holding)
      grade(b, r, c, d, self.r)
    except Reject as e:
      r.update(state=str(e), where=t)
      if b.broken:
        b.command = b.d.qpos[:6].copy()
        b.hold(0.32, "fault")
    if record and b.records[-1][0] != b.steps:
      b.capture()
    if "plane" in d:
      # These errors are logged only after the rollout.
      r["normal_error"] = degrees(d["plane"].normal, c.surface()[:, 2])
      r["thickness_error"] = abs(float(d["plane"].thickness - c.item.height))
    if record and len(d["times"]) >= 2:
      a = min(b.records, key=lambda x: abs(x[0] * b.dt - d["times"][0]))
      y = min(b.records, key=lambda x: abs(x[0] * b.dt - d["times"][1]))
      r["before_contact_drift"] = float(np.linalg.norm(a[2][6:9] - y[2][6:9]) * 1.0e3)
    r.update(
      seconds=float(b.d.time),
      physics_and_vision_ms=(time.perf_counter() - start) * 1.0e3,
      warnings=int(b.d.warning.number.sum()),
      saturation=int(b.saturated),
      min_limit=float(np.rad2deg(b.min_limit)),
      collisions=len(b.bad_contacts),
      slip_mm=b.slip * 1000,
      normal_peak=float(b.touch_peak),
      penetration_mm=b.penetration_mm,
      rating_n=float(b.seal.newtons),
      load_n=float(b.peak_load.max()),
      energy_j=b.energy,
      travel_deg=float(np.rad2deg(b.delta_q.sum())),
      **{f"j{j + 1}_range": float(v) for j, v in enumerate(np.rad2deg(b.jhi - b.jlo))},
    )
    d.update(info=r, events=b.events)
    return d
