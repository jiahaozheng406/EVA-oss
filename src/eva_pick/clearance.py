"""Optional RGB-D clearance before turning away from a nearby second item.

The ACT command is not replaced by an inverse solution. A short, local
encoder-space clearance segment precedes the original predicted lift.
"""

import cv2
import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from eva_twin.arm import LIMITS
from eva_twin.motion import MAX_ACCEL, MAX_SPEED

from .bare import detect
from .control import jacobian, tip
from .pair import PairBench
from .pair_scene import PairPlant
from .vision import Reject
from .world import EDGE, TABLE

LIMIT = 12.0
EXTRA = 8.0
TITLES = {"clear": "ACT · 近物直提", "clear_rule": "几何 · 近物直提"}


def boundary(obs):
  contours, _ = cv2.findContours(
    obs.surface.astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
  )
  uv = max(contours, key=cv2.contourArea)[:, 0].astype(float)
  return (uv - obs.mass_center_px) * [obs.pitch_mm, -obs.pitch_mm] + obs.center


def plan(detections):
  if len(detections) != 2:
    return None, None
  a, b = [v.obs for v in detections.values()]
  # Each silhouette has a different pixel-to-plane scale. Compare in table mm.
  nearest = cKDTree(boundary(a)).query(boundary(b), k=1)[0]
  gap = max(0.0, float(nearest.min() - (a.pitch_mm + b.pitch_mm) * 0.5))
  height = a.top + b.top - 1000 * TABLE + EXTRA
  return gap, height


def segment(start, to_z, dt):
  """Piecewise differential kinematics, then one continuous quintic clock."""
  q0 = tip(start)
  dz = to_z - q0[2, 3]
  if dz <= 0:
    return None
  if dz > 0.085:
    raise Reject("probe_limit")
  knots = np.linspace(0.0, 1.0, max(5, 2 + int(dz / 0.00175)))
  q = start.copy()
  joints = [q.copy()]
  for w in knots[1:]:
    pos = q0[:3, 3] + [0.0, 0.0, w * dz]
    delta = np.r_[pos - tip(q)[:3, 3], np.zeros(3)]
    dq = np.linalg.solve(jacobian(q), delta)
    if not np.isfinite(dq).all() or max(abs(dq)) > 0.12:
      raise Reject("probe_limit")
    q = q + dq
    joints.append(q)
  spline = CubicSpline(knots, np.stack(joints), axis=0)
  u = np.linspace(0, 1, 201)

  def sample(t):
    h = t**3 * (10.0 - 15.0 * t + 6.0 * t * t)
    dh = 30.0 * t**2 * (1 - t) ** 2
    ddh = 60.0 * t * (1.0 - t) * (1.0 - 2.0 * t)
    q = spline(h)
    dq = spline(h, 1) * dh[:, None]
    ddq = spline(h, 2) * dh[:, None] ** 2 + spline(h, 1) * ddh[:, None]
    return q, dq, ddq

  _, v, a = sample(u)
  duration = max(
    0.39,
    1.04 * float(np.max(abs(v) / MAX_SPEED)),
    1.04 * float(np.sqrt(np.max(abs(a) / MAX_ACCEL))),
  )
  n = int(np.ceil(duration / dt))
  q, v, a = sample(np.arange(1, n + 1) / n)
  if np.any(abs(q) >= LIMITS[:, 1] - 0.001):
    raise Reject("joint_limit")
  if np.any(abs(v) / (dt * n) > MAX_SPEED) or np.any(
    abs(a) / (dt * n) ** 2 > MAX_ACCEL
  ):
    raise Reject("probe_limit")
  return q, v / (dt * n), a / (dt * n) ** 2


class ClearPlant(PairPlant):
  def reset(self, task=None):
    self.gap = None
    self.min_gap = None
    self.raise_to = None
    self.cleared = 0
    self.straight_seconds = 0.0
    self.lateral = 0.0
    return super().reset(task)

  def move(self, goal, phase, scale=1.0, seconds=0.0):
    if phase == "lift" and self.gap is not None and self.gap < LIMIT and self.holding:
      z = min(0.148, 0.001 * self.raise_to)
      seq = segment(self.command, z, self.dt)
      if seq is not None:
        self.cleared += 1
        self.phase = "straight"
        self.event("straight", gap=self.gap, z=1000 * z)
        start = tip(self.d.qpos[:6])[:2, 3]
        for i, (q, v, a) in enumerate(zip(*seq)):
          self.step(q, v, a)
          self.command = q
          self.straight_seconds += self.dt
          if self.broken:
            return False
          if self.bad_contacts:
            raise Reject("collision")
          if i % 5 == 0:
            self.lateral = max(
              self.lateral,
              float(np.linalg.norm(tip(self.d.qpos[:6])[:2, 3] - start) * 1e3),
            )
    return super().move(goal, phase, scale=scale, seconds=seconds)


class ClearBench(PairBench):
  def __init__(self):
    super().__init__(self.view)

  def view(self, rgb, z, view="pick"):
    detections = detect(rgb, z, view)
    if view == "pick":
      self.b.gap, self.b.raise_to = plan(detections)
      if self.b.gap is not None:
        self.b.min_gap = self.b.gap
    return detections

  def reset(self, c, record=False):
    if self.b is None or self.b.items != tuple(i.item for i in c.items):
      self.close()
      self.b = ClearPlant(c, record)
      self.r = mj.Renderer(self.b.m, EDGE, EDGE)
    else:
      self.b.record = record
      self.b.reset(c)
    return self.b

  def run(self, c, policy, feed=None, record=False):
    result = super().run(c, policy, feed, record)
    b = self.b
    result["info"].update(
      gap_mm=b.min_gap,
      cleared=b.cleared,
      straight_s=b.straight_seconds,
      lateral_mm=b.lateral,
    )
    return result
