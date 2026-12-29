"""Controller boundary: visual measurements in, joint commands and valve out.

Only the rule baselines call the full inverse solver. Learned policies output
six absolute joint keyframes plus nozzle states. A common blind, short contact
probe, acceleration-continuous quintic timing and joint PD layer execute
each policy. The optional bounded corrector is evaluated separately.
"""

from dataclasses import dataclass

import numpy as np

from eva_twin.arm import DOWN, LIMITS, chain, pose, rx, rz, solve
from eva_twin.motion import SEED
from eva_twin.part import TOOL

from .objects import PITCH, destination
from .plant import HOME
from .vision import Reject, tiles, transport
from .world import STATION

VALVE = (0, 1, 1, 1, 1, 0, 0, 0)
STEPS = ("approach", "pick", "lift", "scan", "turn", "put", "withdraw", "home")
DURATIONS = (0.72, 0.57, 0.62, 0.94, 0.94, 0.59, 0.57, 0.79)
CLEARANCE = 0.150
CONTACT = 0.0045
LAND = 0.0024


def tip(q):
  a = chain(q)[-1].copy()
  a[:3, 3] += TOOL * a[:3, 2]
  return a


def requested(xyz_yaw, z):
  return pose(rz(np.deg2rad(xyz_yaw[2] - 90)) @ DOWN, np.r_[0.001 * xyz_yaw[:2], z])


@dataclass(frozen=True)
class Command:
  sign: int
  task: str
  user: tuple

  @classmethod
  def of(cls, scene):
    return cls(
      scene.pitch,
      scene.task,
      (0.0, 0.0, 0.0) if scene.task == "sort" else (scene.dx, scene.dy, scene.heading),
    )


@dataclass(frozen=True)
class Inputs:
  image: np.ndarray
  code_image: np.ndarray
  command: Command
  obs: object
  grasp: object
  route: int
  target: np.ndarray
  finish: np.ndarray

  @classmethod
  def start(cls, obs, g, cmd):
    return cls(
      tiles(obs, g),
      np.zeros((64, 64, 3), "u1"),
      cmd,
      obs,
      g,
      -1,
      np.zeros(3),
      np.zeros(3),
    )

  def reveal(self, route, frame):
    import cv2

    target = destination(self.command.task, route, self.command.user)
    return Inputs(
      self.image,
      cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA),
      self.command,
      self.obs,
      self.grasp,
      route,
      target,
      transport(self.obs, self.grasp, target),
    )

  def spec(self, t):
    z = self.obs.top * 0.001
    if t in (0, 1, 2):
      return requested(self.grasp.pose, z + CONTACT if t == 1 else CLEARANCE)
    if t == 3:
      return pose(
        rx(self.command.sign * PITCH)
        @ rz(np.deg2rad(-90 + self.grasp.pose[2] * 0.52))
        @ DOWN,
        STATION,
      )
    if t in (4, 5, 6):
      if self.route < 0:
        raise ValueError("Reader not yet available")
      return requested(self.finish, z + LAND if t == 5 else CLEARANCE)
    if t == 7:
      return tip(HOME)
    raise ValueError(t)

  def fields(self):
    # Compact features derived only from the actual RGB-D acquisition and
    # currently available destination. No IK angles or hidden labels.
    g = self.grasp
    return np.array(
      [
        *g.pose,
        self.obs.top,
        *g.rel,
        g.roll,
        self.command.sign,
        *self.finish,
        *self.target,
        *g.margins,
        self.obs.yaw,
        *self.obs.center,
      ],
      dtype="f4",
    )


def expert(ctx, t):
  if t == 7:
    return HOME.copy()
  T = ctx.spec(t)
  # The last joint can be initialized from heading, avoiding a branch jump.
  guess = SEED.copy()
  if t != 3:
    p = ctx.grasp.pose if t <= 2 else ctx.finish
    guess[5] = np.deg2rad((22.0 if t < 3 else -52.0) - p[2])
  if np.any(abs(guess) > LIMITS[:, 1] - 0.012):
    raise Reject("reach")
  q = solve(T, guess, tool_z=TOOL, margin=0.010)
  if q is None:
    raise Reject("reach")
  return q


class Rule:
  def __init__(self, name="geometry"):
    if name not in ("geometry", "legacy", "center"):
      raise ValueError(name)
    self.name = name

  def next(self, ctx, t, encoder):
    q = expert(ctx, t)
    return q, float(VALVE[t]), q.copy()


def jacobian(q):
  f = chain(q)[1:]
  axes = f[:, :3, 2]
  xyz = f[:, :3, 3]
  return np.vstack([np.cross(axes, xyz[-1] + TOOL * axes[-1] - xyz).T, axes.T])


def vertical(q, delta):
  # Local translation along world Z. No access to the object's pose.
  j = jacobian(q)
  d = np.linalg.solve(j, np.array([0.0, 0.0, delta, 0.0, 0.0, 0.0]))
  if (
    not np.isfinite(d).all()
    or np.max(abs(d)) > 0.24
    or np.any(abs(q + d) >= LIMITS[:, 1] - 0.001)
  ):
    raise Reject("probe_limit")
  return q + d


def guard(q, t, ctx):
  if (
    q.shape != (6,)
    or not np.isfinite(q).all()
    or np.any(abs(q) >= LIMITS[:, 1] - 0.001)
  ):
    raise Reject("joint_limit")
  p = tip(q)
  if t in (1, 5):
    gap = p[2, 3] - 0.001 * ctx.obs.top
    if gap < 0.0002 or gap > 0.0135 or -p[2, 2] < np.cos(np.deg2rad(3.5)):
      raise Reject("approach_guard")
  if t in (0, 2, 4, 6) and not (0.123 < p[2, 3] < 0.191):
    raise Reject("lift_guard")
  if t in (3, 7) and not (0.152 < p[2, 3] < 0.253):
    raise Reject("transfer_guard")
  if not (-0.38 < p[0, 3] < -0.095 and abs(p[1, 3]) < 0.26):
    raise Reject("workspace")


def probe(b, q, top):
  # Traverse the last few millimetres with a compliant, force-limited touch.
  # The delta uses only encoder FK and the measured height, with a 1.3 mm
  # search reserve. The physical stop uses all three contact switches.
  dz = tip(q)[2, 3] - 0.001 * top + 0.0013
  delta = vertical(q, -dz) - q
  b.phase = "probe"
  n = int(np.ceil(max(0.36, dz / 0.012) / b.dt))
  u = np.arange(1, n + 1) / n
  curve = u * u * (3 - 2 * u)
  v = (6 * u * (1 - u)) / (n * b.dt)
  a = 6 * (1 - 2 * u) / (n * b.dt) ** 2
  for i, z in enumerate(curve):
    now = q + z * delta
    b.step(now, v[i] * delta, a[i] * delta)
    b.command = now
    if b.touch.all():
      b.event("touch", travel_mm=round(dz * z * 1000, 5))
      if not b.engage():
        raise Reject("edge")
      return
    if b.cup_force > 9.0:
      raise Reject("contact_force")
  raise Reject("unsealed")


def execute(b, q, t, valve, ctx):
  if (valve > 0.5) != bool(VALVE[t]):
    raise Reject("valve_guard")
  guard(q, t, ctx)
  if not b.move(q, STEPS[t], seconds=DURATIONS[t]):
    raise Reject("overload")
  if b.bad_contacts:
    raise Reject("collision")
  if t == 1:
    probe(b, q, ctx.obs.top)
    b.hold(0.032, "seal")
    if b.broken:
      raise Reject("overload")
    b.move(vertical(b.command, 0.010), "proof", seconds=0.32)
    b.hold(0.04, "proof")
  if t == 3:
    b.hold(0.096, "read")
  if t == 5:
    b.hold(0.07, "settle")
    if not b.holding:
      raise Reject("overload")
    b.release()
    b.hold(0.116, "vent")
    b.move(vertical(b.command, 0.012), "clear", seconds=0.36)
  if t == 7:
    b.hold(0.254, "done")
  if b.bad_contacts:
    raise Reject("collision")
  if b.broken:
    raise Reject("overload")
  if np.any(b.d.warning.number):
    raise Reject("solver")
  if b.min_limit <= 0.0:
    raise Reject("joint_limit")
  if b.saturated:
    raise Reject("saturation")
