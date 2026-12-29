"""Torque-driven single-arm manipulation with three independent, breakable seals."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np

from . import part as P
from .arm import DOWN, LIMITS, pose, rz, solve
from .scene import EFFORT, build

SEED = np.deg2rad([-15.0, 8.0, -155.0, -117.0, 0.0, 0.0])
KP = np.array([290.0, 350.0, 220.0, 90.0, 60.0, 42.0])
KV = np.array([9.8, 12.0, 6.0, 1.8, 1.3, 0.74])
MAX_SPEED = np.array([1.65, 1.55, 1.7, 2.0, 2.0, 2.4])
MAX_ACCEL = np.array([5.0, 5.0, 6.0, 7.0, 7.0, 8.0])
LIFT = 0.183
SCAN = 0.208


def waypoint(xy, z, yaw=-np.pi / 2, q0=SEED):
  target = pose(rz(yaw) @ DOWN, np.r_[xy, z])
  result = solve(target, q0, tool_z=P.TOOL)
  if result is None:
    raise ValueError(f"Unreachable target {xy} at {z}")
  return result


def duration(delta, scale=1):
  # Bounds follow from the maxima of quintic blend velocity and acceleration.
  return float(
    max(
      0.18,
      1.875 * np.max(abs(delta) / MAX_SPEED),
      np.sqrt(5.774 * np.max(abs(delta) / MAX_ACCEL)),
    )
    * scale
  )


@dataclass(frozen=True)
class Seal:
  # Bench assumptions, not a pump data sheet. Pressure in kPa, effective
  # contact area 60% of a nominal 17 mm circular lip. Rated per suction cup.
  pressure: float = 19.0
  efficiency: float = 0.60
  shear: float = 0.55
  tolerance: float = 0.0009
  trip_time: float = 0.018

  @property
  def newtons(self):
    return self.pressure * 1000 * self.efficiency * np.pi * P.CUP**2


class Cell:
  waypoint = staticmethod(waypoint)

  def __init__(self, model=None, seal=Seal(), record=False):
    self.m = m = build() if model is None else model
    self.d = mj.MjData(m)
    self.dt = float(m.opt.timestep)
    self.sample_stride = max(1, round(0.020 / self.dt))
    self.record = record
    self.seal = seal
    self._M = np.empty((m.nv, m.nv))
    self._jac = np.empty((3, m.nv))
    self.tool = m.body("tool").id
    self.sample = m.body("sample").id
    self.reference_mass = float(m.body_mass[self.sample])
    self.reference_inertia = m.body_inertia[self.sample].copy()
    self.lips = [m.site(f"lip{i}").id for i in range(3)]
    self.cup_ids = {m.geom(f"cup{i}").id: i for i in range(3)}
    self.plate_id = m.geom("plate").id
    self.support = {m.geom(k).id for k in ("conveyor", "receiver", "desk")}
    self.reset()

  def reset(self, xy=P.PICK, yaw=0.0, seal=None, offset=(0.0, 0.0)):
    if seal is not None:
      self.seal = seal
    m, d = self.m, self.d
    corners = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * P.PLATE / 2
    if not np.all(np.linalg.norm(corners + offset, axis=1) < P.R):
      raise ValueError("Insert extends beyond the part")
    m.body_pos[m.body("insert").id, :2] = offset
    # MuJoCo caches body_invweight0 for the welded insert. Recompute it only
    # after both the new mass and its new in-plane position have been supplied.
    mj.mj_setConst(m, d)
    mj.mj_resetData(m, d)
    # Initialization is the only assignment of object coordinates.
    d.qpos[6:9] = [*xy, P.Z0 + 0.00004]
    d.qpos[9:13] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    self.command = self.waypoint(P.STAGE, SCAN)
    self.start_wrist = self.command[5]
    d.qpos[:6] = self.command
    self.records = []
    self.events = []
    self.steps = 0
    self.phase = "ready"
    self.slip = 0.0
    self.peak_load = np.zeros(3)
    self.peak_torque = np.zeros(6)
    self.free_peak = np.zeros(3)
    self.min_share = np.inf
    self.peak_imbalance = 0.0
    self.peak_speed = np.zeros(6)
    self.min_limit = np.inf
    self.peak_error = 0.0
    self.over = np.zeros(3)
    self.broken = False
    self.nhit = 0
    self.saturated = 0
    self.max_height = 0.0
    self.seal_clearance = None
    self.targets = []
    self.loads = np.zeros(3)
    self.supported = set()
    self.touch = np.zeros(3, bool)
    self.bad_contacts = set()
    self.holding = False
    self.displaced = None
    mj.mj_forward(m, d)
    self.capture()
    self.hold(0.13, "localize")

  def event(self, kind, **extra):
    self.events.append(dict(t=round(self.d.time, 5), kind=kind, **extra))

  def capture(self):
    if self.record:
      d = self.d
      self.records.append(
        (
          self.steps,
          self.phase,
          d.qpos.copy(),
          d.qvel[:6].copy(),
          d.ctrl.copy(),
          d.eq_active.copy(),
          self.loads.copy(),
        )
      )

  def check_contacts(self):
    m, d = self.m, self.d
    self.touch.fill(False)
    self.supported.clear()
    if not d.ncon:
      return
    # Check all manifolds, but coalesce duplicate contact pairs.
    pairs = np.unique(d.contact.geom, axis=0) if d.ncon > 50 else d.contact.geom
    for a, b in pairs:
      if a == self.plate_id and b in self.cup_ids:
        self.touch[self.cup_ids[b]] = True
      elif b == self.plate_id and a in self.cup_ids:
        self.touch[self.cup_ids[a]] = True
      elif a in self.support and m.geom_bodyid[b] == self.sample:
        self.supported.add(m.geom(a).name)
      elif b in self.support and m.geom_bodyid[a] == self.sample:
        self.supported.add(m.geom(b).name)
      else:
        self.bad_contacts.add(tuple(sorted((m.geom(a).name, m.geom(b).name))))
        self.nhit += 1

  def engage(self):
    d, m = self.d, self.m
    rel = (d.site_xpos[self.lips] - d.xpos[self.sample]) @ d.xmat[self.sample].reshape(
      3, 3
    )
    pad = m.body_pos[m.body("insert").id, :2]
    margins = P.PLATE / 2 - P.CUP - np.max(abs(rel[:, :2] - pad), axis=1)
    self.seal_clearance = margins.copy()
    # Contact switches and the lip boundary govern the simulated valve.
    # No pose returned here is fed into localization or motion planning.
    ok = self.touch & (abs(rel[:, 2]) < self.seal.tolerance) & (margins >= 0)
    if not np.all(ok):
      self.event(
        "seal_rejected", touch=self.touch.tolist(), margin_mm=(1000 * margins).tolist()
      )
      return False
    # Use the uncompressed lip plane. Freezing the small indentation from
    # seating would make the contact and seal fight throughout the lift.
    rel[:, 2] = 0.0
    m.eq_data[:3, 3:6] = rel
    d.eq_active[:3] = 1
    self.holding = True
    self.seal_start = d.time
    self.event("seal_on")
    return True

  def release(self):
    self.d.eq_active[:3] = 0
    self.holding = False
    self.loads.fill(0.0)
    self.event("vent")

  def load_check(self):
    # Connect constraints are first in the solver. Each 3-vector is
    # resolved in world XYZ; only tensile axial load consumes vacuum.
    d = self.d
    active = np.flatnonzero(d.eq_active)
    ids = d.efc_id[: 3 * len(active) : 3]
    if not np.array_equal(ids, active):
      raise RuntimeError("Unexpected equality force ordering")
    rot = d.xmat[self.tool].reshape(3, 3)
    forces = d.efc_force[: 3 * len(active)].reshape(-1, 3) @ rot
    tension = np.maximum(0.0, forces[:, 2])
    self.loads.fill(0.0)
    self.loads[active] = np.sqrt(
      tension**2 + (forces[:, 0] ** 2 + forces[:, 1] ** 2) / self.seal.shear**2
    )
    self.peak_load = np.maximum(self.peak_load, self.loads)
    if d.qpos[8] > P.Z0 + 0.012 and not self.supported:
      self.free_peak = np.maximum(self.free_peak, self.loads)
      self.peak_imbalance = max(self.peak_imbalance, float(np.ptp(self.loads)))
      self.min_share = min(self.min_share, float(np.min(forces[:, 2])))
    self.over = np.where(self.loads > self.seal.newtons, self.over + self.dt, 0.0)
    rel = (d.site_xpos[self.lips] - d.xpos[self.sample]) @ d.xmat[self.sample].reshape(
      3, 3
    )
    slip = np.linalg.norm(rel - self.m.eq_data[:3, 3:6], axis=1)
    self.slip = max(self.slip, float(max(slip)))
    fail = (self.over >= self.seal.trip_time - 1e-10) | (slip > 0.0015)
    if np.any(fail):
      self.event("overload", cups=np.flatnonzero(fail).tolist())
      self.broken = True
      self.release()  # common vacuum line vents on first sustained failure

  def step(self, q, qd, qdd):
    m, d = self.m, self.d
    # Gravity/Coriolis + inertial feed-forward + encoder PD. Nominal load
    # compensation uses a fixed mass/COM, never the randomized true mass.
    mj.mj_fullM(m, self._M, d.qM)
    e = q - d.qpos[:6]
    tau = (
      KP * e
      + KV * (qd - d.qvel[:6])
      + d.qfrc_bias[:6]
      + self._M[:6, :6] @ qdd
      + m.dof_damping[:6] * qd
    )
    if self.holding:
      p = d.xpos[self.tool] + d.xmat[self.tool].reshape(3, 3)[:, 2] * (P.TOOL + 0.027)
      mj.mj_jac(m, d, self._jac, None, p, self.tool)
      # Smoothly transfer support from the conveyor into the gripper.
      u = min(1.0, (d.time - self.seal_start) / 0.070)
      tau += (3.0 - 2.0 * u) * u * u * P.MASS * 9.81 * self._jac[2, :6]
    self.saturated += int(np.any(abs(tau) > EFFORT))
    d.ctrl[:] = np.clip(tau, -EFFORT, EFFORT)
    mj.mj_step(m, d)
    self.steps += 1
    self.check_contacts()
    if self.holding:
      self.load_check()
    self.peak_torque = np.maximum(self.peak_torque, abs(d.ctrl))
    self.peak_speed = np.maximum(self.peak_speed, abs(d.qvel[:6]))
    self.min_limit = min(self.min_limit, float(np.min(LIMITS[:, 1] - abs(d.qpos[:6]))))
    self.peak_error = max(self.peak_error, float(abs(e).max()))
    self.max_height = max(self.max_height, float(d.qpos[8]))
    if self.steps % self.sample_stride == 0:
      self.capture()

  def move(self, goal, phase, scale=1.0, seconds=0.0):
    self.phase = phase
    delta = goal - self.command
    steps = int(np.ceil(max(seconds, duration(delta, scale)) / self.dt))
    t = np.arange(1, steps + 1) / steps
    w = t**3 * (10 - 15 * t + 6 * t**2)
    speed = (30 * t**2 * (1 - t) ** 2) / (steps * self.dt)
    acc = (60 * t * (1 - t) * (1 - 2 * t)) / (steps * self.dt) ** 2
    self.targets.append((self.steps, phase, goal.copy(), steps))
    for q, qd, qdd in zip(
      self.command + w[:, None] * delta, speed[:, None] * delta, acc[:, None] * delta
    ):
      self.step(q, qd, qdd)
      if self.broken:
        return False
    self.command = goal.copy()
    return True

  def hold(self, seconds, phase):
    self.phase = phase
    z = np.zeros(6)
    for _ in range(int(np.ceil(seconds / self.dt))):
      self.step(self.command, z, z)
    mj.mj_forward(self.m, self.d)

  def seat(self, xy, yaw):
    self.move(self.waypoint(xy, P.Z0 - 0.000055, yaw), "seat", seconds=0.31)
    self.hold(0.12, "seat")
    return self.engage()

  def acquire(self, xy, angle=0.0, scale=1.0):
    # Pull off along the tool axis before sweeping across the workcell.
    for height, phase, sec in [
      (LIFT, "approach", 0.0),
      (P.Z0 + 0.009, "approach", 0.55),
    ]:
      self.move(self.waypoint(xy, height, -np.pi / 2 + angle), phase, seconds=sec)
    if not self.seat(xy, -np.pi / 2 + angle):
      return False
    if not self.move(
      self.waypoint(xy, P.Z0 + 0.013, -np.pi / 2 + angle),
      "proof_lift",
      seconds=0.38 * scale,
    ):
      return False
    self.hold(0.10, "proof_lift")
    if self.broken or not self.move(
      self.waypoint(xy, LIFT, -np.pi / 2 + angle), "lift", seconds=0.56 * scale
    ):
      return False
    if not self.move(
      self.waypoint(P.STAGE, SCAN, -np.pi / 2 + angle),
      "transfer",
      scale=scale,
      seconds=0.82 * scale,
    ):
      return False
    self.hold(0.12, "settle")
    return self.holding

  def index(self, j6, xy=P.STAGE, height=SCAN, scale=1.0):
    q = self.waypoint(xy, height)
    if not abs(j6) <= LIMITS[5, 1] - 0.02:
      raise ValueError("Unreachable wrist index")
    q[5] = j6
    if not self.move(q, "index", scale):
      return False
    self.hold(0.092, "inspect")
    self.event("expose", j6=float(self.d.qpos[5]))
    return self.holding

  def place(self, xy=P.DROP, angle=0.0, scale=1.0):
    for z, phase, sec in [
      (LIFT, "return", 0.82),
      (P.Z0 + 0.011, "lower", 0.55),
      (P.Z0 + 0.00075, "lower", 0.34),
    ]:
      if not self.move(
        self.waypoint(xy, z, -np.pi / 2 + angle),
        phase,
        scale=scale,
        seconds=sec * scale,
      ):
        return False
    self.hold(0.08, "seat_out")
    if not self.holding:
      return False
    self.release()
    self.hold(0.10, "release")
    self.move(
      self.waypoint(xy, P.Z0 + 0.014, -np.pi / 2 + angle), "withdraw", seconds=0.34
    )
    self.move(self.waypoint(xy, LIFT, -np.pi / 2 + angle), "withdraw", seconds=0.52)
    self.hold(0.24, "done")
    return "receiver" in self.supported

  def metrics(self):
    d = self.d
    xy_err = np.linalg.norm(d.qpos[6:8] - P.DROP)
    tilt = np.degrees(np.arccos(np.clip(d.xmat[self.sample, 8], -1, 1)))
    success = (
      not self.broken
      and "receiver" in self.supported
      and xy_err < 0.008
      and abs(d.qpos[8] - P.Z0) < 0.002
      and tilt < 3
      and not self.bad_contacts
      and self.min_limit > 0
      and not self.holding
      and "desk" not in self.supported
      and not np.any(d.warning.number)
    )
    return dict(
      success=bool(success),
      seconds=float(d.time),
      steps=self.steps,
      height_mm=1000 * (self.max_height - P.Z0),
      slip_mm=self.slip * 1000,
      placement_mm=float(xy_err * 1000),
      tilt_deg=float(tilt),
      limit_margin_deg=float(np.degrees(self.min_limit)),
      peak_error_deg=float(np.degrees(self.peak_error)),
      peak_speed=self.peak_speed.tolist(),
      peak_torque=self.peak_torque.tolist(),
      saturated=self.saturated,
      peak_load_n=self.peak_load.tolist(),
      free_peak_n=self.free_peak.tolist(),
      imbalance_n=self.peak_imbalance,
      seal_rating_n=float(self.seal.newtons),
      broken=bool(self.broken),
      contacts=sorted(self.bad_contacts),
      warnings=int(d.warning.number.sum()),
    )
