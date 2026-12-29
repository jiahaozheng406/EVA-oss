"""One torque driven EVA. No object pose assignments after reset."""

import mujoco as mj
import numpy as np

from eva_twin import part as P
from eva_twin.bench import adjust_mass
from eva_twin.motion import Cell, Seal, waypoint

from .world import TABLE, appearance, build

HOME = waypoint(P.STAGE, 0.212)
A = np.linspace(0, 2 * np.pi, 96, endpoint=False)
RIM = P.CUP * np.stack([np.cos(A), np.sin(A)], axis=1)
RIM = np.vstack([np.zeros((1, 2)), RIM * 0.5, RIM])


class Plant(Cell):
  def __init__(self, c, record=False, support="points"):
    self.c = c
    super().__init__(model=build(c.item, support), record=record)

  def reset(self, c=None):
    if c is not None:
      if self.c.item != c.item:
        raise ValueError("A new rigid object needs its own MJCF")
      self.c = c
    m, d = self.m, self.d
    c = self.c
    self.seal = Seal(c.pressure)
    appearance(m, c)
    adjust_mass(self, c.mass * 0.001)
    mj.mj_setConst(m, d)
    mj.mj_resetData(m, d)
    self.z0 = TABLE + c.item.height * 0.001
    self.command = HOME.copy()
    self.start_wrist = HOME[-1]
    d.qpos[:6] = HOME
    d.qpos[6:9] = [0.001 * c.x, 0.001 * c.y, self.z0 + 0.00004]
    h = np.deg2rad(c.yaw / 2)
    d.qpos[9:13] = [np.cos(h), 0.0, 0.0, np.sin(h)]
    self.records = []
    self.events = []
    self.steps = 0
    self.phase = "ready"
    self.slip = 0.0
    self.peak_load = np.zeros(3)
    self.peak_torque = np.zeros(6)
    self.free_peak = np.zeros(3)
    self.peak_imbalance = 0.0
    self.min_share = np.inf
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
    self.push = None
    if c.noise in ("slide", "combined"):
      rng = np.random.default_rng(203405 + c.seed)
      angle = rng.uniform(-np.pi, np.pi)
      acc = rng.uniform(10.8, 14.5)
      self.push = c.mass * 0.001 * acc * np.array([np.cos(angle), np.sin(angle)])
    self.cup_force = 0.0
    self.touch_peak = 0.0
    self.penetration_mm = 0.0
    self.touch_durations = np.zeros(3)
    self.collision_ids = {
      i for i in range(m.ngeom) if m.geom_bodyid[i] == self.sample and m.geom_contype[i]
    }
    self._wrench = np.zeros(6)
    self.seal_checked = False
    self.tcp_at_seal = None
    self.energy = 0.0
    self.delta_q = np.zeros(6)
    self.jlo = HOME.copy()
    self.jhi = HOME.copy()
    mj.mj_forward(m, d)
    self.capture()
    self.hold(0.1, "observe")

  def check_contacts(self):
    d = self.d
    self.touch.fill(False)
    self.supported.clear()
    self.cup_force = 0.0
    if d.ncon:
      self.penetration_mm = max(
        self.penetration_mm, -1000 * float(d.contact.dist.min())
      )
    for j, (i, k) in enumerate(d.contact.geom):
      if i in self.collision_ids:
        i, k = k, i
      if k in self.collision_ids and i in self.cup_ids:
        self.touch[self.cup_ids[i]] = True
        if self.phase in ("probe", "pick", "seal"):
          mj.mj_contactForce(self.m, d, j, self._wrench)
          self.cup_force += self._wrench[0]
      elif k in self.collision_ids and i in self.support:
        self.supported.add(self.m.geom(i).name)
      else:
        self.bad_contacts.add(tuple(sorted((self.m.geom(i).name, self.m.geom(k).name))))
        self.nhit += 1
    self.touch_peak = max(self.touch_peak, self.cup_force)

  def step(self, q, qd, qdd):
    # A bounded 36 ms impulse simulates residual motion after imaging.
    # No teleportation, constraint on the object, or pre-labelled shift.
    if self.push is not None and 51 <= self.steps <= 69:
      self.d.xfrc_applied[self.sample, :2] = self.push if self.steps < 69 else 0.0
    super().step(q, qd, qdd)
    d = self.d
    self.jlo = np.minimum(self.jlo, d.qpos[:6])
    self.jhi = np.maximum(self.jhi, d.qpos[:6])
    self.delta_q += self.dt * np.abs(d.qvel[:6])
    self.energy += self.dt * float(np.sum(np.abs(d.ctrl * d.qvel[:6])))

  def engage(self):
    """Unilateral contact plus a sealed lip, prior to enabling three force constraints."""
    m, d = self.m, self.d
    rel = (d.site_xpos[self.lips] - d.xpos[self.sample]) @ d.xmat[self.sample].reshape(
      3, 3
    )
    points = (rel[:, None, :2] + RIM) * 1000.0
    valid = self.c.item.usable(points).all(1)
    self.seal_checked = True
    ok = self.touch & (np.abs(rel[:, 2]) < self.seal.tolerance) & valid
    if not ok.all():
      self.event(
        "seal_rejected",
        touch=self.touch.tolist(),
        footprint=valid.tolist(),
        dz=(rel[:, 2] * 1000).tolist(),
      )
      return False
    self.tcp_at_seal = rel[:, :2].mean(0) * 1000.0
    rel[:, 2] = 0.0
    m.eq_data[:3, 3:6] = rel
    d.eq_active[:3] = 1
    self.holding = True
    self.seal_start = d.time
    self.event("seal_on")
    return True
