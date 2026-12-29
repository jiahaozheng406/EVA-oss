"""Two free, unmarked items. One EVA, one MjData and one time line for both moves."""

from copy import deepcopy
from dataclasses import dataclass, replace
from xml.etree.ElementTree import tostring

import mujoco as mj
import numpy as np

from eva_twin import part as P
from eva_twin.motion import Cell, Seal
from eva_twin.scene import meshes, nums

from .objects import PAINT, scene
from .plant import HOME, RIM, Plant
from .world import TABLE, spec

# The orientation of a round, featureless tin is not observable or scored.
DUOS = (
  ("book", "tin"),
  ("case", "parcel"),
  ("frame", "twin"),
  ("tin", "frame"),
  ("book", "case"),
  ("twin", "parcel"),
  ("case", "twin"),
  ("book", "frame"),
)
SIZES = (0.87, 0.92, 0.97)
PADS = np.array([[-260.0, 125.0, -10.0], [-160.0, 215.0, 10.0]])
REF = np.array([[-260.0, -125.0], [-160.0, -215.0]])


@dataclass(frozen=True)
class Pair:
  seed: int
  items: tuple
  slots: tuple
  order: tuple
  pitch: tuple
  noise: str

  def data(self):
    return dict(
      seed=self.seed,
      items=[v.data() for v in self.items],
      slots=self.slots,
      order=self.order,
      pitch=self.pitch,
      noise=self.noise,
    )


def paired(seed, index=0, scale=0.92, noise="normal", first=None):
  if (
    not 0 <= index < len(DUOS)
    or not 0.86 <= scale <= 0.98
    or noise not in ("normal", "light", "slide", "drift", "combined")
  ):
    raise ValueError("Unsupported pair")
  rng = np.random.default_rng(48001 + seed)
  k = DUOS[index]
  labels = rng.permutation(2)
  # Consume the same draw when changing color priority interactively.
  sampled = int(rng.integers(2))
  first = sampled if first is None else first
  if first not in (0, 1):
    raise ValueError("Bad color order")
  # Spatial order, requested color order and delivery pad order are independent.
  drops = rng.permutation(2)
  items = []
  pads = [None, None]
  pressure = float(rng.uniform(16.0, 21.0))
  for j in range(2):
    label = int(labels[j])
    f = scene(seed + j * 151, k[j], scale, noise)
    limit = {
      "parcel": 4.0,
      "frame": 8.0,
      "book": 13.0,
      "twin": 17.0,
      "case": 18.0,
      "tin": 38.0,
    }[k[j]]
    x, y = REF[j] + rng.uniform([-5, -2], [5, 2])
    goal = PADS[drops[label]].copy()
    goal[:2] += rng.uniform([-4, -2], [4, 2])
    goal[2] = np.sign(goal[2]) * rng.uniform(0.5 * limit, limit)
    pads[label] = tuple(map(float, goal))
    items.append(
      replace(
        f,
        x=float(x),
        y=float(y),
        yaw=float(rng.uniform(-limit, limit)),
        paint=label,
        code=label,
        task="pair",
        pressure=pressure,
        dx=float(goal[0]),
        dy=float(goal[1]),
        heading=float(goal[2]),
      )
    )
  return Pair(
    seed,
    tuple(items),
    tuple(pads),
    (first, 1 - first),
    tuple(map(int, rng.choice([-1, 1], 2))),
    noise,
  )


def assembly(items):
  root = spec(items[0])
  world = root.find("worldbody")
  extra = spec(items[1]).find("worldbody/body[@name='sample']")
  world.append(extra)
  for i, body in enumerate([world.find("body[@name='sample']"), extra]):
    for g in list(body.findall("geom")):
      name = g.get("name", "")
      if name in ("route", "black_border", "ink0", "ink1"):
        body.remove(g)
      elif i:
        g.set("name", "second_" + name)
    if i:
      body.set("name", "other")
      body.find("freejoint").set("name", "other_free")
      body.set("pos", nums([-0.160, -0.215, TABLE + items[1].height * 0.001]))
  eq = root.find("equality")
  for e in list(eq):
    dup = deepcopy(e)
    dup.set("name", "other_" + dup.get("name"))
    dup.set("body2", "other")
    eq.append(dup)
  root.find("asset").remove(root.find("asset/mesh[@name='fitting']"))
  assets = {k: v for k, v in meshes().items() if k != "fitting.msh"}
  return mj.MjModel.from_xml_string(tostring(root, encoding="unicode"), assets=assets)


class PairPlant(Plant):
  def __init__(self, task, record=False):
    self.task = task
    self.items = tuple(c.item for c in task.items)
    model = assembly(self.items)
    self.ids = [model.body(a).id for a in ("sample", "other")]
    self.inertias = model.body_inertia[self.ids].copy()
    self.owners = {
      i: self.ids.index(int(body))
      for i, body in enumerate(model.geom_bodyid)
      if body in self.ids and model.geom_contype[i]
    }
    Cell.__init__(self, model=model, record=record)

  def reset(self, task=None):
    if task is not None:
      if tuple(c.item for c in task.items) != self.items:
        raise ValueError("Need a new assembly")
      self.task = task
    c1, c2 = self.task.items
    self.c = c1
    self.sample = self.ids[0]
    self.seal = Seal(c1.pressure)
    m, d = self.m, self.d
    from .world import appearance

    appearance(m, c1)
    for i in range(len(c2.item.pieces)):
      m.geom("second_" + ("plate" if i == 0 else f"solid{i}")).rgba[:3] = PAINT[
        c2.paint
      ]
    for j, c in enumerate(self.task.items):
      m.body_inertia[self.ids[j]] = self.inertias[j] * (c.mass * 0.001 / P.MASS)
      m.body_mass[self.ids[j]] = c.mass * 0.001
    mj.mj_setConst(m, d)
    mj.mj_resetData(m, d)
    self.command = HOME.copy()
    self.start_wrist = HOME[-1]
    d.qpos[:6] = HOME
    for j, c in enumerate(self.task.items):
      h = np.deg2rad(c.yaw / 2)
      d.qpos[6 + 7 * j : 13 + 7 * j] = [
        c.x * 0.001,
        c.y * 0.001,
        TABLE + c.item.height * 0.001 + 0.00004,
        np.cos(h),
        0.0,
        0.0,
        np.sin(h),
      ]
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
    self.max_height = 0.0
    self.saturated = 0
    self.targets = []
    self.loads = np.zeros(3)
    self.ground = [set(), set()]
    self.supported = set()
    self.touch = np.zeros(3, bool)
    self.hits = np.zeros((2, 3), bool)
    self.bad_contacts = set()
    self.holding = False
    self.chosen = None
    self.push = None
    if c1.noise in ("slide", "combined"):
      rng = np.random.default_rng(200045 + self.task.seed)
      h = rng.uniform(0, 2 * np.pi, 2)
      self.push = (
        np.array([c.mass * 0.001 for c in self.task.items])[:, None]
        * rng.uniform(10.8, 13.1, (2, 1))
        * np.column_stack([np.cos(h), np.sin(h)])
      )
    self.cup_force = 0.0
    self.touch_peak = 0.0
    self.penetration_mm = 0.0
    self._wrench = np.zeros(6)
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
    self.hits.fill(False)
    self.cup_force = 0.0
    for s in self.ground:
      s.clear()
    if d.ncon:
      self.penetration_mm = max(
        self.penetration_mm, -1000 * float(d.contact.dist.min())
      )
    for j, (i, k) in enumerate(d.contact.geom):
      if i in self.owners:
        i, k = k, i
      owner = self.owners.get(k)
      if owner is not None and i in self.cup_ids:
        self.hits[owner, self.cup_ids[i]] = True
        if self.phase in ("probe", "pick", "seal"):
          mj.mj_contactForce(self.m, d, j, self._wrench)
          self.cup_force += self._wrench[0]
        if self.holding and owner != self.chosen:
          self.bad_contacts.add(("cup", "bystander"))
      elif owner is not None and i in self.support:
        self.ground[owner].add(self.m.geom(i).name)
      else:
        self.bad_contacts.add(tuple(sorted((self.m.geom(i).name, self.m.geom(k).name))))
    self.touch[:] = self.hits.any(0)
    if self.chosen is not None:
      self.supported = self.ground[self.chosen]
    self.touch_peak = max(self.touch_peak, self.cup_force)

  def step(self, q, qd, qdd):
    if self.push is not None and 51 <= self.steps <= 69:
      self.d.xfrc_applied[self.ids, :2] = self.push if self.steps < 69 else 0.0
    Cell.step(self, q, qd, qdd)
    self.jlo = np.minimum(self.jlo, self.d.qpos[:6])
    self.jhi = np.maximum(self.jhi, self.d.qpos[:6])
    self.delta_q += self.dt * np.abs(self.d.qvel[:6])
    self.energy += self.dt * float(np.sum(np.abs(self.d.ctrl * self.d.qvel[:6])))

  def engage(self):
    # Ownership is decided only by real contacts in MuJoCo. The policy gets
    # one common vacuum switch, never a body ID or a preferred body.
    all_three = np.flatnonzero(self.hits.all(1))
    if len(all_three) != 1:
      return False
    idx = int(all_three[0])
    self.sample = self.ids[idx]
    self.chosen = idx
    self.supported = self.ground[idx]
    m, d = self.m, self.d
    rel = (d.site_xpos[self.lips] - d.xpos[self.sample]) @ d.xmat[self.sample].reshape(
      3, 3
    )
    points = (rel[:, None, :2] + RIM) * 1000
    valid = self.items[idx].usable(points).all(1)
    if not (valid & (np.abs(rel[:, 2]) < self.seal.tolerance)).all():
      return False
    self.active = slice(idx * 3, idx * 3 + 3)
    rel[:, 2] = 0.0
    m.eq_data[self.active, 3:6] = rel
    d.eq_active[self.active] = 1
    self.holding = True
    self.seal_start = d.time
    self.over.fill(0.0)
    self.event("seal_on")
    return True

  def release(self):
    self.d.eq_active[:] = 0
    self.holding = False
    self.loads.fill(0.0)
    self.event("vent")

  def load_check(self):
    # Identical load limit and slip rule to EVA's three-cup, common line.
    d = self.d
    if not np.array_equal(d.efc_id[:9:3], np.arange(3) + self.active.start):
      raise RuntimeError("Unexpected cup forces")
    forces = d.efc_force[:9].reshape(-1, 3) @ d.xmat[self.tool].reshape(3, 3)
    self.loads[:] = np.sqrt(
      np.maximum(0.0, forces[:, 2]) ** 2
      + (forces[:, 0] ** 2 + forces[:, 1] ** 2) / self.seal.shear**2
    )
    self.peak_load = np.maximum(self.peak_load, self.loads)
    self.over = np.where(self.loads > self.seal.newtons, self.over + self.dt, 0.0)
    rel = (d.site_xpos[self.lips] - d.xpos[self.sample]) @ d.xmat[self.sample].reshape(
      3, 3
    )
    slip = np.linalg.norm(rel - self.m.eq_data[self.active, 3:6], axis=1)
    self.slip = max(self.slip, float(max(slip)))
    if np.any((self.over >= self.seal.trip_time - 1e-10) | (slip > 0.0015)):
      self.event("overload")
      self.broken = True
      self.release()
