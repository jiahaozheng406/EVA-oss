"""Flat, rigid household objects. All dimensions in this catalog are assumptions.

The collision and rendering shapes have the same footprint. A dark gold stripe
is a non-sealing surface (e.g. a fabric hinge), not a second raised object.
Body frame origin is the centroid of the uniform extrusion, on its top face.
"""

from dataclasses import asdict, dataclass, replace
from functools import lru_cache

import numpy as np

KINDS = {
  "book": ("软封笔记本", "desk"),
  "parcel": ("封装纸盒", "sort"),
  "tin": ("圆形茶罐", "sort"),
  "case": ("胶囊形笔盒", "desk"),
  "el": ("L 形拼片", "puzzle"),
  "frame": ("方孔相框", "puzzle"),
  "cross": ("十字积木", "puzzle"),
  "caddy": ("侧槽收纳盒", "desk"),
  "tag": ("行李挂牌", "sort"),
  "tee": ("T 形拼片", "puzzle"),
  "bridge": ("凹口支架", "desk"),
  "twin": ("双圆收纳盒", "sort"),
  "narrow": ("细长书签", "reject"),
  "mini": ("迷你圆盖", "reject"),
  "hollow": ("窄边空框", "reject"),
}
ID = tuple(KINDS)[:9]
NOVEL = tuple(KINDS)[9:12]
NEG = tuple(KINDS)[12:]
SCALES = (0.90, 0.95, 1.0, 1.05, 1.10)
PAINT = ((0.09, 0.41, 0.78), (0.07, 0.59, 0.57), (0.53, 0.24, 0.78), (0.21, 0.48, 0.67))
# The code is visible only from below. It selects a delivery address for sort jobs.
CODES = ((0.94, 0.09, 0.13), (0.08, 0.94, 0.20), (0.07, 0.32, 1.0))
ROUTES = ((-239, 144, 42), (-202, 180, -43), (-227, 165, 2))
PITCH = np.deg2rad(12.0)


@dataclass(frozen=True)
class Item:
  kind: str
  scale: float
  height: float
  pieces: tuple
  forbidden: tuple
  marks: tuple
  area: float
  inertia: tuple
  width: float
  length: float

  def waterline(self, points):
    return inside(self.pieces, points)

  def usable(self, points):
    return self.waterline(points) & ~inside(self.forbidden, points)


def inside(pieces, points):
  x, y = np.moveaxis(np.asarray(points), -1, 0)
  result = np.zeros(x.shape, bool)
  for form, u, v, a, b in pieces:
    if form == "disk":
      result |= (x - u) ** 2 + (y - v) ** 2 <= a * a
    else:
      result |= (np.abs(x - u) <= a) & (np.abs(y - v) <= b)
  return result


@lru_cache(maxsize=128)
def object_of(kind, scale=1.0):
  if kind not in KINDS or not 0.84 <= scale <= 1.16:
    raise ValueError("Bad catalog item")
  # Build in mm, calculate inertia on a regular 0.5 mm quadrature grid.
  parts = []
  blocked = []

  def box(x, y, w, h):
    parts.append(("box", x, y, w / 2, h / 2))

  def disk(x, y, r):
    parts.append(("disk", x, y, r, r))

  def stripe(x, y, w, h):
    blocked.append(("box", x, y, w / 2, h / 2))

  markings = (0, 0, 21)
  if kind == "book":
    box(0, 0, 127, 89)
    stripe(0, 31, 120, 11)
    z = 29
    markings = (0, -11, 22)
  elif kind == "parcel":
    box(0, 0, 118, 112)
    stripe(0, 3, 112, 12)
    z = 57
    markings = (0, -20, 21)
  elif kind == "tin":
    disk(0, 0, 49)
    z = 66
  elif kind == "case":
    box(0, 0, 60, 80)
    disk(-30, 0, 40)
    disk(30, 0, 40)
    z = 33
  elif kind == "el":
    box(-23, 0, 74, 112)
    box(37, -20, 46, 72)
    z = 32
    markings = (0, -23, 24)
  elif kind in ("frame", "hollow"):
    w, h = (111, 102) if kind == "frame" else (124, 108)
    gap = 26 if kind == "frame" else 91
    slit = 25 if kind == "frame" else 81
    box(-(w + gap) / 4, 0, (w - gap) / 2, h)
    box((w + gap) / 4, 0, (w - gap) / 2, h)
    for j in (-1, 1):
      box(0, j * (h + slit) / 4, gap, (h - slit) / 2)
    markings = (0, -(h + slit) / 4, 23)
    z = 31
  elif kind == "cross":
    box(0, 0, 75, 122)
    box(-50.75, 0, 26.5, 77)
    box(50.75, 0, 26.5, 77)
    z = 38
  elif kind == "caddy":
    box(0, -14, 117, 77)
    box(-30, 38.5, 57, 28)
    box(44, 38.5, 29, 28)
    stripe(-41, -11, 12, 73)
    z = 48
  elif kind == "tag":
    box(-10, 0, 93, 82)
    disk(36, 0, 30)
    z = 25
    stripe(39, 0, 13, 38)
    markings = (-10, 0, 22)
  elif kind == "tee":
    box(0, -16, 75, 84)
    box(0, 42, 127, 32)
    z = 35
    markings = (0, 14, 23)
  elif kind == "bridge":
    box(0, 11, 122, 80)
    box(-42, -40, 38, 22)
    box(42, -40, 38, 22)
    stripe(-43, 8, 10, 63)
    z = 43
    markings = (0, -12, 23)
  elif kind == "twin":
    disk(-25, 0, 43)
    disk(25, 0, 43)
    z = 51
    markings = (0, -11, 25)
  elif kind == "narrow":
    box(0, 0, 133, 39)
    z = 26
  elif kind == "mini":
    disk(0, 0, 31)
    z = 35
    markings = (0, 0, 16)
  else:
    raise ValueError(kind)
  y, x = np.mgrid[-80:80:0.5, -80:80:0.5] + 0.25
  p = np.column_stack((x.ravel(), y.ravel()))
  p = p[inside(parts, p)]
  center = p.mean(0)
  x, y = ((p - center) * scale).T
  z = z * scale
  xx, yy, xy = np.mean(x * x), np.mean(y * y), np.mean(x * y)
  i = (yy + z * z / 12, xx + z * z / 12, xx + yy, -xy, 0.0, 0.0)

  def apply(ps):
    return tuple(
      (
        t,
        float((a - center[0]) * scale),
        float((b - center[1]) * scale),
        float(u * scale),
        float(v * scale),
      )
      for t, a, b, u, v in ps
    )

  u, v, d = markings
  marks = tuple(tuple(map(float, ((u + j * d, v) - center) * scale)) for j in (-1, 1))
  return Item(
    kind,
    float(scale),
    float(z),
    apply(parts),
    apply(blocked),
    marks,
    float(len(p) * 0.25 * scale**2),
    tuple(map(float, i)),
    float(np.ptp(x) + 0.5 * scale),
    float(np.ptp(y) + 0.5 * scale),
  )


@dataclass(frozen=True)
class Scene:
  seed: int
  kind: str
  scale: float
  x: float
  y: float
  yaw: float
  dx: float
  dy: float
  heading: float
  pitch: int
  code: int
  paint: int
  pressure: float
  mass: float
  task: str
  noise: str = "normal"

  def data(self):
    return asdict(self)

  @property
  def item(self):
    return object_of(self.kind, self.scale)

  @property
  def target(self):
    return destination(self.task, self.code, (self.dx, self.dy, self.heading))


def destination(task, seen, user):
  if task == "sort":
    if seen not in (0, 1, 2):
      raise ValueError("Missing route")
    return np.array(ROUTES[seen], float)
  return np.array(user, float)


def scene(seed, kind=None, scale=None, noise="normal"):
  seed = int(seed)
  rng = np.random.default_rng(seed + 713013)
  if kind is None:
    kind = ID[seed % len(ID)]
  if scale is None:
    scale = SCALES[int(rng.integers(5))]
  obj = object_of(kind, scale)

  def sample(sign):
    for _ in range(100):
      x, y = rng.uniform([-253, 136], [-177, 204])
      if 244 < np.hypot(x, y) < 298:
        return float(x), float(y * sign)
    raise ValueError("workspace")

  x, y = sample(-1)
  dx, dy = sample(1)
  a, h = rng.uniform([-42, -53], [42, 53])
  mass = (obj.area / 1e4) ** 0.5 * rng.uniform(99, 145)
  pressure = rng.uniform(15.5, 22.0)
  if noise == "payload":
    pressure = rng.uniform(7.5, 12)
    mass *= 1.21
  return Scene(
    seed,
    kind,
    float(scale),
    x,
    y,
    float(a),
    dx,
    dy,
    float(h),
    int(rng.choice([-1, 1])),
    int(rng.integers(3)),
    int(rng.integers(4)),
    float(pressure),
    float(mass),
    KINDS[kind][1],
    noise,
  )


def custom(seed, kind, scale, source=None, goal=None, mode=None, noise="normal"):
  s = scene(seed, kind, scale, noise)
  if source is not None:
    s = replace(s, x=source[0], y=source[1], yaw=source[2])
  if goal is not None:
    s = replace(s, dx=goal[0], dy=goal[1], heading=goal[2])
  if mode is not None:
    s = replace(s, task=mode)
  return s
