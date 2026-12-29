"""Unseen YCB-size proxies for a two-item pantry task.

Nominal masses and bounding dimensions are from Calli et al., Table II.
These are deliberately simple, matte, flat-face proxies with synthetic
color. They are not YCB scans or measured suction/texture properties.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations

import numpy as np

from .layout import acceptable, hull
from .objects import Item, Scene, scene
from .pair_scene import Pair

SOURCE = "https://publications.ri.cmu.edu/the-ycb-object-and-model-set-towards-common-benchmarks-for-manipulation-research"
# ID: description, X and Y extents on the table, height (mm), mass (g), shape.
SPECS = {
  7: ("金枪鱼罐", 85.0, 85.0, 33.0, 171.0, "disk"),
  8: ("布丁盒", 110.0, 89.0, 35.0, 187.0, "box"),
  9: ("果冻盒", 85.0, 73.0, 28.0, 97.0, "box"),
  10: ("午餐肉罐", 97.0, 82.0, 50.0, 370.0, "box"),
}
PAIRS = tuple(combinations(SPECS, 2))
NAMES = {"ycb" + str(i): ("YCB " + v[0], "pair") for i, v in SPECS.items()}
BINS = [tuple("ycb" + str(i) for i in p) for p in PAIRS]


@lru_cache(maxsize=4)
def solid(reference):
  name, x, y, z, mass, kind = SPECS[reference]
  if kind == "disk":
    a = b = x * x / 16
    area = np.pi * x * x / 4
  else:
    a = x * x / 12
    b = y * y / 12
    area = x * y
  inertia = (b + z * z / 12, a + z * z / 12, a + b, 0.0, 0.0, 0.0)
  return Item(
    "ycb" + str(reference),
    1.0,
    z,
    ((kind, 0.0, 0.0, x / 2, y / 2),),
    (),
    (
      (-18.0, 0.0),
      (18.0, 0.0),
    ),  # Template coordinates only. Pair assembly removes all markings.
    area,
    inertia,
    x,
    y,
  )


@dataclass(frozen=True)
class Package(Scene):
  reference: int = 0

  @property
  def item(self):
    return solid(self.reference)


def pantry(seed, index, noise="normal", first=None):
  if not 0 <= index < len(PAIRS) or noise not in (
    "normal",
    "combined",
    "slide",
    "drift",
    "light",
  ):
    raise ValueError("Pantry input")
  rng = np.random.default_rng(433007 + seed)
  pressure = float(rng.uniform(16.0, 22.0))
  labels = rng.permutation(2)
  default = int(rng.integers(2))
  if first is None:
    first = default
  if first not in (0, 1):
    raise ValueError("Color priority")
  models = PAIRS[index]
  goods = [solid(k) for k in models]
  poses = []
  for sign in (-1, 1):
    order = rng.permutation(2)
    for _ in range(80):
      yaw = rng.uniform([-16.0, -16.0], [16.0, 16.0])
      pts = [hull(g, t) for g, t in zip(goods, yaw)]
      q = np.empty((2, 2))
      q[order[0]] = rng.uniform([-272, 123.0], [-253, 132.0])
      q[order[1]] = rng.uniform([-168, 208.0], [-151, 217.0])
      q[:, 1] *= sign
      if acceptable(goods, pts, q, sign):
        break
    else:
      raise ValueError("Invalid pantry layout")
    poses.append(np.column_stack([q, yaw]))
  pieces = []
  goals = [None, None]
  for j, ref in enumerate(models):
    u, v, a = map(float, poses[0][j])
    x, y, h = map(float, poses[1][j])
    label = int(labels[j])
    goals[label] = (x, y, h)
    # A cylinder is rotationally symmetric. Use the same scoring key
    # as the earlier round tin, but the actual geometry and mass above.
    typ = "tin" if ref == 7 else "ycb" + str(ref)
    base = scene(seed + 400 * j, "tin", 1.0, noise)
    p = Package(**base.data(), reference=ref)
    pieces.append(
      replace(
        p,
        kind=typ,
        task="pair",
        paint=label,
        code=label,
        pressure=pressure,
        mass=SPECS[ref][4],
        x=u,
        y=v,
        yaw=a,
        dx=x,
        dy=y,
        heading=h,
      )
    )
  return Pair(
    seed,
    tuple(pieces),
    tuple(goals),
    (first, 1 - first),
    tuple(map(int, rng.choice([-1, 1], 2))),
    noise,
  )


def pantry_blocks(key):
  base, n, noise = {
    "shelf": (4510000, 16, "normal"),
    "shelf_motion": (4610000, 8, "combined"),
  }[key]
  return [
    (key, f"{i:02d}_1000", [pantry(base + i * 5000 + j, i, noise) for j in range(n)])
    for i in range(len(PAIRS))
  ]
