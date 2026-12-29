"""Two loose pieces and an image-only target. No color labels on the goal.

Scene generation and rendering are separate from match(): the matcher takes
two observations, never catalog IDs, simulation body poses or a slot map.
Dimensions describe a simulated tabletop puzzle, not measured parts.
"""

from dataclasses import replace

import cv2
import mujoco as mj
import numpy as np

from .bare import detect, orientation
from .deploy import policy
from .episode import digest
from .layout import acceptable, hull
from .objects import object_of, scene
from .pair import PairBench
from .pair_scene import Pair
from .vision import FOCAL, MID, Reject, rot
from .world import CX, CY, EYE, TABLE, snap

KITS = (
  ("tee", "el", 9860.0),
  ("case", "twin", 9320.0),
  ("frame", "cross", 9820.0),
  ("book", "bridge", 9680.0),
  ("caddy", "tag", 9600.0),
  ("parcel", "cross", 9780.0),
  ("tin", "frame", 8810.0),
  ("bridge", "tee", 9600.0),
)
TITLES = {
  "outline": "轮廓配对 + 六轴 ACT",
  "outline_rule": "轮廓配对 + 逆解",
  "outline_bc": "轮廓配对 + 单步克隆",
  "outline_single": "轮廓配对 + 单件 ACT",
  "area": "面积配对 + 六轴 ACT",
  "left": "蓝色放左侧 + 六轴 ACT",
}
ORIGINAL = {
  k: {
    "outline_rule": "rule_active",
    "outline_single": "active",
    "outline_bc": "mix_bc",
  }.get(k, "mix")
  for k in TITLES
}
LEVEL = 0.0002
TOL = 0.026
MIN_OVERLAP = 0.80


def layout(rng, items, sign, both=False):
  left_first = int(rng.integers(2))
  for factor in (1.0, 0.68, 0.42, 0.20, 0.05):
    for i in range(24):
      yaw = rng.uniform(-18.0, 18.0, 2) * factor
      forms = [hull(s, a) for s, a in zip(items, yaw)]
      for _ in range(8):
        origins = np.array(
          [
            rng.uniform([-276.0, 123.0], [-254.0, 137.0]),
            rng.uniform([-168.0, 201.0], [-139.0, 214.0]),
          ]
        )
        origins[:, 1] *= sign
        if left_first:
          origins = origins[::-1].copy()
        if not acceptable(items, forms, origins, sign):
          continue
        if both and not acceptable(items, forms, origins[::-1], sign):
          continue
        return origins, yaw
  raise ValueError("No feasible layout in this tray")


def kit(seed, index, noise="normal", first=None, flip=False):
  if not 0 <= index < len(KITS) or noise not in (
    "normal",
    "light",
    "drift",
    "combined",
    "slide",
  ):
    raise ValueError("Unknown template")
  a, b, size = KITS[index]
  rng = np.random.default_rng(seed + 496110)
  # Match the top areas, including holes, before any observations are rendered.
  scales = [float(np.sqrt(size / object_of(k).area)) for k in (a, b)]
  blocks = [
    scene(seed + 73 * j, k, s, noise) for j, (k, s) in enumerate(zip((a, b), scales))
  ]
  items = [c.item for c in blocks]
  poses, aim = layout(rng, items, -1)
  goals, heading = layout(rng, items, 1, True)
  if flip:
    goals = goals[::-1]
  labels = rng.permutation(2)
  usual = int(rng.integers(2))
  if first is None:
    first = usual
  if first not in (0, 1):
    raise ValueError("Pick priority")
  pressure = float(rng.uniform(16.0, 22.0))
  slots = [None, None]
  for i, c in enumerate(blocks):
    code = int(labels[i])
    slots[code] = tuple(map(float, (*goals[i], heading[i])))
    blocks[i] = replace(
      c,
      x=float(poses[i, 0]),
      y=float(poses[i, 1]),
      yaw=float(aim[i]),
      paint=code,
      code=code,
      dx=slots[code][0],
      dy=slots[code][1],
      heading=slots[code][2],
      task="pair",
      pressure=pressure,
    )
  return Pair(
    seed,
    tuple(blocks),
    tuple(slots),
    (first, 1 - first),
    tuple(map(int, rng.choice((-1, 1), 2))),
    noise,
  )


def project(plant, renderer, missing=False):
  """Simulate one temporary monochrome projection at capture time only."""
  renderer.update_scene(plant.d, camera="place")
  draw = renderer.scene
  for j, c in enumerate(plant.task.items):
    if missing and j:
      continue
    R = rot(c.heading)
    basis = np.eye(3)
    basis[:2, :2] = R
    for form, x, y, a, b in c.item.pieces:
      centre = 0.001 * (np.array([c.dx, c.dy]) + R @ np.array([x, y]))
      typ = mj.mjtGeom.mjGEOM_BOX if form == "box" else mj.mjtGeom.mjGEOM_CYLINDER
      half = (
        [a * 0.001, b * 0.001, LEVEL * 0.5]
        if form == "box"
        else [a * 0.001, LEVEL * 0.5, 0]
      )
      dest = draw.geoms[draw.ngeom]
      mj.mjv_initGeom(
        dest,
        typ,
        np.asarray(half),
        np.r_[centre, TABLE + LEVEL * 0.5],
        basis.ravel(),
        np.array([0.96, 0.21, 0.58, 1.0], "f4"),
      )
      dest.emission = 0.22
      draw.ngeom += 1
  raw = renderer.render().copy()
  rng = np.random.default_rng(777413 + plant.task.seed)
  high = plant.task.noise == "light"
  gain = rng.uniform(0.68 if high else 0.90, 1.04) * rng.uniform(0.93, 1.07, 3)
  rgb = raw.astype(float) * gain + rng.normal(0.0, 4.0 if high else 1.6, raw.shape)
  if high:
    y, x = np.indices(rgb.shape[:2])
    distance = (
      (x - 192) + rng.uniform(-0.85, 0.85) * (y - 192) + rng.uniform(-80.0, 80.0)
    )
    rgb += np.exp(-0.5 * (distance / 14.0) ** 2)[:, :, None] * 60.0
  return np.rint(rgb).clip(0, 255).astype("u1")


def template_regions(image):
  r, g, b = np.moveaxis(image.astype(float), -1, 0)
  keep = ((r - g > 42) & (b - g > 36)).astype("u1")
  keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((3, 3), "u1"))
  n, labels, stats, centers = cv2.connectedComponentsWithStats(keep)
  pitch = (EYE - TABLE - LEVEL) * 1000.0 / FOCAL
  output = []
  for k in range(1, n):
    if stats[k, -1] < 2800:
      continue
    mask = labels == k
    yaw, round_ = orientation(mask)
    p = (centers[k] - MID) * np.array([pitch, -pitch]) + np.array([CX, CY]) * 1000.0
    output.append(
      dict(
        mask=mask, center=centers[k], pitch=pitch, angle=yaw, position=p, round=round_
      )
    )
  if len(output) != 2:
    raise Reject("template")
  return sorted(output, key=lambda u: u["position"][0])


def patch(mask, center, pitch, angle):
  # Common grid and mm/pixel. Orientations are axial, with a separate
  # circular-object branch. Neither silhouette is independently resized.
  side = 224
  A = rot(angle) * (pitch / 0.85)
  M = np.column_stack([A, (side - 1) * 0.5 - A @ center])
  grid = cv2.warpAffine(mask.astype("f4"), M, (side, side), flags=cv2.INTER_LINEAR)
  return grid


def match(rgb, z, target, mode):
  # Only camera pixels and the chosen matcher are accessible here.
  blue = detect(rgb, z)
  if set(blue) != {0, 1}:
    raise Reject("missing")
  blocks = [blue[j].obs for j in (0, 1)]
  guides = template_regions(target)
  pieces = [patch(o.surface, o.mass_center_px, o.pitch_mm, o.yaw) for o in blocks]
  faces = [patch(g["mask"], g["center"], g["pitch"], g["angle"]) for g in guides]
  sim = np.array(
    [[np.minimum(p, t).sum() / np.maximum(p, t).sum() for t in faces] for p in pieces],
    dtype=float,
  )
  straight = float(np.trace(sim))
  crossed = float(np.trace(sim[:, ::-1]))
  if mode == "left":
    order = (0, 1)
  elif mode == "area":
    a = np.array([o.surface.sum() * o.pitch_mm**2 for o in blocks])
    b = np.array([g["mask"].sum() * g["pitch"] ** 2 for g in guides])
    order = (0, 1) if (a[0] - a[1]) * (b[0] - b[1]) >= 0 else (1, 0)
  else:
    order = (0, 1) if straight > crossed else (1, 0)
    if (
      abs(straight - crossed) < TOL
      or min(sim[0, order[0]], sim[1, order[1]]) < MIN_OVERLAP
    ):
      raise Reject("unmatched")
  result = tuple(
    tuple(map(float, (*guides[j]["position"], guides[j]["angle"]))) for j in order
  )
  return dict(
    slots=result,
    overlap=sim.tolist(),
    margin=abs(straight - crossed),
    order=order,
    centers=[g["center"].tolist() for g in guides],
  )


def overlap_after(final, target, truth):
  """Independent evaluation. Compare the two camera views in table coordinates."""
  objects = detect(*final, view="place")
  guides = template_regions(target)
  vals = []
  for color, goal in enumerate(truth):
    if color not in objects:
      raise Reject("missing")
    g = min(guides, key=lambda rec: np.linalg.norm(rec["position"] - goal[:2]))
    observed = objects[color].obs
    ratio = observed.pitch_mm / g["pitch"]
    mat = np.array([[ratio, 0, MID * (1 - ratio)], [0, ratio, MID * (1 - ratio)]])
    shape = cv2.warpAffine(observed.surface.astype("f4"), mat, target.shape[:2][::-1])
    ref = g["mask"].astype("f4")
    vals.append(float(np.minimum(shape, ref).sum() / np.maximum(shape, ref).sum()))
  return min(vals)


class StencilBench(PairBench):
  def observe(self, c, missing=False):
    b = self.reset(c)
    return snap(b, self.r, "pick", True), project(b, self.r, missing)

  def run(self, c, method, feed=None, record=False, missing=False, tag=None):
    if method not in ORIGINAL:
      raise ValueError("Unknown placement policy")
    if feed is None:
      feed = self.observe(c, missing)
    source, target = feed
    p = policy(ORIGINAL[method], tag=tag, verify=True)
    problem = None
    result = None
    try:
      result = match(*source, target, method)
      slots = result["slots"]
    except Reject as exc:
      problem = str(exc)
      slots = ((0.0, 0.0, 0.0),) * 2
    # Only estimated goals reach the controller. Keep nominal item poses
    # untouched for physics and the same independent terminal evaluator.
    self.detector = detect if result is not None else lambda *a, **kw: {}
    try:
      d = super().run(replace(c, slots=slots), p, source, record)
    finally:
      self.detector = detect
    r = d["info"]
    if problem:
      assert r["n"] == 0
      r["state"] = problem
    r.update(
      method=method,
      source_feed=r["feed"],
      feed=digest(*source, target),
      goal_feed=digest(target),
      goal_ok=0,
      goal_error=None,
      goal_margin=None,
    )
    if result:
      error = float(
        np.linalg.norm(
          np.asarray(c.slots)[:, :2] - np.asarray(slots)[:, :2], axis=1
        ).max()
      )
      r.update(
        goal_ok=int(error <= 6.0), goal_error=error, goal_margin=result["margin"]
      )
    r["placed_before_mask"] = r["success"]
    r["final_overlap"] = None
    if r["completed"] == 2:
      # Read-only capture after the last physics step. No offline correction.
      after = snap(self.b, self.r, "place", True, shot=8)
      try:
        r["final_overlap"] = overlap_after(after, target, c.slots)
      except Reject:
        pass
      if r["success"] and (
        r["final_overlap"] is None or r["final_overlap"] < MIN_OVERLAP
      ):
        r.update(success=0, state="coverage", where=15)
    d["guide"] = dict(image=target, match=result)
    return d
