"""Editable pixel puzzles. Geometry is used only for event generation and evaluation.

The 9x9 cells are extruded into a rigid body with exact area moments. Disjoint
coplanar cuboids avoid double mass counting at bends. Occupied cells must share
edges. A value of two denotes a visible, non-sealing surface of the same height.
"""

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from .layout import acceptable, hull
from .objects import Item, Scene
from .pair_scene import Pair

WIDTH = 9
PRESETS = {
  "猫耳": "110000011/111000111/111111111/111111111/111111111/111111111/111111111/011111110/001111100",
  "像素心": "000000000/011101110/111111111/111111111/111111111/011111110/001111100/000111000/000010000",
  "积木车": "000000000/001111000/011111100/011111110/111111111/111111111/111111111/011000110/000000000",
  "小屋": "000010000/000111000/001111100/011111110/111111111/011111110/011111110/011111110/011110000",
  "音符": "000001111/000001001/000001000/001111000/011111100/111111100/111111100/011111100/001111000",
  "船锚": "000111000/001111100/001111100/111111111/111111111/001111100/101111101/111111111/011111110",
  "收纳扣": "011111110/111111111/111111111/111001111/111001111/111111111/111111111/011111110/000011000",
  "防滑贴": "000011000/011111110/011111110/111111111/111111111/111111111/011111110/022222220/000000000",
  "窄边框": "111111111/111111111/110000011/110000011/110000011/110000011/110000011/111111111/111111111",
}
PRESETS = {k: v.replace("/", "") for k, v in PRESETS.items()}


def grid(drawing):
  if (
    not isinstance(drawing, str)
    or len(drawing) != WIDTH**2
    or set(drawing) - set("012")
  ):
    raise ValueError("每块拼片应为 9 × 9 格图案")
  a = np.frombuffer(drawing.encode("ascii"), dtype=np.uint8).reshape(WIDTH, WIDTH) - 48
  count, _, stats, _ = cv2.connectedComponentsWithStats(
    (a > 0).astype("u1"), connectivity=4
  )
  if count != 2:
    raise ValueError("同一拼片的格子需沿边连通，不能只连接对角")
  if stats[1, -1] < 25:
    raise ValueError("每块拼片至少保留 25 格，以便在相机中识别")
  return a


def rectangles(mask, unit, center):
  """Turn a polyomino into a union of disjoint rectangles in mm."""
  work = mask.copy()
  out = []
  while work.any():
    y, x = np.argwhere(work)[0]
    # Largest rectangle with this north-west corner. Extend down as long
    # as the area improves, remembering the best width at each row.
    limit = WIDTH - x
    best = (0, 0, 0)
    for row in range(y, WIDTH):
      if not work[row, x]:
        break
      empty = np.flatnonzero(~work[row, x : x + limit])
      if len(empty):
        limit = empty[0]
      h = row - y + 1
      best = max(best, (h * limit, h, limit))
    _, h, w = best
    work[y : y + h, x : x + w] = False
    out.append(
      (
        "box",
        float((x + (w - 1) / 2 - center[0]) * unit),
        float((center[1] - y - (h - 1) / 2) * unit),
        float(w * unit / 2),
        float(h * unit / 2),
      )
    )
  return tuple(out)


@lru_cache(maxsize=128)
def solid(drawing, unit, height, kind):
  if (
    type(unit) not in (float, int)
    or not 10 <= unit <= 13
    or type(height) not in (float, int)
    or not 25 <= height <= 46
  ):
    raise ValueError("格宽应为 10 至 13 mm，厚度应为 25 至 46 mm")
  a = grid(drawing)
  indices = np.argwhere(a > 0)[:, ::-1].astype(float)
  center = indices.mean(0)
  x, y = ((indices - center) * [unit, -unit]).T
  xx, yy = np.mean(x**2) + unit**2 / 12, np.mean(y**2) + unit**2 / 12
  inertia = (
    yy + height**2 / 12,
    xx + height**2 / 12,
    xx + yy,
    -np.mean(x * y),
    0.0,
    0.0,
  )
  # PairPlant removes the two manufacturing marks as well as the routing
  # label from both MJCF bodies before compiling. Neither reaches a camera.
  return Item(
    kind,
    float(unit / 12),
    float(height),
    rectangles(a > 0, unit, center),
    rectangles(a == 2, unit, center),
    ((-15.0, 0.0), (15.0, 0.0)),
    float(len(x) * unit**2),
    tuple(map(float, inertia)),
    float(np.ptp(x) + unit),
    float(np.ptp(y) + unit),
  )


@dataclass(frozen=True)
class Piece(Scene):
  drawing: str = ""
  unit: float = 12.0
  thickness: float = 34.0

  @property
  def item(self):
    return solid(self.drawing, self.unit, self.thickness, self.kind)


def places(rng, items, angles, sign):
  local = [hull(item, deg) for item, deg in zip(items, angles)]
  swap = int(rng.integers(2))
  for i in range(60):
    p = np.array(
      [rng.uniform([-278, 124], [-252, 148]), rng.uniform([-173, 191], [-141, 216])]
    )
    p[:, 1] *= sign
    if (swap + i // 12) % 2:
      p = p[::-1]
    if acceptable(items, local, p, sign):
      return p.copy()
  # Large pieces may have a narrow feasible corridor near the field edge.
  # Intersect each silhouette's legal translations with the reach annulus.
  limits = []
  from .vision import FOCAL
  from .world import CX, CY, EDGE, EYE, TABLE

  for obj, poly in zip(items, local):
    span = (1000 * (EYE - TABLE) - obj.height) / FOCAL * (EDGE / 2 - 3)
    center = np.array([1000 * CX, 1000 * CY])
    d = poly * [1, sign]
    lower = np.maximum(center - span, [-406, 62]) - d.min(0)
    upper = np.minimum(center + span, [-74, 278]) - d.max(0)
    if np.any(upper <= lower):
      return None
    limits.append((lower, upper))
  for order in (swap, 1 - swap):
    points = []
    for idx, (a, b) in enumerate(limits):
      left = idx == order
      pool = []
      for y in np.linspace(a[1] + 0.05, b[1] - 0.05, 9):
        if y >= 240.0:
          continue
        x = (
          max(a[0], -np.sqrt(306.5**2 - y**2)) + 0.07
          if left
          else min(b[0], -np.sqrt(241.5**2 - y**2)) - 0.07
        )
        if a[0] <= x <= b[0]:
          pool.append([x, y * sign])
      points.append(pool if left else pool[::-1])
    for x in points[0]:
      for y in points[1]:
        p = np.array((x, y))
        if acceptable(items, local, p, sign):
          return p
  return None


def arrange(
  seed,
  drawings,
  turns,
  units=(12.0, 12.0),
  heights=(34.0, 34.0),
  first=None,
  noise="normal",
  flip=False,
):
  if (
    noise not in ("normal", "light")
    or type(seed) is not int
    or not 0 <= seed < 10_000_000
  ):
    raise ValueError("不支持的场景设置")
  if not all(
    isinstance(xs, (tuple, list)) and len(xs) == 2
    for xs in (drawings, turns, heights, units)
  ):
    raise ValueError("应分别设置两块拼片")
  if any(type(d) not in (int, float) or not -110 <= d <= 110 for d in turns):
    raise ValueError("转角范围为 −110° 到 110°")
  if first is not None and (type(first) is not int or first not in (0, 1)):
    raise ValueError("抓取顺序不合法")
  if type(flip) is not bool:
    raise ValueError("目标交换参数不合法")
  for x in drawings:
    grid(x)
  if any(type(x) not in (int, float) for x in (*units, *heights)):
    raise ValueError("尺寸必须为数值")
  pieces = [
    solid(d, u, h, "sketch" + str(i))
    for i, (d, u, h) in enumerate(zip(drawings, units, heights))
  ]
  rng = np.random.default_rng(seed + 273610)
  # Compact tabletop packing. Never query a controller, a learned score or
  # a grasp feasibility mask while choosing the two initial poses.
  for trial in range(30):
    a = rng.uniform(-38, 38, 2) * (0.6 if trial > 7 else 1.0)
    if trial > 20:
      a = np.rint(np.asarray(turns) / 90) * 45 - np.asarray(turns) * 0.5
      a = a + [
        0 if trial % 3 == 0 else 90 if trial % 3 == 1 else -90,
        0 if trial < 24 else 90 if trial < 27 else -90,
      ]
    theta = a + turns
    starts = places(rng, pieces, a, -1)
    if starts is None:
      continue
    ends = places(rng, pieces, theta, 1)
    if ends is None:
      continue
    if flip:
      ends = ends[::-1]
      if not acceptable(
        pieces, [hull(item, deg) for item, deg in zip(pieces, theta)], ends, 1
      ):
        raise ValueError("这组拼片交换落点后会超出台面。请减小格宽或更换布局")
    break
  else:
    raise ValueError("两件拼片无法同时放入托盘，请减小格宽或改变角度")
  choice = int(rng.integers(2))
  first = choice if first is None else first
  p = float(rng.uniform(17.0, 21.0))
  result = []
  slots = []
  for i, obj in enumerate(pieces):
    destination = tuple(map(float, (*ends[i], theta[i])))
    slots.append(destination)
    mass = float(obj.area * obj.height * 0.00044)
    result.append(
      Piece(
        seed + i,
        obj.kind,
        obj.scale,
        *map(float, starts[i]),
        float(a[i]),
        *destination,
        1,
        i,
        i,
        p,
        mass,
        "pair",
        noise,
        drawings[i],
        units[i],
        heights[i],
      )
    )
  return Pair(
    seed,
    tuple(result),
    tuple(slots),
    (first, 1 - first),
    tuple(map(int, rng.choice((-1, 1), 2))),
    noise,
  )


def example(
  seed=9415002,
  a="猫耳",
  b="像素心",
  turns=(90, -72),
  units=(12.0, 13.0),
  heights=(33.0, 38.0),
  **options,
):
  return dict(
    seed=seed,
    drawings=[PRESETS[a], PRESETS[b]],
    turns=list(turns),
    units=list(units),
    heights=list(heights),
    **options,
  )
