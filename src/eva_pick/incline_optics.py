"""Pixel-level recovery under low contrast. All routing occurs before motion.

The original camera is tried first. The fallback only sees the same RGB-D
packet. It cannot read simulator labels, the motion result or object IDs.
"""

import cv2
import numpy as np

from .episode import digest
from .incline_vision import RAYS, estimate, ransac
from .photometry import PALETTE, adaptive, learned
from .vision import Reject
from .world import EYE

TITLES = {
  "slope_check": "斜面视觉复核 + ACT",
  "slope_stack": "视觉复核 + 吸点网络 + 斜面 ACT",
  "slope_adapt": "自适应颜色复核 + 斜面 ACT",
  "slope_check_rule": "斜面视觉复核 + 逆解",
}
CORE = {
  "slope_check": "slope",
  "slope_stack": "slope_grip",
  "slope_adapt": "slope",
  "slope_check_rule": "slope_rule",
}


def consistent(rgb, mask):
  # Classify coherent regions rather than splitting a single spot into
  # dark and light fragments. The final marker geometry is still checked.
  net = learned(rgb, mask)
  local = adaptive(rgb, mask)
  is_dot = np.isin(net, (1, 2)) | np.isin(local, (1, 2))
  region = cv2.morphologyEx(
    (is_dot & mask).astype("u1"), cv2.MORPH_CLOSE, np.ones((3, 3), "u1")
  )
  n, idx, stats, _ = cv2.connectedComponentsWithStats(region)
  dots = [
    j
    for j in range(1, n)
    if 34 <= stats[j, 4] <= 196 and 0.63 < stats[j, 2] / stats[j, 3] < 1.55
  ]
  if len(dots) != 2:
    return net
  bright = rgb.max(-1)
  dots.sort(key=lambda j: float(np.median(bright[idx == j])))
  if np.median(bright[idx == dots[1]]) - np.median(bright[idx == dots[0]]) < 35:
    return net
  out = np.where(net == 3, 3, 0).astype("u1")
  for j, k in enumerate(dots, 1):
    out[idx == k] = j
  return out


def recheck(feed, mode):
  rgb, z = feed
  try:
    estimate(rgb, z)
    return feed, "rgb"
  except Reject as exc:
    if str(exc) not in ("marker", "heading"):
      return feed, "unresolved"
  d = z.astype("f4") * 0.1
  cloud = np.dstack([RAYS * d[:, :, None], EYE * 1000 - d])
  x, y, h = cloud.transpose(2, 0, 1)
  region = (abs(x) < 130) & (abs(y) < 97) & (h > 12) & (h < 161)
  floor, level = ransac(cloud[region], 1.12)
  distance = cloud @ floor - level * floor[2]
  mask = (distance > 11) & (distance < 86) & (abs(x) < 145) & (abs(y) < 120) & (h > 24)
  if mode == "slope_adapt":
    options = (("adaptive", adaptive),)
  else:
    options = (("net", learned), ("region", consistent), ("adaptive", adaptive))
  for label, fn in options:
    prediction = fn(rgb, mask)
    paint = rgb.copy()
    paint[mask] = PALETTE[prediction[mask]]
    try:
      estimate(paint, z)
    except Reject:
      continue
    return (paint, z), label
  return feed, "unresolved"


def run(bench, c, name, feed=None, record=True, tag=None):
  if feed is None:
    feed = bench.photograph(c)
  corrected, source = recheck(feed, name)
  state = bench.run(c, CORE[name], corrected, record, tag=tag)
  r = state["info"]
  r.update(
    method=name, vision_source=source, network_input=r["feed"], feed=digest(*feed)
  )
  state["rgb"] = feed[0]
  if source in ("net", "region", "adaptive"):
    state["classified"] = corrected[0]
  return state
