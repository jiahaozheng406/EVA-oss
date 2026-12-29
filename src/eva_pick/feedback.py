"""Bottom-view visual registration after pickup, before generating drop actions.

Only the nominal reader calibration, measured RGB-D, encoder positions and
user goal are permitted. Estimate how the object actually hangs from the
tool via the planar rectangular label. No object coordinate or pose input.
"""

from dataclasses import replace

import cv2
import numpy as np

from .control import tip
from .vision import MID, rot
from .world import EDGE, STATION, TABLE


def segment(frame, code):
  a = frame.astype("f4")
  winner = np.argmax(a, axis=-1)
  q = (
    (winner == code)
    & (a.max(2) > 155)
    & ((a.max(2) - np.partition(a, 1, axis=-1)[:, :, 1]) > 85)
  )
  n, L, stats, centers = cv2.connectedComponentsWithStats(q.astype("u1"))
  eligible = [
    j
    for j in range(1, n)
    if 125 <= stats[j, 4] < 1800 and np.max(np.abs(centers[j] - MID)) < 76
  ]
  if not eligible:
    return None
  j = max(eligible, key=lambda j: stats[j, 4])
  v, u = np.nonzero(L == j)
  return np.column_stack([u, v]).astype(float)


def anglesigned(angle):
  return (angle + 90.0) % 180.0 - 90.0


def project(uv, sign, fk, height):
  """Backproject the indicator rays onto the measured lower face."""
  origin = np.array([STATION[0], sign * 0.034, 0.014])
  axis = np.array(STATION) - origin
  axis /= np.linalg.norm(axis)
  right = np.cross(axis, [0.0, 1.0, 0.0])
  right /= np.linalg.norm(right)
  up = np.cross(right, axis)
  u, v = ((uv - MID) / (0.5 * EDGE / np.tan(np.deg2rad(40.0)))).T
  rays = axis + u[:, None] * right - v[:, None] * up
  normal = fk[:3, 2]
  plane = fk[:3, 3] + normal * (height * 0.001 - TABLE + 0.00017)
  d = ((plane - origin) @ normal) / (rays @ normal)
  if not np.isfinite(d).all() or min(d) <= 0.0:
    return None
  return ((origin + d[:, None] * rays - fk[:3, 3]) @ fk[:3, :2]) * 1000.0


def refit(ctx, enc, frame):
  pts = segment(frame, ctx.route)
  meta = dict(applied=False, reason="label", shift_mm=None, angle_deg=None)
  if pts is None:
    return ctx, meta
  fk = tip(enc)
  cloud = project(pts, ctx.command.sign, fk, ctx.obs.top)
  if cloud is None:
    return ctx, meta
  mid = cloud.mean(0)
  vals, vec = np.linalg.eigh(np.cov(cloud.T))
  length, width = np.sqrt(12 * vals[::-1])
  # Require the observed 30 x 9 mm code to be sufficiently complete.
  if not (26 < length < 34 and 7 < width < 11.5):
    return ctx, meta
  old = ctx.grasp.roll - 90.0
  direction = np.rad2deg(np.arctan2(vec[1, 1], vec[0, 1]))
  error = anglesigned(direction - old)
  theta = np.deg2rad(old + error)
  cs, sn = np.cos(theta), np.sin(theta)
  to_obj = np.array([[cs, sn], [sn, -cs]])
  # The ink-midpoint and the bottom label have the same XY coordinates
  # in this catalog. Their offset from the silhouette centroid is measured.
  estimated = ctx.obs.mark_offset - mid @ to_obj
  diff = estimated - ctx.grasp.rel
  length = float(np.linalg.norm(diff))
  meta.update(
    shift_mm=length,
    angle_deg=float(error),
    estimate=estimated.tolist(),
    centroid_px=pts.mean(0).tolist(),
    pixel_count=len(pts),
  )
  if length > 13.0 or abs(error) > 11.0:
    meta["reason"] = "inconsistent"
    return ctx, meta
  if length < 0.72 and abs(error) < 1.15:
    meta["reason"] = "deadband"
    return ctx, meta
  # Ignore subpixel orientation noise when correcting larger translations.
  goal = ctx.finish.copy()
  if length >= 0.72:
    goal[:2] += rot(ctx.target[2]) @ diff
  if abs(error) >= 1.15:
    goal[2] += error
  meta.update(
    applied=True, reason="updated", old=ctx.finish.tolist(), new=goal.tolist()
  )
  return replace(ctx, finish=goal), meta
