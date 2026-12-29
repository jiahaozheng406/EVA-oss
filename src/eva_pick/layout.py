"""Task generation only: feasible starts and receiving pads, before any policy runs."""

from dataclasses import replace

import cv2
import numpy as np

from .pair_scene import paired
from .vision import FOCAL, rot
from .world import CX, CY, EDGE, EYE, TABLE

# Convex envelopes include circles via circumscribed tangent polygons. A
# 3 mm square dilation of each strictly separates both object meshes.
Q = np.array([[3, 3], [-3, 3], [-3, -3], [3, -3]], float)
ANGLES = np.arange(32) * np.pi / 16.0
ARC = np.stack([np.cos(ANGLES), np.sin(ANGLES)], axis=1) / np.cos(np.pi / 32)


def hull(item, angle):
  points = []
  for form, x, y, a, b in item.pieces:
    outline = np.array([x, y]) + (ARC * a if form == "disk" else np.sign(Q) * [a, b])
    points.extend(outline)
  outline = np.array(points) @ rot(angle).T
  p = (outline[:, None, :] + Q).reshape(-1, 2)
  return cv2.convexHull(p.astype("f4")).reshape(-1, 2)


def acceptable(items, local, poses, sign):
  polygons = []
  for item, delta, p in zip(items, local, poses):
    u = p + delta
    # Tray bounds [-407,-73] x [61,279] mm (sign-reflected on input).
    if (
      np.min(u[:, 0]) < -407.0
      or np.max(u[:, 0]) > -73.0
      or np.min(sign * u[:, 1]) < 61.0
      or np.max(sign * u[:, 1]) > 279.0
    ):
      return False
    if not 241 <= np.linalg.norm(p) <= 307.0:
      return False
    limit = (1000 * (EYE - TABLE) - item.height) / FOCAL * (EDGE / 2 - 3)
    if abs(u - [1000 * CX, sign * 1000 * CY]).max() > limit:
      return False
    polygons.append(u.astype("f4"))
  return cv2.intersectConvexConvex(*polygons)[0] <= 1e-4


def feasible(task):
  items = [c.item for c in task.items]
  for sign in (-1, 1):
    local = [hull(c.item, c.yaw if sign < 0 else c.heading) for c in task.items]
    p = np.array([(c.x, c.y) if sign < 0 else (c.dx, c.dy) for c in task.items])
    if not acceptable(items, local, p, sign):
      return False
  return True


def arrange(seed, index=0, scale=0.92, noise="normal", first=None):
  raw = paired(seed, index, scale, noise, first)
  rng = np.random.default_rng(941047 + seed)
  items = [c.item for c in raw.items]
  poses = []
  for sign in (-1, 1):
    a = np.array([c.yaw if sign < 0 else c.heading for c in raw.items])
    orig = np.array([(c.x, c.y) if sign < 0 else (c.dx, c.dy) for c in raw.items])
    order = np.argsort(orig[:, 0])
    valid = False
    for k in range(7):
      local = [hull(c.item, t) for c, t in zip(raw.items, a)]
      for _ in range(80):
        q = np.empty((2, 2))
        q[order[0]] = rng.uniform([-278, 122.0], [-254, 130.0])
        q[order[1]] = rng.uniform([-169, 210.0], [-148, 218.0])
        q[:, 1] *= sign
        if acceptable(items, local, q, sign):
          valid = True
          break
      if valid:
        break
      a *= 0.72
    if not valid:
      raise ValueError(f"Infeasible dual arrangement {index} {seed} {scale}")
    poses.append(np.column_stack([q, a]))
  labels = [None] * 2
  actual = []
  for k, c in enumerate(raw.items):
    x, y, yaw = map(float, poses[0][k])
    u, v, t = map(float, poses[1][k])
    actual.append(replace(c, x=x, y=y, yaw=yaw, dx=u, dy=v, heading=t))
    labels[c.paint] = (u, v, t)
  return replace(raw, items=tuple(actual), slots=tuple(labels))
