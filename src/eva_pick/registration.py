"""Calibrate planar drift of the overhead RGB-D mount from its image.

Four non-collinear bench points are sufficient. A leave-one-out residual
rejects inconsistent observations. No nominal object pose is an input.
"""

from dataclasses import replace
from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .vision import FOCAL, MID
from .world import CX, CY, EYE, SURVEY


def align(X, Y):
  cx, cy = X.mean(0), Y.mean(0)
  u, sv, v = np.linalg.svd((X - cx).T @ (Y - cy))
  if sv.min() < 100:
    return None
  M = u @ v
  if np.linalg.det(M) < 0:
    return None
  return M, cy - cx @ M


def register(rgb):
  # Positions of stationary registration discs with known surveyed spacing.
  r, g, b = rgb.astype("f4").transpose(2, 0, 1)
  mask = (r > 130) & (g < 0.5 * r) & (b < 0.54 * r)
  n, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype("u1"))
  obs = np.array([centers[i] for i in range(1, n) if 48 <= stats[i, -1] <= 160])
  if len(obs) < 4:
    return None
  X = (obs - MID) * np.array([1.0, -1.0]) * ((EYE - 0.001) * 1000 / FOCAL) + np.array(
    [CX, -CY]
  ) * 1e3
  Y = SURVEY[:, :2] * 1000
  dist = np.linalg.norm(X[:, None] - Y[None], axis=2)
  i, j = linear_sum_assignment(dist)
  good = dist[i, j] < 34
  if good.sum() < 4:
    return None
  src, tgt = X[i[good]], Y[j[good]]
  best = None
  for group in combinations(range(len(src)), 3):
    keep = np.array(group)
    fit = align(src[keep], tgt[keep])
    if fit is None:
      continue
    M, t = fit
    err = np.linalg.norm(src @ M + t - tgt, axis=1)
    ok = err < 0.88
    if ok.sum() < 4:
      continue
    key = (int(ok.sum()), -float(err[ok].mean()))
    if best is None or key > best[0]:
      best = (key, ok)
  if best is None:
    return None
  keep = best[1]
  fit = align(src[keep], tgt[keep])
  if fit is None:
    return None
  M, t = fit
  yaw = float(np.rad2deg(np.arctan2(M[0, 1], M[0, 0])))
  res = float(np.sqrt(np.mean(np.sum((src[keep] @ M + t - tgt[keep]) ** 2, axis=1))))
  if res > 0.55 or abs(yaw) > 9.0:
    return None
  return M, t, yaw, res, obs[i[good]][keep]


def calibrate(ctx):
  fit = register(ctx.obs.tint)
  if fit is None:
    return ctx, dict(reason="unknown", applied=False)
  M, t, yaw, rms, pixels = fit
  g = ctx.grasp
  corrected = g.pose[:2] @ M + t
  change = float(np.linalg.norm(corrected - g.pose[:2]))
  d = dict(
    count=len(pixels), points=pixels.tolist(), angle_deg=yaw, rms=rms, shift_mm=change
  )
  if change > 16.0:
    return ctx, dict(**d, reason="uncertain", applied=False)
  if change < 0.4 and abs(yaw) < 0.35:
    return ctx, dict(**d, reason="deadband", applied=False)
  new = replace(g, pose=np.r_[corrected, g.pose[2] + yaw], cups=g.cups @ M + t)
  return replace(ctx, grasp=new), dict(
    **d, applied=True, reason="adjusted", goal=new.pose.tolist()
  )
