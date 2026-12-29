"""Estimate two centres from RGB. The image path receives no object or joint state."""

from dataclasses import dataclass

import cv2
import numpy as np

from . import part as P
from .arm import rz

FOV = 30
EYE_Z = 0.634


@dataclass(frozen=True)
class Mark:
  center: np.ndarray
  ellipse: tuple
  corners: np.ndarray
  pad: np.ndarray


@dataclass(frozen=True)
class Observation:
  center: np.ndarray
  pad: np.ndarray
  axis: float
  shape_error: float


def largest(mask):
  contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
  return max(contours, key=cv2.contourArea, default=None)


def measure(rgb):
  """Find the blue top rim and its metal patch. Works with oblique photos too."""
  r, g, b = cv2.split(rgb.astype("f4"))
  blue = (b > 72) & (b - r > 54) & (b - g > 29) & ((b > 1.83 * r) | (b - r > 101))
  if blue.sum() < 200:
    return None
  cut = np.percentile(b[blue], 85) * 0.69
  mask = np.uint8(blue & (b >= cut)) * 255
  mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
  edge = largest(mask)
  if edge is None or len(edge) < 30:
    return None
  hull = cv2.convexHull(edge)
  ellipse = cv2.fitEllipse(hull) if len(hull) >= 5 else cv2.fitEllipse(edge)
  a, c = sorted(ellipse[1])
  if a < 40 or a / c < 0.38:
    return None
  inside = cv2.drawContours(np.zeros_like(mask), [hull], 0, 255, -1)
  hole = largest(inside & ~mask)
  if hole is None:
    return None
  ratio = cv2.contourArea(hole) / cv2.contourArea(hull)
  if not 0.255 < ratio < 0.56:
    return None
  poly = cv2.convexHull(hole)
  corners = cv2.approxPolyDP(poly, 0.022 * cv2.arcLength(poly, True), True).reshape(
    -1, 2
  )
  if corners.shape != (4, 2):
    return None
  x, y = cv2.minAreaRect(hole)[0]
  return Mark(np.array(ellipse[0]), ellipse, corners.astype(float), np.array([x, y]))


def observe(rgb, eye=P.PICK):
  mark = measure(rgb)
  if mark is None:
    return None
  h, w = rgb.shape[:2]
  mid = np.array([w - 1, h - 1]) / 2
  f = h * 0.5 / np.tan(np.deg2rad(FOV / 2))

  def project(uv, z):
    return eye + (uv - mid) * np.array([1, -1]) * (EYE_Z - z) / f

  cc = project(mark.center, P.Z0 - P.SKIN)
  pp = project(mark.pad, P.Z0)
  corners = project(mark.corners, P.Z0)
  v = np.roll(corners, -1, axis=0) - corners
  axis = np.angle(np.mean(np.exp(4j * np.arctan2(v[:, 1], v[:, 0])))) / 4
  radius = np.array(mark.ellipse[1]) * 0.5 * (EYE_Z - P.Z0 + P.SKIN) / f
  err = max(abs(radius - P.R).max(), abs(np.linalg.norm(v, axis=1) - P.PLATE).max())
  if (
    err > 0.0065
    or np.linalg.norm(cc - pp) > 0.025
    or np.linalg.norm(cc - P.PICK) > 0.045
    or not np.isfinite(cc).all()
  ):
    return None
  return Observation(cc, pp, float(axis), float(err))


@dataclass(frozen=True)
class Plan:
  xy: np.ndarray
  angle: float
  offset: np.ndarray
  clearance: float
  shares: np.ndarray


def candidates(obs):
  # Every cup must fit on the square. In the pad frame the feasible TCP set
  # for a given wrist angle is the intersection of three translated boxes.
  # Search a single 120-degree period of the equilateral tool.
  axes = rz(obs.axis)[:2, :2]
  target = axes.T @ (obs.center - obs.pad)
  yaw = np.deg2rad(np.arange(-60.0, 60.0, 2.0))
  phi = yaw[:, None] - np.pi / 2 - np.arange(3) * 2 * np.pi / 3
  cups = P.SPREAD * np.stack([np.cos(phi), np.sin(phi)], axis=2) @ axes
  inset = P.PLATE / 2 - P.CUP
  lo = -inset - cups.min(1)
  hi = +inset - cups.max(1)
  # Spread the measurement allowance over rim fit, yaw and seating tolerances.
  guard = 0.0022 + min(0.002, obs.shape_error * 0.5)
  tcp = np.clip(target, lo + guard, hi - guard)
  residual = target - tcp
  # Barycentric static distribution of normal forces for a planar payload.
  shares = (1 + 2 * np.einsum("ni,nji->nj", residual, cups) / P.SPREAD**2) / 3
  clearance = np.minimum(tcp - lo, hi - tcp).min(1)
  return yaw, tcp @ axes.T + obs.pad, clearance, shares


def plan(obs, method="balanced"):
  if obs is None:
    return None
  if method in ("balanced", "locked"):
    yaw, xy, border, alpha = candidates(obs)
    # Penalize the largest tension share and limited seal edge clearance.
    # Small changes of yaw are preferred when there is a tie.
    cost = alpha.max(1) + 0.35 * np.maximum(0, 0.10 - alpha.min(1)) + 0.005 * abs(yaw)
    cost += 6.0 * np.maximum(0.0, 0.004 - border)
    cost[border < 0.002] = np.inf
    k = np.argmin(cost) if method == "balanced" else int(np.argmin(abs(yaw)))
    if not np.isfinite(cost[k]):
      return None
    return Plan(xy[k], yaw[k], xy[k] - obs.center, border[k], alpha[k])
  xy = {
    "fixed": P.PICK,
    "rim": obs.center,
    "patch": obs.pad,
    "blend": (obs.pad + obs.center) / 2,
  }[method]
  cups = P.CUPS[:, :2] @ np.array([[0.0, -1.0], [-1.0, 0.0]])
  edge = np.abs((cups + xy - obs.pad) @ rz(obs.axis)[:2, :2]).max()
  alpha = (1 + 2 * cups @ (obs.center - xy) / P.SPREAD**2) / 3
  return Plan(xy, 0.0, xy - obs.center, P.PLATE / 2 - P.CUP - edge, alpha)


def corrupt(rgb, rng, strong=False):
  gain = rng.uniform(0.80, 1.08, (1, 1, 3))
  img = rgb.astype("f4") * gain
  if strong:
    h, w = img.shape[:2]
    y, x = np.ogrid[:h, :w]
    band = (x - w / 2) * rng.uniform(-1, 1) + (y - h / 2) - rng.uniform(-60, 60)
    img += 98 * np.exp(-((band / rng.uniform(13, 30)) ** 2))[:, :, None]
  img += rng.normal(0, 3.5, img.shape)
  return cv2.GaussianBlur(np.uint8(np.clip(img, 0, 255)), (3, 3), 0.8)
