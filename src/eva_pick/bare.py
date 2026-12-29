"""Unmarked tabletop objects: infer appearance, axial direction and safe surface."""

from dataclasses import dataclass

import cv2
import numpy as np

from .vision import FOCAL, MID, Observation, Reject
from .world import CX, CY, EYE


@dataclass(frozen=True)
class Detection:
  obs: Observation
  color: int
  round: bool
  quality: float


def ratio(rgb):
  r, g, b = np.moveaxis(rgb.astype("f4"), -1, 0)
  saturation = np.maximum(b, g) - r
  valid = (saturation > 30) & (b > r + 26) & (g > r + 26)
  return (b - g) / np.maximum(saturation, 1.0), valid


def color_of(rgb):
  score, ok = ratio(rgb)
  if np.sum(ok) < 80:
    raise Reject("color")
  value = float(np.median(score[ok]))
  return int(value < 0.17), value


def reader(rgb):
  # Wider annulus includes the rim of an empty frame, excludes the arm.
  v, u = np.ogrid[: rgb.shape[0], : rgb.shape[1]]
  return color_of(rgb[(u - MID) ** 2 + (v - MID) ** 2 < 52**2])


def orientation(mask):
  contours, _ = cv2.findContours(
    mask.astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
  )
  if not contours:
    raise Reject("extent")
  c = max(contours, key=cv2.contourArea)
  xy = c[:, 0].astype(float)
  r = np.linalg.norm(xy - xy.mean(0), axis=1)
  if np.std(r) / np.mean(r) < 0.025:
    return 0.0, True
  # Rectangular near-square covers: use a supporting line, not PCA. Long
  # capsules / double arcs: the principal axis of the interior is stabler.
  (_, _), (w, h), a = cv2.minAreaRect(c)
  if max(w, h) > 1.22 * min(w, h):
    v, u = np.nonzero(mask)
    eig, axes = np.linalg.eigh(np.cov(np.stack([u, v])))
    if eig[1] > 1.3 * eig[0]:
      a = np.rad2deg(np.arctan2(axes[1, 1], axes[0, 1]))
  return float((45.0 - a) % 90.0 - 45.0), False


def from_mask(rgb, z, mask, view):
  d = float(np.median(z[mask]))
  mask = mask & (np.abs(z.astype(float) - d) < 22.0)
  v, u = np.nonzero(mask)
  if len(u) < 2600:
    raise Reject("depth")
  if (
    min(u) == 0
    or min(v) == 0
    or max(u) == rgb.shape[1] - 1
    or max(v) == rgb.shape[0] - 1
  ):
    raise Reject("extent")
  mu = np.array([u.mean(), v.mean()])
  pitch = 0.1 * d / FOCAL
  center = np.array([1000 * CX, 1000 * CY * (1 if view == "place" else -1)]) + (
    mu - MID
  ) * [pitch, -pitch]
  yaw, circular = orientation(mask)
  red, green, blue = np.moveaxis(rgb.astype(float), -1, 0)
  forbidden = mask & (red > blue + 40) & (green > blue + 24) & (red > green - 3)
  forbidden = cv2.morphologyEx(
    forbidden.astype("u1"), cv2.MORPH_CLOSE, np.ones((3, 3), "u1")
  ).astype(bool)
  ok = mask & ~forbidden
  gap = cv2.distanceTransform(ok.astype("u1"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
  code, val = color_of(rgb[ok])
  obs = Observation(
    center, yaw, 1000 * EYE - 0.1 * d, mu, pitch, mask, forbidden, gap, rgb, np.zeros(2)
  )
  return Detection(obs, code, circular, val)


def detect(rgb, z, view="pick"):
  mask = (z > 4540) & (z < 5470)
  n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("u1"))
  result = {}
  for i in range(1, n):
    if stats[i, 4] < 2600:
      continue
    component = labels == i
    # Adjacent objects can touch in image space. Split on coherent depth or
    # chromatic boundaries before fitting their silhouettes.
    for layer in layers(rgb, z, component):
      det = from_mask(rgb, z, layer, view)
      if det.color in result:
        raise Reject("ambiguous")
      result[det.color] = det
  return result


def layers(rgb, z, component):
  if component.sum() < 17000:
    return [component]
  scores, ok = ratio(rgb)
  k = np.ones((5, 5), "u1")
  cores = [
    cv2.morphologyEx(
      (ok & component & (scores < 0.17 if j else scores >= 0.17)).astype("u1"),
      cv2.MORPH_OPEN,
      k,
    ).astype(bool)
    for j in range(2)
  ]
  if any(v.sum() < 2600 for v in cores):
    return [component]
  depths = [float(np.median(z[v])) for v in cores]
  if abs(depths[0] - depths[1]) >= 44.0:
    d = np.abs(z.astype(float) - depths[0]) < np.abs(z.astype(float) - depths[1])
  else:
    dist = [cv2.distanceTransform((~v).astype("u1"), cv2.DIST_L2, 5) for v in cores]
    d = dist[0] <= dist[1]
  return [component & d, component & ~d]
