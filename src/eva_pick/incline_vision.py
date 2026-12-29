"""Recover support and object planes, metric surface coordinates and world normal from depth."""

from dataclasses import dataclass, replace

import cv2
import numpy as np

from .incline_model import basis
from .vision import FOCAL, MID, Reject, observe
from .world import CX, CY, EDGE, EYE, TABLE

V, U = np.mgrid[0:EDGE, 0:EDGE]
RAYS = (np.stack([U - MID, MID - V], axis=-1) / FOCAL).astype("f4")
CENTER = np.array([CX, -CY]) * 1000.0
PITCH = 500 / FOCAL
GRID = np.stack([(U - MID) * PITCH, (MID - V) * PITCH], axis=-1).astype("f4")


def ransac(points, scale):
  if len(points) < 1600:
    raise Reject("depth")
  rng = np.random.default_rng(24913)
  pool = points[rng.integers(len(points), size=2048)]
  triples = pool[rng.integers(len(pool), size=(72, 3))]
  a = triples[:, 0]
  n = np.cross(triples[:, 1] - a, triples[:, 2] - a)
  n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 0.001)
  viable = abs(n[:, 2]) > 0.945
  if not viable.any():
    raise Reject("depth")
  n = n[viable]
  k = (n * a[viable]).sum(1)
  size = (abs(pool @ n.T - k) < scale).sum(0)
  j = int(size.argmax())
  if size[j] < 420:
    raise Reject("depth")
  ok = abs(points @ n[j] - k[j]) < scale
  for _ in range(2):
    if ok.sum() < 1500:
      raise Reject("depth")
    x = points[ok].astype(float)
    M = np.column_stack([x[:, :2], np.ones(len(x))])
    first, second, z = np.linalg.lstsq(M, x[:, 2], rcond=None)[0]
    normal = np.array([-first, -second, 1.0])
    normal /= np.linalg.norm(normal)
    ok = abs(points @ normal - z * normal[2]) < scale
  return normal, z


@dataclass(frozen=True)
class Surface:
  obs: object
  normal: np.ndarray
  rotation: np.ndarray
  height: float
  thickness: float
  platform: np.ndarray
  plane_z: float
  residual: float

  def world(self, xy):
    return (np.asarray(xy) - CENTER) @ self.rotation[:, :2].T + np.r_[
      CENTER, self.height
    ]

  def project(self, xy):
    p = self.world(xy)
    return MID + ((p[..., :2] - CENTER) * [1.0, -1.0]) * (
      FOCAL / (EYE * 1.0e3 - p[..., 2, None])
    )


def estimate(rgb, z):
  if z.shape != (EDGE, EDGE) or rgb.shape != (EDGE, EDGE, 3):
    raise Reject("sensor")
  d = z.astype("f4") * 0.1
  cloud = np.dstack([RAYS * d[:, :, None], EYE * 1000 - d])
  x, y, h = cloud.transpose(2, 0, 1)
  region = (abs(x) < 130) & (abs(y) < 97) & (h > 12) & (h < 161)
  floor, level = ransac(cloud[region], 1.12)
  altitude = cloud @ floor - level * floor[2]
  obj = (abs(x) < 145) & (abs(y) < 120) & (altitude > 11) & (altitude < 86) & (h > 24)
  normal, top = ransac(cloud[obj], 1.18)
  if normal @ floor < 0.996 or normal[2] < 0.976:
    raise Reject("plane")
  distance = cloud @ normal - top * normal[2]
  mask = obj & (abs(distance) < 1.25)
  if mask.sum() < 2800:
    raise Reject("depth")
  rmse = float(np.sqrt(np.mean(distance[mask] ** 2)))
  # Height difference of parallel planes, evaluated near the patch centre.
  centre = cloud[mask].mean(0)
  thickness = float(centre @ floor - level * floor[2])
  if not 17.0 < thickness < 82.0:
    raise Reject("depth")
  R = basis(normal)
  local = GRID @ R[:, :2].T
  uv = (
    MID + local[:, :, :2] * [1.0, -1.0] * (FOCAL / (EYE * 1000 - top - local[:, :, 2:]))
  ).astype("f4")
  surface = cv2.remap(mask.astype("u1"), uv, None, cv2.INTER_NEAREST)
  surface = cv2.morphologyEx(surface, cv2.MORPH_CLOSE, np.ones((3, 3), "u1"))
  image = cv2.remap(rgb, uv, None, cv2.INTER_LINEAR)
  # Constant virtual depth means a metric orthographic patch at 500/FOCAL mm/px.
  padded = surface.astype("u2") * 5000
  obs = observe(image, padded)
  obs = replace(obs, top=1000 * TABLE + thickness)
  return Surface(obs, normal, R, float(top), thickness, floor, float(level), rmse)
