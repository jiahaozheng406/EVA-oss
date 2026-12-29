"""Vision-only contact proposals from RGB and metric depth. No simulator state."""

from dataclasses import dataclass

import cv2
import numpy as np

from eva_twin import part as P

from .world import CX, CY, EDGE, EYE, FOV

FOCAL = 0.5 * EDGE / np.tan(np.deg2rad(FOV / 2))
MID = (EDGE - 1) / 2
# Sampling grid in the object's visual reference frame. Units are mm or degrees.
ANGLE = np.array([0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0, 59.0, -59.0])
pairs = [
  (x, y)
  for x in np.arange(-12, 12.1, 1.5)
  for y in np.arange(-12, 12.1, 1.5)
  if x * x + y * y <= 12.5**2
]
OFF = np.asarray([(x, y) for d in ANGLE for x, y in pairs])
ROT = np.repeat(ANGLE, len(pairs))


def rot(theta):
  c, s = np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta))
  return np.array([[c, -s], [s, c]])


LIPS = (P.CUPS[:, :2] * 1000) @ np.array([[0.0, -1.0], [-1.0, 0.0]])
NODES = np.stack([LIPS @ rot(d).T for d in ANGLE])
NODES = np.repeat(NODES, len(pairs), axis=0)
CONTACTS = NODES + OFF[:, None, :]
SHARE = (1 - 2 * np.einsum("nkd,nd->nk", NODES, OFF) / (P.SPREAD * 1000) ** 2) / 3
SUPPORT = np.max(SHARE, axis=1)
NOMINAL = round(1000 * P.CUP, 6)


class Reject(ValueError):
  pass


def component(mask, pitch):
  n, lab, stat, cent = cv2.connectedComponentsWithStats(mask.astype("u1"))
  expected = np.pi * (4.4 / pitch) ** 2
  ids = [
    j
    for j in range(1, n)
    if 0.52 * expected <= stat[j, 4] <= 1.35 * expected
    and 0.72 < stat[j, 2] / stat[j, 3] < 1.40
    and stat[j, 4] / (stat[j, 2] * stat[j, 3]) > 0.60
  ]
  if not ids:
    raise Reject("marker")
  return cent[min(ids, key=lambda j: abs(stat[j, 4] - expected))]


@dataclass(frozen=True)
class Observation:
  center: np.ndarray
  yaw: float
  top: float
  mass_center_px: np.ndarray
  pitch_mm: float
  surface: np.ndarray
  orange: np.ndarray
  gap: np.ndarray
  tint: np.ndarray
  mark_offset: np.ndarray

  def project(self, pts):
    return (np.asarray(pts) - self.center) / self.pitch_mm * np.array(
      [1.0, -1.0]
    ) + self.mass_center_px

  def clearance(self, points):
    uv = self.project(points).astype("f4")
    data = cv2.remap(
      self.gap, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )
    return data * self.pitch_mm - NOMINAL - 0.5 * self.pitch_mm


@dataclass(frozen=True)
class Grasp:
  pose: np.ndarray
  rel: np.ndarray
  roll: float
  cups: np.ndarray
  margins: np.ndarray
  valid_count: int


def observe(rgb, depth, view="pick"):
  if rgb.shape != (EDGE, EDGE, 3) or depth.shape != rgb.shape[:2]:
    raise Reject("sensor")
  # Remove tabletop, stationary readers and high robot links by depth range.
  in_slab = (depth > 4540) & (depth < 5470)
  n, lab, stats, cent = cv2.connectedComponentsWithStats(in_slab.astype("u1"))
  if n <= 1:
    raise Reject("empty")
  j = 1 + np.argmax(stats[1:, 4])
  x, y, w, h, count = stats[j]
  if count < 2800 or x <= 0 or y <= 0 or x + w >= EDGE or y + h >= EDGE:
    raise Reject("extent")
  mask = lab == j
  top_d = float(np.median(depth[mask])) * 0.1
  mask &= np.abs(depth * 0.1 - top_d) < 2.2
  if np.sum(mask) < 2600:
    raise Reject("depth")
  v, u = np.nonzero(mask)
  center = np.array([u.mean(), v.mean()])
  pitch = top_d / FOCAL
  xy = (
    np.array([CX * 1000.0, (-1 if view == "pick" else 1) * CY * 1000.0])
    + (center - MID) * np.array([1, -1]) * pitch
  )
  a = rgb.astype("f4")
  lo, hi = a.min(-1), a.max(-1)
  neutral = mask & ((hi - lo) < 0.25 * hi + 8)
  dark = component(neutral & (hi < 149), pitch)
  white = component(mask & ((hi - lo) < 0.16 * hi + 6) & (hi >= 149), pitch)
  dx, dy = white - dark
  if not 25 < np.hypot(dx, dy) * pitch < 56:
    raise Reject("heading")
  heading = float(np.degrees(np.arctan2(-dy, dx)))
  r, g, b = a.transpose(2, 0, 1)
  forbidden = mask & (r > b + 40) & (g > b + 24) & (r > g - 3)
  forbidden = cv2.morphologyEx(
    forbidden.astype("u1"), cv2.MORPH_CLOSE, np.ones((3, 3), "u1")
  ).astype(bool)
  safe = (mask & ~forbidden).astype("u1")
  gap = cv2.distanceTransform(safe, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
  return Observation(
    xy,
    heading,
    1000 * EYE - top_d,
    center,
    pitch,
    mask,
    forbidden,
    gap,
    rgb,
    (((white + dark) * 0.5 - center) * np.array([pitch, -pitch])) @ rot(heading),
  )


def choose(obs, method="surface"):
  if method == "legacy":
    from eva_twin.target import Observation as Original
    from eva_twin.target import plan

    # Give the old balanced contact planner the new camera localization.
    # Its fixed 92 mm square cannot represent holes or porous strips.
    xyz = obs.center * 0.001
    res = plan(Original(xyz, xyz, np.deg2rad(obs.yaw), 0.0), "balanced")
    if res is None:
      raise Reject("legacy_pad")
    theta = float(np.rad2deg(res.angle))
    cups = LIPS @ rot(theta).T + res.xy * 1000.0
    return Grasp(
      np.r_[res.xy * 1000.0, theta],
      res.offset * 1000 @ rot(obs.yaw),
      theta - obs.yaw,
      cups,
      obs.clearance(cups[None])[0],
      0,
    )
  if method == "center":
    # Fixed head centred at the visual centroid; no planning of the lip footprint.
    theta = 0.0
    cups = obs.center + LIPS
    return Grasp(
      np.r_[obs.center, theta],
      np.zeros(2),
      -obs.yaw,
      cups,
      obs.clearance(cups[None])[0],
      0,
    )
  if method != "surface":
    raise ValueError(method)
  r = rot(obs.yaw)
  cups = CONTACTS @ r.T + obs.center
  margins = obs.clearance(cups)
  edge = margins.min(1)
  ok = (edge >= 0.55) & (SHARE.min(1) > 0.05)
  if not np.any(ok):
    raise Reject("no_seal")
  # Robust centre first; saturate excess edge margin, then penalize eccentric
  # loading, angular travel and solutions near the edge of the reach annulus.
  rad = np.linalg.norm(OFF @ r.T + obs.center, axis=1)
  score = (
    np.minimum(edge, 4.3) - 0.105 * np.linalg.norm(OFF, axis=1) - 0.017 * np.abs(ROT)
  )
  score -= (
    3.1 * (SUPPORT - 1 / 3)
    + np.maximum(0.0, rad - 302.0)
    + np.maximum(0.0, 237.0 - rad)
  )
  j = int(np.argmax(np.where(ok, score, -np.inf)))
  pose = np.r_[obs.center + OFF[j] @ r.T, obs.yaw + ROT[j]]
  return Grasp(pose, OFF[j].copy(), float(ROT[j]), cups[j], margins[j], int(ok.sum()))


def tiles(obs, g):
  # The network sees the real camera crop, an RGB-D feasibility mask, and
  # the three proposed lip centres before deciding joint positions.
  aid = np.zeros(obs.gap.shape, dtype="u1")
  for p in np.rint(obs.project(g.cups)).astype(int):
    cv2.circle(aid, tuple(p), round(8.5 / obs.pitch_mm), 255, -1)
  s = 64
  mask = np.stack((obs.surface * 255, obs.orange * 255, aid), -1).astype("u1")
  return np.concatenate(
    [cv2.resize(x, (s, s), interpolation=cv2.INTER_AREA) for x in (obs.tint, mask)],
    axis=2,
  )


def read_tag(rgb):
  if rgb.shape != (EDGE, EDGE, 3):
    raise Reject("reader")
  crop = rgb[115:269, 115:269].astype("f4")
  peak = crop.max(2)
  delta = peak - np.partition(crop, 1, axis=-1)[:, :, 1]
  winner = np.argmax(crop, axis=2)
  mask = (peak > 155) & (delta > 85)
  stats = np.array([int(np.count_nonzero(mask & (winner == j))) for j in range(3)])
  if stats.max() < 65 or np.partition(stats, -2)[-2] > 0.45 * stats.max():
    raise Reject("barcode")
  return int(np.argmax(stats)), stats.tolist()


def transport(obs, g, destination):
  # Carry the measured relative offset through the requested object rotation.
  x, y, t = destination
  return np.r_[np.array([x, y]) + rot(t) @ g.rel, t + g.roll]
