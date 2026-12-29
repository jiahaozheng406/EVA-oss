"""Pose-indexed, image-only grasp ranking with a physical exclusion mask."""

from functools import lru_cache

import cv2
import numpy as np

from . import OUT
from .dataset import fingerprint, load
from .features import runtime
from .vision import CONTACTS, NOMINAL, OFF, ROT, SHARE, Grasp, Reject, rot

NET_DIR = OUT / "grasp"
SIDE = 96
PITCH = 1.5
V, U = np.mgrid[:SIDE, :SIDE].astype("f4")
POINTS = (np.stack((U, V), axis=-1) - (SIDE - 1) * 0.5) * PITCH
# Visual reference frame in millimetres, with image rows increasing along +Y.
GRID = (CONTACTS / ((SIDE - 1) * 0.5 * PITCH)).astype("f4")
FIXED = np.stack(
  (np.linalg.norm(OFF, axis=1) / 12.0, abs(ROT) / 60.0, SHARE.max(1)), axis=-1
).astype("f4")


def crop(obs, supervise=False):
  uv = obs.project(POINTS @ rot(obs.yaw).T + obs.center).astype("f4")
  rgbm = np.concatenate(
    (
      obs.tint,
      (obs.surface[:, :, None] * 255).astype("u1"),
      (obs.orange[:, :, None] * 255).astype("u1"),
    ),
    axis=2,
  )
  # OpenCV's packed interpolation on some builds supports only <= 4 channels.
  image = np.concatenate(
    [
      cv2.remap(rgbm[:, :, f], uv, None, cv2.INTER_LINEAR)
      for f in (slice(0, 3), slice(3, 5))
    ],
    axis=-1,
  )
  if not supervise:
    return image
  gap = (
    cv2.remap(obs.gap, uv, None, cv2.INTER_LINEAR) * obs.pitch_mm
    - NOMINAL
    - 0.5 * obs.pitch_mm
  )
  return image, np.clip(gap, -4, 6).astype("f4")


def project(obs):
  r = rot(obs.yaw).T
  uv = CONTACTS @ r + obs.center
  margins = obs.clearance(uv)
  safe = (margins.min(1) >= 0.55) & (SHARE.min(1) > 0.05)
  return uv, margins, safe


@lru_cache(maxsize=1)
def network():
  path = NET_DIR / "rank.onnx"
  if fingerprint(path) != load(NET_DIR / "result.json")["onnx"]:
    raise ValueError("Invalid proposal weights")
  return runtime(str(path))


def propose(obs):
  patch = crop(obs)
  frame = np.ascontiguousarray(patch.transpose(2, 0, 1)[None].astype("f4") / 255)
  logits, heat = network().run(["priority", "seal"], {"patch": frame})
  cups, margins, safe = project(obs)
  if not safe.any():
    raise Reject("no_seal")
  if not np.isfinite(logits).all():
    raise Reject("grasp_network")
  # A hard veto excludes rim overhang and load-bearing infeasibility.
  # Among feasible poses only the trained ranker chooses the command.
  idx = int(np.argmax(np.where(safe, logits[0], -np.inf)))
  raw = int(logits[0].argmax())
  g = Grasp(
    np.r_[obs.center + OFF[idx] @ rot(obs.yaw).T, obs.yaw + ROT[idx]],
    OFF[idx].copy(),
    float(ROT[idx]),
    cups[idx],
    margins[idx],
    int(safe.sum()),
  )
  return g, dict(
    index=idx, raw_index=raw, veto=int(idx != raw), heat=heat[0, 0], patch=patch
  )
