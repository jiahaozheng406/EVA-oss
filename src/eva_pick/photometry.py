"""Calibrate feature colors, then run the unchanged geometric vision front-end.

The learned classifier is trained from normal RGB-D training frames only.
Class colors encode measured pixels, never a new center, pose or marker.
"""

from functools import lru_cache

import cv2
import numpy as np

from . import OUT
from .dataset import fingerprint, load
from .episode import digest
from .features import runtime
from .policy import actor
from .vision import Reject, observe

ROOT = OUT / "optics"
NET = ROOT / "segment.onnx"
BRANCH = {
  "net": "act_fk",
  "net_rule": "geometry",
  "adaptive": "act_fk",
  "adaptive_rule": "geometry",
}
NAMES = {
  "net": "视觉网络 + ACT",
  "net_rule": "视觉网络 + 逆解",
  "adaptive": "自适应颜色 + ACT",
  "adaptive_rule": "自适应颜色 + 逆解",
}
PALETTE = np.array(
  [[57, 149, 212], [32, 36, 40], [240, 243, 246], [238, 157, 42]], "u1"
)


def slab(depth):
  n, components, stats, _ = cv2.connectedComponentsWithStats(
    ((depth > 4540) & (depth < 5470)).astype("u1")
  )
  if n < 2:
    raise Reject("empty")
  mask = components == (1 + np.argmax(stats[1:, 4]))
  if mask.sum() < 2800:
    raise Reject("depth")
  return mask & (np.abs(depth.astype(float) - np.median(depth[mask])) < 22)


def adaptive(rgb, mask):
  # Conventional comparator: chroma and an image-relative black/white split.
  u = rgb.astype("f4")
  r, g, b = u.transpose(2, 0, 1)
  lo, hi = u.min(2), u.max(2)
  neutral = mask & ((hi - lo) < 0.255 * hi + 12.0)
  out = np.zeros(mask.shape, "u1")
  if neutral.sum() > 80:
    cutoff, _ = cv2.threshold(
      hi[neutral].astype("u1"), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    out[neutral & (hi <= cutoff)] = 1
    out[neutral & (hi > cutoff)] = 2
  out[mask & (r > b + 32) & (g > b + 14) & (r > g - 18)] = 3
  return out


@lru_cache(maxsize=1)
def optics():
  if fingerprint(NET) != load(ROOT / "result.json")["deploy_sha"]:
    raise ValueError("Segmenter check")
  return runtime(str(NET))


def learned(rgb, mask):
  x = np.concatenate((rgb, mask[:, :, None].astype("u1") * 255), -1)
  t = np.ascontiguousarray(x.astype("f4").transpose(2, 0, 1)[None] / 255)
  logits = optics().run(["scores"], {"appearance": t})[0]
  return np.argmax(logits[0], axis=0).astype("u1")


def labels(rgb, z, method):
  mask = slab(z)
  seg = (adaptive if method.startswith("adaptive") else learned)(rgb, mask)
  false_color = rgb.copy()
  false_color[mask] = PALETTE[seg[mask]]
  return false_color, seg, mask


def process(feed, method):
  raw, depth = feed
  try:
    image, _, _ = labels(raw, depth, method)
  except Reject:
    return feed
  return image, depth


def run(bench, scenario, method, feed=None, *, record=False, seed=31):
  if method not in BRANCH:
    raise ValueError("No sensor variant")
  if feed is None:
    feed = bench.photograph(scenario)
  control = actor(BRANCH[method], seed)
  control.name = method
  # One camera acquisition, no future observation or action delay. Both
  # photometric baselines send canonical classes to the exact same actor.
  normalized = process(feed, method)
  d = bench.run(scenario, control, normalized, record=record)
  d["classified"] = normalized[0]
  d["rgb"] = feed[0]
  r = d["info"]
  r["network_input"] = r["feed"]
  r["feed"] = digest(*feed)
  r["active_feed"] = r["feed"]
  return d


def weak_labels(rgb, z):
  # A successful, clean teacher measurement; exclude unmatched components.
  obs = observe(rgb, z)
  h = rgb.astype(float)
  high = h.max(-1)
  neutral = obs.surface & (high - h.min(-1) < 0.25 * high + 8)
  dark = neutral & (high < 149)
  light = neutral & (high >= 149) & (high - h.min(-1) < 0.16 * high + 6)
  if dark.sum() < 40 or light.sum() < 40:
    raise Reject("clean marker")
  label = np.zeros(obs.surface.shape, "u1")
  label[dark] = 1
  label[light] = 2
  label[obs.orange] = 3
  return label, obs.surface
