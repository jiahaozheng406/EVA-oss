"""Motion gating independent of marker illumination, evaluated in simulation only."""

import numpy as np

from .episode import Bench, digest
from .photometry import BRANCH, NAMES, process, slab
from .photometry import run as first_frame
from .policy import actor
from .vision import FOCAL, Reject, observe
from .world import snap

TITLES = {**NAMES, "rescue": "ACT · 视觉复核", "rescue_rule": "几何 · 视觉复核"}
BASE = {**BRANCH, "rescue": "act_fk", "rescue_rule": "geometry"}


class SensingBench(Bench):
  # Continue the existing MjData after observing motion. Never reset the
  # object to the original pose at the handoff to the shared task runner.
  _ready = None

  def reset(self, c, record=False):
    if self._ready is c:
      self._ready = None
      if self.b.record != record:
        raise ValueError("Recording state changed")
      return self.b
    return super().reset(c, record)

  def continue_run(self, c, control, frame, record):
    self._ready = c
    try:
      return super().run(c, control, frame, record=record)
    finally:
      self._ready = None


def flow(first, probe):
  a, b = [slab(f[1]) for f in (first, probe)]
  pitch = np.median(first[1][a]) * 0.1 / FOCAL
  center = np.linalg.norm(np.argwhere(a).mean(0) - np.argwhere(b).mean(0)) * pitch
  overlap = np.count_nonzero(a & b) / max(np.count_nonzero(a | b), 1)
  return float(center), float(overlap)


def restore(frame):
  """Use standard RGB when it passes the original circular-marker tests."""
  for key in ("rgb", "adaptive", "net"):
    pixels = frame if key == "rgb" else process(frame, key)
    try:
      observe(*pixels)
      return key, pixels
    except Reject as e:
      if str(e) not in ("marker", "heading"):
        break
  return "unresolved", frame


def run(bench, scenario, method, feed=None, *, record=False, seed=31):
  if method in BRANCH:
    return first_frame(bench, scenario, method, feed, record=record, seed=seed)
  if method not in ("rescue", "rescue_rule"):
    raise ValueError(method)
  b = bench.reset(scenario, record)
  if feed is None:
    feed = snap(b, bench.r, "pick", True)
  actual = feed
  b.hold(0.056, "watch")
  probe = snap(b, bench.r, "pick", True, shot=1)
  try:
    diff, overlap = flow(feed, probe)
  except Reject:
    diff, overlap = None, 0.0
  delayed = diff is None or diff > 0.55 or overlap < 0.975
  if delayed:
    b.hold(0.19, "watch")
    actual = snap(b, bench.r, "pick", True, shot=2)
    b.event("relocalize", observed_mm=diff)
  source, normalized = restore(actual)
  control = actor("active" if method == "rescue" else "rule_active", seed)
  control.watch = False
  control.name = method
  data = bench.continue_run(scenario, control, normalized, record)
  if delayed:
    data["initial"] = feed[0]
  if source in ("net", "adaptive"):
    data["classified"] = normalized[0]
  data["rgb"] = actual[0]
  r = data["info"]
  r.update(
    network_input=r["feed"],
    feed=digest(*feed),
    active_feed=digest(*actual),
    watched=1,
    flow_mm=diff,
    delayed=int(delayed),
    vision_source=source,
  )
  return data
