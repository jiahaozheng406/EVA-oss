"""Image-conditioned reorientation of new two-piece puzzles.

The control input is two RGB-D silhouettes, a binary target projection and
the requested retrieval order. The simulator's shape program and answer
angles are never passed to register_pair() or the ACT observation packet.
"""

from dataclasses import replace
from time import perf_counter

import cv2
import numpy as np

from .bare import detect
from .control import jacobian, tip
from .deploy import policy
from .episode import digest
from .grip import propose
from .learned_grip import Proposal
from .pair import PairBench
from .stencil import MIN_OVERLAP, StencilBench, overlap_after, template_regions
from .vision import Reject, choose
from .world import snap

TITLES = {
  "dial_trim": "转角分配 + ACT 末端修正",
  "dial": "转角分配 + 吸点网络 + ACT",
  "dial_fixed": "直接转向 + 吸点网络 + ACT",
  "dial_center": "转角分配 + 质心直吸 + ACT",
  "dial_mask": "转角分配 + 几何选点 + ACT",
  "dial_rule": "转角分配 + 吸点网络 + 逆解",
  "dial_bc": "转角分配 + 吸点网络 + 单步克隆",
  "dial_single": "转角分配 + 吸点网络 + 单件 ACT",
  "dial_wrist": "转角分配 + 仅 J6 学习",
}
ACTOR = {
  k: {
    "dial_rule": "rule_active",
    "dial_bc": "mix_bc",
    "dial_single": "active",
    "dial_wrist": "wrist",
  }.get(k, "mix")
  for k in TITLES
}
OPTIONS = (*TITLES, "outline")
# Radii are metric. Area weights avoid overweighting the dense central rings.
RADIUS = np.arange(0.5, 106.0, 1.0).astype("f4")
TURNS = np.arange(720) * 0.5
ANGLE = np.deg2rad(TURNS).astype("f4")
UNIT = np.stack((np.cos(ANGLE), -np.sin(ANGLE)), axis=1)
STEP = UNIT[:, None, :] * RADIUS[None, :, None]


def signature(mask, center, pitch):
  uv = (center + STEP / pitch).astype("f4")
  f = cv2.remap(
    mask.astype("f4"), uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
  )
  return np.fft.rfft(f * np.sqrt(RADIUS)[None, :], axis=0), np.sum(
    f * RADIUS[None, :], dtype=float
  )


def align(first, second):
  f, a = first
  g, b = second
  dot = np.fft.irfft((f.conj() * g).sum(1), n=len(TURNS))
  iou = dot / np.maximum(a + b - dot, 1e-6)
  angles = (TURNS + 180) % 360 - 180
  # For true rotational symmetries prefer the nearby, low-travel solution.
  feasible = np.abs(angles) <= 115.0
  quality = np.where(feasible, iou, -1.0)
  top = quality.max()
  j = int(np.argmin(np.where(quality >= top - 0.00025, np.abs(angles), np.inf)))
  if quality[j] < top - 1e-6:
    j = int(np.argmax(quality)) if abs(angles[j] - angles[quality.argmax()]) < 10 else j
  low, mid, high = iou[j - 1], iou[j], iou[(j + 1) % len(iou)]
  curv = low + high - 2 * mid
  diff = 0.0 if curv >= -1e-9 else float(np.clip((low - high) / curv * 0.5, -0.5, 0.5))
  return float(angles[j] + diff * 0.5), float(mid)


def register_pair(rgb, depth, target, direct=False):
  objects = detect(rgb, depth)
  if set(objects) != {0, 1}:
    raise Reject("missing")
  g = template_regions(target)
  src = [objects[k].obs for k in (0, 1)]
  left = [signature(x.surface, x.mass_center_px, x.pitch_mm) for x in src]
  right = [signature(t["mask"], t["center"], t["pitch"]) for t in g]
  values = np.asarray([[align(a, b) for b in right] for a in left])
  sim = values[:, :, 1]
  main = float(np.trace(sim))
  rev = float(np.trace(sim[:, ::-1]))
  order = (0, 1) if main > rev else (1, 0)
  if abs(main - rev) < 0.026 or min(sim[i, j] for i, j in enumerate(order)) < 0.84:
    raise Reject("unmatched")
  delta = [float(values[i, j, 0]) for i, j in enumerate(order)]
  # An unmarked piece has no supplied "zero". Of the equivalent pairs
  # (a,a+delta), (-delta/2,delta/2) minimizes their maximum absolute value.
  # The same offset is physically transported in either coordinate system.
  alpha = [float(m.yaw) if direct else -d * 0.5 for m, d in zip(src, delta)]
  slots = [
    (*map(float, g[j]["position"]), alpha[i] + delta[i]) for i, j in enumerate(order)
  ]
  return dict(
    slots=tuple(slots),
    overlap=sim.tolist(),
    order=order,
    margin=abs(main - rev),
    delta=delta,
    reference=alpha,
    centers=[x["center"].tolist() for x in g],
  )


def refine(q, ctx, t, encoder):
  """One bounded damped update, never an iterative or global IK solve.

  FK is evaluated at the *model proposal*, not the observed object pose.
  Do not align the home posture or change the learned vacuum command.
  """
  if t == 7:
    return q
  predicted = tip(q)
  goal = ctx.spec(t)
  rel = goal[:3, :3] @ predicted[:3, :3].T
  w = (
    np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]])
    * 0.5
  )
  # 80 mm characteristic radius. Ignore small residuals within 0.15 mm.
  desired = np.r_[goal[:3, 3] - predicted[:3, 3], 0.08 * w]
  if np.linalg.norm(desired) <= 0.00015:
    return q
  J = jacobian(q)
  J[3:] *= 0.08
  delta = np.linalg.solve(J.T @ J + np.eye(6) * 0.008**2, J.T @ desired)
  scale = min(0.96, np.deg2rad(2.5) / max(abs(delta).max(), 1e-9))
  return q + scale * delta


def basis(observations, refs):
  return {
    key: replace(det, obs=replace(det.obs, yaw=refs[key]))
    for key, det in observations.items()
  }


def preflight(source, mapping, method):
  # If a piece cannot seal, do not disturb the other one first. The centroid
  # ablation deliberately has no such coverage test.
  if method == "dial_center":
    return
  for det in basis(detect(*source), mapping["reference"]).values():
    if method == "dial_mask":
      choose(det.obs)
    else:
      propose(det.obs)


class DrawingBench(StencilBench):
  def run(self, c, method, feed=None, record=False, missing=False, tag=None, seed=31):
    if method == "outline":
      return super().run(c, method, feed, record, missing, tag)
    if method not in TITLES:
      raise ValueError("Unknown free-form policy")
    source, target = feed if feed is not None else self.observe(c, missing)
    ctl = policy(
      ACTOR[method], seed=seed, tag=tag or ("r2" if method == "dial_wrist" else None)
    )
    # Keep the same visible camera, trigger time and calibration for all
    # comparisons. This suite has no simulated camera displacement.
    ctl.calibrate = False
    if method == "dial_trim":
      ctl.filter_fn = refine
    network = method not in ("dial_mask", "dial_center")
    if network:
      p = Proposal("grasp_rule" if method == "dial_rule" else "grasp_act", True)
      p.net = ctl
    else:
      p = ctl
      p.name = "center" if method == "dial_center" else "surface"
    tic = perf_counter()
    issue = None
    match = None
    try:
      match = register_pair(*source, target, direct=method == "dial_fixed")
      slots = match["slots"]
      preflight(source, match, method)
    except Reject as err:
      issue = str(err)
      slots = ((0.0, 0.0, 0.0),) * 2
    preprocessing = (perf_counter() - tic) * 1000

    def read(*im, view="pick"):
      if issue:
        return {}
      result = detect(*im, view=view)
      return basis(result, match["reference"]) if view == "pick" else result

    self.detector = read
    try:
      d = PairBench.run(self, replace(c, slots=slots), p, source, record)
    finally:
      self.detector = detect
    r = d["info"]
    r["max_refine"] = (
      float(np.rad2deg(abs(np.asarray(d["actions"])[:, :6] - d["raw"]).max()))
      if r["n"]
      else 0.0
    )
    if issue:
      assert not r["n"]
      r.update(state=issue, where=-1)
    if network:
      d["fields"] = p.fields
      r["planned"] = len(p.decisions)
      r["vetoes"] = sum(q["veto"] for _, q in p.decisions)
      for j, packet in enumerate(d["packets"]):
        if j < len(p.decisions):
          packet["grasp"], packet["scoremap"] = p.decisions[j]
        else:
          packet.pop("grasp", None)
    r.update(
      method=method,
      feed=digest(*source, target),
      source_feed=digest(*source),
      goal_feed=digest(target),
      mapping_ms=preprocessing,
      goal_ok=0,
      goal_error=None,
      goal_margin=None,
      final_overlap=None,
      delta_error=None,
      delta0=None,
      delta1=None,
    )
    # The intended rigid transform and color binding are used for scoring
    # only, after the policy has stopped and no further action is possible.
    if match:
      goal = np.asarray(match["slots"])
      error = float(
        np.linalg.norm(np.asarray(c.slots)[:, :2] - goal[:, :2], axis=1).max()
      )
      expected = np.asarray([v.heading - v.yaw for v in c.items])
      change = np.asarray(match["delta"])
      delta_error = float(np.max(np.abs((change - expected + 90) % 180 - 90)))
      r.update(
        goal_ok=int(error <= 6.0),
        goal_error=error,
        goal_margin=match["margin"],
        delta_error=delta_error,
        delta0=change[0],
        delta1=change[1],
      )
    r["placed_before_mask"] = r["success"]
    if r["completed"] == 2:
      final = snap(self.b, self.r, "place", True, shot=8)
      d["post_check"] = final
      try:
        r["final_overlap"] = overlap_after(final, target, c.slots)
      except Reject:
        pass
      if r["success"] and (
        r["final_overlap"] is None or r["final_overlap"] < MIN_OVERLAP
      ):
        r.update(success=0, state="coverage", where=15)
    d["guide"] = dict(image=target, match=match)
    return d
