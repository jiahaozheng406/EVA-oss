"""Shape-only matching and in-hand verification, on one physical simulation.

The color of both loose pieces is deliberately identical. The geometry in a scene
is only used to render images, simulate dynamics and score outcomes. The policy
does not know which body it picked, the drawing, or the rotation specification.
"""

from dataclasses import replace
from time import perf_counter

import cv2
import numpy as np

from .control import Command, Inputs, execute, tip
from .deploy import policy
from .episode import digest
from .grip import propose
from .pair import measure
from .sketch import DrawingBench, align, refine, signature
from .sketch_scene import arrange
from .stencil import MIN_OVERLAP, template_regions
from .vision import FOCAL, MID, Observation, Reject
from .world import CX, CY, EDGE, EYE, STATION, TABLE, snap

TITLES = {
  "mono": "同色配对 + ACT 双视角",
  "mono_once": "仅一次在手核验",
  "mono_color": "原双色配对 + ACT",
  "mono_act": "同色轮廓 + ACT",
  "mono_rule": "同色轮廓 + 逆解",
  "mono_wrist": "同色轮廓 + 仅 J6 学习",
  "mono_bc": "同色轮廓 + 单步克隆",
  "mono_no_check": "同色 ACT · 跳过在手核验",
}
ACTOR = {
  k: {"mono_rule": "rule_active", "mono_wrist": "wrist", "mono_bc": "mix_bc"}.get(
    k, "mix"
  )
  for k in TITLES
}
VERIFY = 0.84
RESOLUTION = 192
U, V = np.meshgrid(np.arange(RESOLUTION) * 2, np.arange(RESOLUTION) * 2)
RAYS = np.column_stack((U.ravel(), V.ravel()))


def tray(**request):
  pair = arrange(**request)
  return replace(pair, items=tuple(replace(c, paint=0, code=0) for c in pair.items))


def regions(rgb, z, view="pick"):
  """Use depth for instance separation. RGB identifies non-sealing patches only."""
  m = (z > 4540) & (z < 5470)
  reds, greens, blues = np.moveaxis(rgb.astype("f4"), -1, 0)
  stripe = (reds > blues + 40) & (greens > blues + 24) & (reds > greens - 3)
  n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype("u1"))
  out = []
  for j in range(1, n):
    if stats[j, -1] < 2600:
      continue
    m = lab == j
    d = float(np.median(z[m])) * 0.1
    mask = m & (np.abs(z * 0.1 - d) < 2.2)
    y, x = np.nonzero(mask)
    if (
      len(y) < 2600
      or min(x) == 0
      or min(y) == 0
      or max(x) == EDGE - 1
      or max(y) == EDGE - 1
    ):
      raise Reject("extent")
    origin = np.array([x.mean(), y.mean()])
    pitch = d / FOCAL
    center = np.array([CX, (-1 if view == "pick" else 1) * CY]) * 1000 + (
      origin - MID
    ) * [pitch, -pitch]
    porous = cv2.morphologyEx(
      (mask & stripe).astype("u1"), cv2.MORPH_CLOSE, np.ones((3, 3), "u1")
    ).astype(bool)
    distance = cv2.distanceTransform(
      (mask & ~porous).astype("u1"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )
    out.append(
      Observation(
        center,
        0.0,
        EYE * 1000 - d,
        origin,
        pitch,
        mask,
        porous,
        distance,
        rgb,
        np.zeros(2),
      )
    )
  return sorted(out, key=lambda x: x.center[0])


def score(obs, goals):
  sig = signature(obs.surface, obs.mass_center_px, obs.pitch_mm)
  return [align(sig, signature(g["mask"], g["center"], g["pitch"])) for g in goals]


def bind(source, target):
  observations = regions(*source)
  if len(observations) != 2:
    raise Reject("missing")
  goals = template_regions(target)
  scores = np.asarray([score(ob, goals) for ob in observations])
  matrix = scores[:, :, 1]
  margin = float(np.trace(matrix) - np.trace(matrix[:, ::-1]))
  ids = (0, 1) if margin > 0 else (1, 0)
  if abs(margin) < 0.026 or min(matrix[i, k] for i, k in enumerate(ids)) < 0.84:
    raise Reject("unmatched")
  rotations = [float(scores[i, k, 0]) for i, k in enumerate(ids)]
  mapping = dict(
    centers=[g["center"] for g in goals],
    order=ids,
    overlap=matrix,
    delta=rotations,
    margin=abs(margin),
  )
  return observations, goals, mapping


def prepare(obs, goal, delta):
  # The measured transform is split across both ends of the move, keeping
  # the head near the angular range of the sparse-keyframe demonstration set.
  ob = replace(obs, yaw=-0.5 * delta)
  grasp, response = propose(ob)
  destination = tuple(map(float, (*goal["position"], delta * 0.5)))
  return ob, grasp, response, destination


def bottom_plan(obs, sign, acquired, enc):
  """Project the camera footprint to the predicted underside in the wrist frame.

  Height is the top-camera measurement minus table height. Both poses are
  forward kinematics of sensed joints. Pinhole rays use known rig calibration.
  """
  fk = tip(enc)
  eye = np.array([STATION[0], sign * 0.034, 0.014])
  front = np.asarray(STATION) - eye
  front /= np.linalg.norm(front)
  right = np.cross(front, [0.0, 1.0, 0.0])
  right /= np.linalg.norm(right)
  up = np.cross(right, front)
  u, v = ((RAYS - MID) / (0.5 * EDGE / np.tan(np.deg2rad(40.0)))).T
  rays = front + np.outer(u, right) - np.outer(v, up)
  norm = fk[:3, 2]
  level = fk[:3, 3] + norm * (obs.top * 0.001 - TABLE)
  depth = ((level - eye) @ norm) / (rays @ norm)
  if not np.isfinite(depth).all() or np.any(depth <= 0):
    raise Reject("reader_pose")
  local = (eye + rays * depth[:, None] - fk[:3, 3]) @ fk[:3, :2]
  pick = (acquired[:2, 3] + local @ acquired[:2, :2].T) * 1000
  uv = obs.project(pick).reshape(RESOLUTION, RESOLUTION, 2).astype("f4")
  expected = cv2.remap(obs.surface.astype("u1"), uv, None, cv2.INTER_NEAREST).astype(
    bool
  )
  return expected, depth.reshape(expected.shape)


def verify(expected, predicted_depth, depth):
  seen = np.abs(depth[::2, ::2] * 0.0001 - predicted_depth) < 0.0035
  overlap = float((expected & seen).sum() / max(1, (expected | seen).sum()))
  return overlap, seen


def compare_masks(objects, goals):
  """Evaluate the final two outlines independently, in a common metric frame."""
  if len(objects) != 2:
    raise Reject("coverage")
  out = []
  for ob, g in zip(objects, goals):
    s = ob.pitch_mm / g["pitch"]
    transform = np.array([[s, 0, MID * (1 - s)], [0, s, MID * (1 - s)]])
    ref = g["mask"].astype("f4")
    actual = cv2.warpAffine(ob.surface.astype("f4"), transform, (EDGE, EDGE))
    out.append(float(np.minimum(ref, actual).sum() / np.maximum(ref, actual).sum()))
  return min(out)


def initial(c, method, source, target):
  return dict(
    seed=c.seed,
    kind="sketch0+sketch1",
    task="pair",
    scale=c.items[0].scale,
    noise=c.noise,
    method=method,
    feed=digest(*source, target),
    source_feed=digest(*source),
    goal_feed=digest(target),
    state="unknown",
    where=-1,
    first=0,
    route=None,
    completed=0,
    n=0,
    learned_steps=0,
    physical_calls=0,
    seen=0,
    planned=0,
    picked=0,
    lifted=0,
    read=0,
    vented=0,
    landed=0,
    success=0,
    vision_verify=0,
    delayed=0,
    calibrated=0,
    policy_ms=0.0,
    vetoes=0,
    placement_mm=None,
    angle_deg=None,
    first_shift_mm=None,
    read_0=None,
    read_1=None,
    goal_ok=0,
    goal_error=None,
    goal_margin=None,
    final_overlap=None,
    delta0=None,
    delta1=None,
    max_refine=0.0,
    check0=None,
    check1=None,
    initial_check=None,
    checked=0,
    extra_views=0,
    mapping_ms=None,
    wrong=0,
  )


def evaluate(b, c, r, order, indices, start, observed, targets):
  first = indices[0]
  r["first_shift_mm"] = float(
    np.linalg.norm(b.d.qpos[6 + 7 * first : 8 + 7 * first] - start) * 1000
  )
  truth = sorted(range(2), key=lambda k: c.items[k].x)
  r["wrong"] = int(indices != [truth[k] for k in order])
  results = [measure(b, k) for k in indices]
  r.update(
    landed=sum(int(x["stable"]) for x in results),
    placement_mm=max(x["placement_mm"] for x in results),
    angle_deg=max(x["angle_deg"] for x in results),
  )
  if r["wrong"]:
    raise Reject("wrong_object")
  if r["landed"] != 2 or b.holding or b.bad_contacts or b.broken:
    raise Reject("unstable")
  if r["first_shift_mm"] > 1.0:
    raise Reject("disturbed")
  if r["placement_mm"] > 6.0:
    raise Reject("position")
  if r["angle_deg"] > 5.0:
    raise Reject("heading")
  r["final_overlap"] = compare_masks(observed, targets)
  if r["final_overlap"] < MIN_OVERLAP:
    raise Reject("coverage")
  r.update(state="ok", success=1)
  return results


class MonoBench(DrawingBench):
  def run(
    self,
    c,
    method,
    feed=None,
    record=False,
    *,
    first=None,
    missing=False,
    occlusion=False,
    tag=None,
    seed=31,
  ):
    if method not in TITLES or first not in (0, 1, None):
      raise ValueError("Unknown monochrome controller")
    if feed is None:
      feed = self.observe(c, missing)
    source, target = feed
    if method == "mono_color":
      d = super().run(c, "dial_trim", (source, target), record, missing, tag, seed)
      d["info"].update(
        method=method,
        check0=None,
        check1=None,
        initial_check=None,
        extra_views=0,
        checked=0,
      )
      return d
    b = self.reset(c, record)
    net = policy(
      ACTOR[method], seed=seed, tag=tag or ("r2" if method == "mono_wrist" else None)
    )
    if method in ("mono", "mono_no_check", "mono_once"):
      net.filter_fn = refine
    start = perf_counter()
    info = initial(c, method, source, target)
    d = dict(
      info=info,
      packets=[],
      actions=[],
      raw=[],
      calls=[],
      fields=[],
      encoder=[],
      times=[],
      guide=dict(image=target, match=None),
    )
    indices = []
    order = [0, 1]
    locations = []
    stage = -1
    try:
      obs, goals, mapping = bind(source, target)
      d["guide"]["match"] = mapping
      mapped = mapping["order"]
      rotations = mapping["delta"]
      info.update(
        goal_margin=mapping["margin"], delta0=rotations[0], delta1=rotations[1]
      )
      proposals = [
        prepare(o, goals[mapped[k]], rotations[k]) for k, o in enumerate(obs)
      ]
      if first is None:
        first = int(np.argmax([np.min(g.margins) for _, g, _, _ in proposals]))
      order = [first, 1 - first]
      info.update(first=first, mapping_ms=(perf_counter() - start) * 1e3)
      for j, k in enumerate(order):
        stage = 8 * j
        if not j:
          frame = source
          ob, g, quality, goal = proposals[k]
        else:
          frame = snap(b, self.r, "pick", True, shot=3)
          left = regions(*frame)
          if len(left) != 1:
            raise Reject("missing")
          scores = score(left[0], goals)
          turn, sim = scores[mapped[k]]
          if sim < 0.84 or sim - scores[1 - mapped[k]][1] < 0.012:
            raise Reject("unmatched")
          ob, g, quality, goal = prepare(left[0], goals[mapped[k]], turn)
        info["seen"] += 1
        info["planned"] += 1
        info["vetoes"] += quality["veto"]
        locations.append(goal)
        packet = dict(
          rgb=frame[0],
          depth=frame[1],
          obs=ob,
          grasp=g,
          scoremap=quality,
          start=float(b.d.time),
          color=k,
          target=None,
          read=None,
        )
        d["packets"].append(packet)
        ctx = Inputs.start(ob, g, Command(c.pitch[j], "desk", goal))
        for t in range(8):
          stage = j * 8 + t
          enc = b.d.qpos[:6].copy()
          tic = perf_counter()
          q, gate, raw = net.next(ctx, t, enc)
          info["policy_ms"] += (perf_counter() - tic) * 1.0e3
          info["n"] += 1
          d["actions"].append(np.r_[q, gate])
          d["raw"].append(raw)
          d["encoder"].append(enc)
          d["fields"].append(ctx.fields())
          d["times"].append(float(b.d.time))
          if method in ("mono", "mono_no_check", "mono_once"):
            info["max_refine"] = max(
              info["max_refine"], float(np.rad2deg(abs(q - raw).max()))
            )
          if hasattr(net, "predictions"):
            info["learned_steps"] += 1
            info["physical_calls"] += 1
            d["calls"].append((stage, net.predictions[-1][1].copy()))
          execute(b, q, t, gate, ctx)
          if t == 1:
            acquired = tip(b.d.qpos[:6])
            info["picked"] += int(b.holding)
          if t == 2:
            if not b.holding or b.supported:
              raise Reject("proof")
            info["lifted"] += 1
          if t == 3:
            current = b.d.qpos[:6].copy()
            port = "reader" + str(int(c.pitch[j] > 0))
            im, depth = snap(b, self.r, port, True, shot=4 + j)
            if occlusion and not j:
              # A real missing-depth value, applied only to the reader sensor.
              depth = depth.copy()
              depth[:, EDGE // 2 :] = 0
            packet.update(
              read=im, reader_depth=depth, acquired=acquired, read_enc=current
            )
            if np.linalg.norm(tip(current)[:3, 3] - STATION) > 0.017:
              raise Reject("reader_pose")
            expected, Z = bottom_plan(ob, c.pitch[j], acquired, current)
            ratio, seen = verify(expected, Z, depth)
            packet.update(mask_expected=expected, mask_seen=seen, similarity=ratio)
            if not j:
              info["initial_check"] = ratio
            if ratio < VERIFY and method not in ("mono_once", "mono_no_check"):
              # A second fixed viewpoint. The arm is torque-controlled
              # throughout the wait and the object remains suspended.
              packet.update(
                primary=im,
                primary_depth=depth,
                primary_expected=expected,
                primary_seen=seen,
                primary_ratio=ratio,
                primary_encoder=current,
              )
              b.event("check_again", value=ratio)
              b.hold(0.08, "review")
              if not b.holding or b.broken or b.bad_contacts:
                raise Reject("proof")
              other = -c.pitch[j]
              current = b.d.qpos[:6].copy()
              im, depth = snap(
                b, self.r, "reader" + str(int(other > 0)), True, shot=12 + j
              )
              if occlusion == "both" and not j:
                depth = depth.copy()
                depth[:, EDGE // 2 :] = 0
              expected, Z = bottom_plan(ob, other, acquired, current)
              ratio, seen = verify(expected, Z, depth)
              packet.update(
                read=im,
                reader_depth=depth,
                read_enc=current,
                mask_expected=expected,
                mask_seen=seen,
                similarity=ratio,
              )
              info["extra_views"] += 1
            info[f"check{j}"] = ratio
            info["read"] += 1
            b.event("scan_result", value=ratio)
            if method != "mono_no_check":
              info["checked"] += 1
              if ratio < VERIFY:
                raise Reject("bottom_shape")
            # Route is just a phase flag. Only the image-derived pose reaches
            # the policy, not an item ID or the expected underside color.
            ctx = ctx.reveal(0, im)
            packet["target"] = ctx.target
          if t == 5:
            info["vented"] += int(not b.holding)
        indices.append(int(b.chosen))
        info["completed"] += 1
        if not j:
          i = 6 + 7 * indices[0]
          settled = b.d.qpos[i : i + 2].copy()
        post = snap(b, self.r, "place", True, shot=7 + j)
        packet.update(post=post[0], post_depth=post[1])
        output = regions(*post, view="place")
        if len(output) == j + 1:
          info["vision_verify"] += 1
      d["final"] = evaluate(b, c, info, order, indices, settled, output, goals)
    except Reject as exc:
      info.update(state=str(exc), where=stage)
      if b.broken:
        b.command = b.d.qpos[:6].copy()
        b.hold(0.32, "fault")
    # Below this point the physical state is used for logging only.
    if not d["packets"]:
      d["packets"].append(dict(rgb=source[0], depth=source[1], color=0))
    truth = sorted(range(2), key=lambda k: c.items[k].x)
    if len(locations) == 2:
      error = max(
        float(np.linalg.norm(np.array(c.slots[truth[k]][:2]) - q[:2]))
        for k, q in zip(order, locations)
      )
      info.update(goal_error=error, goal_ok=int(error <= 6))
    for j, idx in enumerate(indices):
      info[f"read_{j}"] = truth.index(idx)
    if record and b.records[-1][0] != b.steps:
      b.capture()
    info.update(
      seconds=float(b.d.time),
      physics_and_vision_ms=(perf_counter() - start) * 1000,
      min_limit=float(np.rad2deg(b.min_limit)),
      warnings=int(b.d.warning.number.sum()),
      saturation=int(b.saturated),
      collisions=len(b.bad_contacts),
      slip_mm=b.slip * 1000,
      normal_peak=b.touch_peak,
      penetration_mm=b.penetration_mm,
      load_n=float(b.peak_load.max()),
      rating_n=float(b.seal.newtons),
      energy_j=b.energy,
      travel_deg=float(np.rad2deg(b.delta_q.sum())),
      **{f"j{i + 1}_range": float(x) for i, x in enumerate(np.rad2deg(b.jhi - b.jlo))},
    )
    d.update(events=b.events, order=order)
    return d
