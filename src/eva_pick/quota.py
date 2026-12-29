"""Post-hoc diagnostic for a saturated wrist. Does not change frozen results.

Use the same first-view pipeline, actor, probe and final placement checks.
Only clean lower camera frames are considered here. Both arms of the
comparison stop on the first failed check. This module is simulation only.
"""

from dataclasses import replace

import cv2
import numpy as np

from . import OUT
from .control import Command, Inputs, execute, jacobian, tip
from .dataset import load, read, save, table
from .deploy import policy
from .episode import digest
from .mono_bench import ROOT
from .monochrome import (
  VERIFY,
  MonoBench,
  bind,
  bottom_plan,
  evaluate,
  initial,
  prepare,
  regions,
  score,
  tray,
  verify,
)
from .sketch import refine
from .vision import Reject, rot
from .world import STATION, snap

TITLES = {"axis_box": "逐轴限幅 + ACT", "axis_carry": "逐轴限幅 + 在手补偿"}
MODES = {"axis_box": "box", "axis_carry": "carried"}
LIMIT = np.deg2rad(2.5)


def by_axis(q, ctx, t, encoder):
  """Same single damped step as refine, intersected with the per-axis box."""
  if t == 7:
    return q
  target = ctx.spec(t)
  p = tip(q)
  rot = target[:3, :3] @ p[:3, :3].T
  angular = (
    np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]])
    * 0.5
  )
  error = np.r_[target[:3, 3] - p[:3, 3], 0.08 * angular]
  if np.linalg.norm(error) <= 0.00015:
    return q
  J = jacobian(q)
  J[3:] *= 0.08
  adjustment = 0.96 * np.linalg.solve(J.T @ J + np.eye(6) * 0.008**2, J.T @ error)
  return q + np.clip(adjustment, -LIMIT, LIMIT)


def compensate(ctx, acquired):
  """Rotate the measured grasp residual into the destination frame."""
  planned = ctx.grasp.pose
  angle = np.rad2deg(np.arctan2(acquired[1, 0], acquired[0, 0])) + 90
  yaw = (angle - planned[2] + 180) % 360 - 180
  offset = acquired[:2, 3] * 1000 - planned[:2]
  if np.linalg.norm(offset) > 8.0 or abs(yaw) > 12.0:
    raise Reject("reader_pose")
  if np.linalg.norm(offset) < 0.55 and abs(yaw) < 0.5:
    return ctx
  dest = ctx.finish.copy()
  dest[:2] += rot(ctx.target[2] - ctx.obs.yaw) @ offset
  dest[2] += yaw
  return replace(ctx, finish=dest)


def run(lab, c, feed, mode, *, first=None, tag=None, browser=False):
  source, target = feed
  b = lab.reset(c, True)
  actor = policy("mix", tag=tag)
  actor.filter_fn = {"scale": refine, "box": by_axis, "carried": by_axis}[mode]
  info = initial(c, mode, source, target)
  audit = dict(steps=[], first_contact=None)
  result = dict(
    info=info,
    actions=[],
    raw=[],
    calls=[],
    packets=[],
    times=[],
    guide=dict(image=target, match=None),
  )
  order = [0, 1]
  ids = []
  max_change = 0.0
  try:
    objects, goals, mapping = bind(source, target)
    ids_goal = mapping["order"]
    info.update(delta0=mapping["delta"][0], delta1=mapping["delta"][1], carry_deg=0.0)
    result["guide"]["match"] = mapping
    plans = [
      prepare(o, goals[ids_goal[i]], mapping["delta"][i]) for i, o in enumerate(objects)
    ]
    if first is None:
      first = int(np.argmax([np.min(g.margins) for _, g, _, _ in plans]))
    info["first"] = first
    order = [first, 1 - first]
    for part, k in enumerate(order):
      if part == 0:
        frame = source
        o, g, response, goal = plans[k]
      else:
        frame = snap(b, lab.r, "pick", True, shot=3)
        remaining = regions(*frame)
        if len(remaining) != 1:
          raise Reject("missing")
        scores = score(remaining[0], goals)
        turn, match = scores[ids_goal[k]]
        if match < 0.84 or match - scores[1 - ids_goal[k]][1] < 0.012:
          raise Reject("unmatched")
        o, g, response, goal = prepare(remaining[0], goals[ids_goal[k]], turn)
      packet = dict(
        rgb=frame[0],
        depth=frame[1],
        obs=o,
        grasp=g,
        scoremap=response,
        start=float(b.d.time),
        color=k,
        target=None,
        read=None,
      )
      result["packets"].append(packet)
      info["seen"] += 1
      info["planned"] += 1
      context = Inputs.start(o, g, Command(c.pitch[part], "desk", goal))
      for t in range(8):
        enc = b.d.qpos[:6].copy()
        q, valve, raw = actor.next(context, t, enc)
        result["actions"].append(np.r_[q, valve])
        result["raw"].append(raw.copy())
        result["calls"].append((8 * part + t, actor.predictions[-1][1].copy()))
        result["times"].append(float(b.d.time))
        delta = np.rad2deg(abs(q - raw)).max()
        assert delta <= 2.500001
        max_change = max(max_change, float(delta))
        stage = dict(
          t=float(b.d.time),
          joint_deg=np.rad2deg(q).tolist(),
          proposal_deg=np.rad2deg(raw).tolist(),
          on=valve,
        )
        audit["steps"].append(stage)
        if t == 1 and not part:
          fk = tip(q)
          e = (fk[:3, 3] - context.spec(t)[:3, 3]) * 1000
          audit["first_contact"] = dict(
            offset_mm=e.tolist(),
            xy_mm=float(np.linalg.norm(e[:2])),
            tilt_deg=float(np.rad2deg(np.arccos(np.clip(-fk[2, 2], -1.0, 1.0)))),
          )
        execute(b, q, t, valve, context)
        if t == 1:
          acquired = tip(b.d.qpos[:6])
          info["picked"] += int(b.holding)
        if t == 2 and (not b.holding or b.supported):
          raise Reject("proof")
        if t == 2:
          info["lifted"] += 1
        if t == 5:
          info["vented"] += int(not b.holding)
        if t == 3:
          now = b.d.qpos[:6].copy()
          if np.linalg.norm(tip(now)[:3, 3] - STATION) > 0.017:
            raise Reject("reader_pose")
          im, z = snap(
            b, lab.r, "reader" + str(int(c.pitch[part] > 0)), True, shot=4 + part
          )
          expected, depth = bottom_plan(o, c.pitch[part], acquired, now)
          iou, observed = verify(expected, depth, z)
          info["read"] += 1
          info["checked"] += 1
          info["check" + str(part)] = iou
          packet.update(
            read=im, mask_expected=expected, mask_seen=observed, similarity=iou
          )
          b.event("scan_result", value=iou)
          stage["bottom_iou"] = iou
          if iou < VERIFY:
            raise Reject("bottom_shape")
          context = context.reveal(0, im)
          packet["target"] = context.target
          if mode == "carried":
            update = compensate(context, acquired)
            stage["carried_delta"] = (update.finish - context.finish).tolist()
            info["carry_deg"] = max(info["carry_deg"], abs(stage["carried_delta"][2]))
            context = update
      ids.append(int(b.chosen))
      info["completed"] += 1
      if part == 0:
        j = 6 + 7 * ids[0]
        settled = b.d.qpos[j : j + 2].copy()
      post = snap(b, lab.r, "place", True, shot=7 + part)
      packet["post"] = post[0]
      obs = regions(*post, view="place")
      info["vision_verify"] += int(len(obs) == part + 1)
    result["final"] = evaluate(b, c, info, order, ids, settled, obs, goals)
  except Reject as exc:
    info.update(state=str(exc), success=0)
  if b.broken:
    b.command = b.d.qpos[:6].copy()
    b.hold(0.32, "fault")
  if browser:
    if not result["packets"]:
      result["packets"].append(dict(rgb=source[0], depth=source[1], color=0))
    if b.records[-1][0] != b.steps:
      b.capture()
    n = len(result["actions"])
    result.update(order=order, events=b.events)
    info.update(
      method={"box": "axis_box", "carried": "axis_carry", "scale": "mono"}[mode],
      n=n,
      physical_calls=n,
      learned_steps=n,
      max_refine=float(max_change),
      where=-1 if info["success"] else max(-1, n - 1),
      seconds=float(b.d.time),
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
    return result
  assert not b.d.warning.number.sum()
  first_load = [np.max(v[6]) for v in b.records if v[0] * b.dt < 3.2]
  return dict(
    seed=c.seed,
    mode=mode,
    feed=digest(*source, target),
    state=info["state"],
    success=info["success"],
    count=len(audit["steps"]),
    peak=float(b.peak_load.max()),
    rating=float(b.seal.newtons),
    sample_peak_3s=float(max(first_load, default=0.0)),
    angular_cap=max_change,
    error_mm=info["placement_mm"],
    angle=info["angle_deg"],
    final_iou=info["final_overlap"],
    first_error_mm=(audit["first_contact"] or {}).get("xy_mm"),
    carry_deg=info.get("carry_deg", 0.0),
  ), audit


def main():
  cv2.setNumThreads(1)
  out = OUT / "quota"
  rows = []
  focus = {}
  for case in load(ROOT / "scenes.json"):
    query = case["request"]
    sid = query["seed"]
    baseline = read(ROOT / "records" / f"{sid}.csv")[0]
    c = tray(**query)
    with MonoBench() as lab:
      feed = lab.observe(c)
      for mode in ("scale", "box", "carried"):
        item, details = run(lab, c, feed, mode)
        assert item["feed"] == baseline["feed"]
        if mode == "scale":
          assert item["state"] == baseline["state"], (sid, item, baseline["state"])
        if sid == 9723001:
          focus[mode] = dict(**item, **details)
        rows.append(item)
    print(sid, [r["state"] for r in rows[-3:]], flush=True)
  save(
    out / "diagnostic_full.json",
    dict(
      case=9723001,
      scope="Post-hoc correction check on the same 48 clean-camera scenes. Separate from the frozen test totals.",
      focus=focus,
      counts={
        key: sum(x["success"] for x in rows if x["mode"] == key)
        for key in ("scale", "box", "carried")
      },
    ),
  )
  table(out / "comparison_full.csv", rows)


if __name__ == "__main__":
  main()
