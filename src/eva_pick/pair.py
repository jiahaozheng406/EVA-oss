"""Two-item color-conditioned put-away, with visual reselection after release."""

import time
from dataclasses import replace

import mujoco as mj
import numpy as np

from .bare import detect, reader
from .control import Command, Inputs, execute, tip
from .episode import digest, separation
from .objects import PITCH
from .pair_scene import PairPlant
from .registration import calibrate
from .vision import Reject, choose
from .world import EDGE, STATION, TABLE, snap


def pick_image(rgb, z, color, detector=detect):
  found = detector(rgb, z)
  if color not in found:
    raise Reject("missing")
  det = found[color]
  return det.obs, len(found), det


def measure(b, j):
  c = b.task.items[j]
  R = b.d.xmat[b.ids[j]].reshape(3, 3)
  angle = np.rad2deg(np.arctan2(R[1, 0], R[0, 0]))
  off = 6 + 7 * j
  error = np.linalg.norm(b.d.qpos[off : off + 2] * 1000 - [c.dx, c.dy])
  heading = (
    None if c.kind == "tin" else float(abs((angle - c.heading + 90.0) % 180.0 - 90.0))
  )
  height = abs(1000 * (b.d.qpos[off + 2] - TABLE) - c.item.height)
  tilt = np.rad2deg(np.arccos(np.clip(R[2, 2], -1, 1)))
  vel = np.linalg.norm(b.d.qvel[6 + 6 * j : 9 + 6 * j]) * 1000.0
  stable = bool(
    "receiver" in b.ground[j] and height <= 2.0 and tilt < 3.0 and vel < 10.0
  )
  return dict(
    placement_mm=float(error),
    angle_deg=heading,
    height_mm=float(height),
    tilt_deg=float(tilt),
    speed=float(vel),
    stable=stable,
  )


class PairBench:
  def __init__(self, detector=detect):
    self.b = self.r = None
    self.detector = detector

  def __enter__(self):
    return self

  def close(self):
    if self.r is not None:
      self.r.close()
    self.b = self.r = None

  def __exit__(self, *args):
    self.close()

  def reset(self, c, record=False):
    if self.b is None or self.b.items != tuple(i.item for i in c.items):
      self.close()
      self.b = PairPlant(c, record)
      self.r = mj.Renderer(self.b.m, EDGE, EDGE)
    else:
      self.b.record = record
      self.b.reset(c)
    return self.b

  def photograph(self, c):
    return snap(self.reset(c), self.r, "pick", True)

  def run(self, c, policy, feed=None, record=False):
    b = self.reset(c, record)
    if feed is None:
      feed = snap(b, self.r, "pick", True)
    archive = dict(
      packets=[],
      actions=[],
      fields=[],
      encoder=[],
      states=[],
      raw=[],
      calls=[],
      times=[],
    )
    start = time.perf_counter()
    info = dict(
      seed=c.seed,
      kind="+".join(i.kind for i in c.items),
      task="pair",
      scale=c.items[0].scale,
      noise=c.noise,
      method=policy.name,
      feed=digest(*feed),
      first=c.order[0],
      seen=0,
      planned=0,
      picked=0,
      lifted=0,
      read=0,
      vented=0,
      landed=0,
      success=0,
      completed=0,
      vision_verify=0,
      state="unknown",
      where=-1,
      n=0,
      learned_steps=0,
      physical_calls=0,
      delayed=0,
      calibrated=0,
      wrong=0,
      policy_ms=0.0,
      placement_mm=None,
      angle_deg=None,
      other_shift_mm=None,
      first_shift_mm=None,
      read_0=None,
      read_1=None,
      observed_0=None,
      observed_1=None,
      move0=None,
      move1=None,
      angle0=None,
      angle1=None,
      active_0=None,
      active_1=None,
    )
    owner = []
    stage = -1
    before = b.d.qpos.copy()
    settled = None
    try:
      for j, color in enumerate(c.order):
        stage = j * 8
        if j:
          # Same simulated world. Do not reset / freeze the first object.
          shot = snap(b, self.r, "pick", True, shot=3)
        else:
          shot = feed
        packet = dict(
          rgb=shot[0],
          depth=shot[1],
          read=None,
          target=None,
          start=float(b.d.time),
          color=color,
        )
        archive["packets"].append(packet)
        obs, count, det = pick_image(*shot, color, self.detector)
        info["seen"] += 1
        info[f"observed_{j}"] = count
        if getattr(policy, "watch", False) and j == 0:
          b.hold(0.056, "watch")
          probe = snap(b, self.r, "pick", True, shot=1)
          moving = self.detector(*probe)
          if color not in moving:
            raise Reject("missing")
          new = moving[color].obs
          if (
            np.linalg.norm(new.center - obs.center) > 0.55
            or separation(new.yaw, obs.yaw) > 0.8
          ):
            b.hold(0.19, "watch")
            shot = snap(b, self.r, "pick", True, shot=2)
            obs, count, det = pick_image(*shot, color, self.detector)
            info["delayed"] = 1
            packet.update(initial=packet["rgb"], rgb=shot[0], depth=shot[1])
            b.event("relocalize")
        info[f"active_{j}"] = digest(*shot)
        g = choose(
          obs, policy.name if policy.name in ("center", "legacy") else "surface"
        )
        packet.update(obs=obs, grasp=g, round=det.round)
        info["planned"] += 1
        # No slot or label is passed before acquisition.
        ctx = Inputs.start(obs, g, Command(c.pitch[j], "desk", (0.0, 0.0, 0.0)))
        if getattr(policy, "calibrate", False):
          ctx, fit = calibrate(ctx)
          info["calibrated"] += int(fit["applied"])
          packet["calibration"] = fit
        for t in range(8):
          stage = j * 8 + t
          enc = b.d.qpos[:6].copy()
          tic = time.perf_counter()
          q, gate, raw = policy.next(ctx, t, enc)
          info["policy_ms"] += (time.perf_counter() - tic) * 1e3
          info["n"] += 1
          if hasattr(policy, "predictions"):
            info["learned_steps"] += 1
            if policy.predictions[-1][0] == t:
              info["physical_calls"] += 1
              archive["calls"].append((j * 8 + t, policy.predictions[-1][1].copy()))
          archive["actions"].append(np.r_[q, gate])
          archive["raw"].append(raw)
          archive["encoder"].append(enc)
          archive["fields"].append(ctx.fields())
          archive["times"].append(b.d.time)
          execute(b, q, t, gate, ctx)
          archive["states"].append(b.d.qpos[:6].copy())
          if t == 1:
            info["picked"] += int(b.holding)
          if t == 2:
            if not b.holding or b.supported:
              raise Reject("proof")
            info["lifted"] += 1
          if t == 3:
            fk = tip(b.d.qpos[:6])
            pitch = np.arctan2(fk[1, 2], -fk[2, 2])
            if (
              abs(pitch - PITCH * c.pitch[j]) > 0.06982
              or np.linalg.norm(fk[:3, 3] - STATION) > 0.017
            ):
              raise Reject("reader_pose")
            im = snap(b, self.r, "reader" + str(int(c.pitch[j] > 0)), shot=4 + j)
            packet["read"] = im
            seen, val = reader(im)
            info[f"read_{j}"] = seen
            info["read"] += 1
            b.event("scan_result", value=seen)
            if seen != color:
              raise Reject("misread")
            # The observed material selects the destination. No object ID,
            # true pose, camera drift, or motion label is available to ACT.
            ctx = replace(ctx, command=replace(ctx.command, user=c.slots[seen])).reveal(
              seen, im
            )
            packet.update(target=ctx.target, quality=val)
          if t == 5:
            info["vented"] += int(not b.holding)
        # Evaluation starts here. Metrics do not modify the next observation.
        owner.append(b.chosen)
        info["wrong"] += int(c.items[b.chosen].paint != color)
        info["completed"] += 1
        result = measure(b, b.chosen)
        packet["metric"] = result
        if j == 0:
          settled = b.d.qpos.copy()
          offset = 6 + 7 * (1 - b.chosen)
          info["other_shift_mm"] = float(
            np.linalg.norm(settled[offset : offset + 2] - before[offset : offset + 2])
            * 1000.0
          )
        post = snap(b, self.r, "place", True, shot=j + 7)
        packet["post"] = post[0]
        try:
          observed = self.detector(*post, view="place")
          if color in observed:
            info["vision_verify"] += 1
            packet["post_mm"] = float(
              np.linalg.norm(observed[color].obs.center - ctx.target[:2])
            )
        except Reject:
          pass
      if len(set(owner)) != 2 or info["wrong"]:
        raise Reject("wrong_object")
      offset = 6 + 7 * owner[0]
      info["first_shift_mm"] = float(
        np.linalg.norm(b.d.qpos[offset : offset + 2] - settled[offset : offset + 2])
        * 1000.0
      )
      stats = [measure(b, i) for i in owner]
      archive["final"] = stats
      info.update(
        move0=stats[0]["placement_mm"],
        move1=stats[1]["placement_mm"],
        angle0=stats[0]["angle_deg"],
        angle1=stats[1]["angle_deg"],
        placement_mm=max(x["placement_mm"] for x in stats),
        angle_deg=max(x["angle_deg"] or 0.0 for x in stats),
        landed=sum(int(x["stable"]) for x in stats),
      )
      if info["landed"] != 2 or b.holding or b.bad_contacts or b.broken:
        raise Reject("unstable")
      if info["first_shift_mm"] > 1.0:
        raise Reject("disturbed")
      if info["placement_mm"] > 6:
        raise Reject("position")
      if info["angle_deg"] > 5:
        raise Reject("heading")
      info.update(success=1, state="ok")
    except Reject as exc:
      info.update(state=str(exc), where=stage)
      if b.broken:
        b.command = b.d.qpos[:6].copy()
        b.hold(0.32, "fault")
    if record and b.records[-1][0] != b.steps:
      b.capture()
    info.update(
      seconds=float(b.d.time),
      physics_and_vision_ms=(time.perf_counter() - start) * 1000.0,
      min_limit=float(np.rad2deg(b.min_limit)),
      warnings=int(b.d.warning.number.sum()),
      saturation=int(b.saturated),
      collisions=len(b.bad_contacts),
      slip_mm=b.slip * 1000.0,
      normal_peak=b.touch_peak,
      penetration_mm=b.penetration_mm,
      load_n=float(b.peak_load.max()),
      rating_n=float(b.seal.newtons),
      energy_j=b.energy,
      travel_deg=float(np.rad2deg(b.delta_q.sum())),
      **{f"j{j + 1}_range": float(v) for j, v in enumerate(np.rad2deg(b.jhi - b.jlo))},
    )
    archive.update(info=info, events=b.events)
    return archive
