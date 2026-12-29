"""Shared closed-loop physics evaluation for rule, BC and ACT policies."""

import hashlib
import time

import mujoco as mj
import numpy as np

from .control import Command, Inputs, execute, tip
from .objects import PITCH
from .plant import Plant
from .vision import Reject, choose, observe, read_tag
from .world import EDGE, STATION, snap


def digest(*frames):
  h = hashlib.sha256()
  for image in frames:
    h.update(np.ascontiguousarray(image).tobytes())
  return h.hexdigest()


def separation(a, b):
  return float(abs((a - b + 180) % 360 - 180))


class Bench:
  def __init__(self, support="points"):
    self.support = support
    self.b = self.r = None

  def __enter__(self):
    return self

  def reset(self, c, record=False):
    if self.b is None or self.b.c.item != c.item:
      self.close()
      self.b = Plant(c, record=record, support=self.support)
      self.r = mj.Renderer(self.b.m, EDGE, EDGE)
    else:
      self.b.record = record
      self.b.reset(c)
    return self.b

  def photograph(self, c):
    return snap(self.reset(c), self.r, "pick", True)

  def close(self):
    if self.r is not None:
      self.r.close()
    self.r = self.b = None

  def __exit__(self, *args):
    self.close()

  def run(self, c, policy, feed=None, record=False, inspect=True):
    b = self.reset(c, record)
    if feed is None:
      feed = snap(b, self.r, "pick", True)
    start = time.perf_counter()
    archive = dict(
      rgb=feed[0],
      depth=feed[1],
      actions=[],
      encoder=[],
      raw=[],
      states=[],
      times=[],
      fields=[],
      target=None,
      read=None,
    )
    info = dict(
      seed=c.seed,
      kind=c.kind,
      scale=c.scale,
      task=c.task,
      method=policy.name,
      noise=c.noise,
      feed=digest(*feed),
      seen=0,
      planned=0,
      picked=0,
      lifted=0,
      read=0,
      vented=0,
      landed=0,
      success=0,
      vision_verify=0,
      state="unknown",
      where=-1,
      n=0,
      route=None,
      route_expected=c.code,
      angle=None,
      offset_x=None,
      offset_y=None,
      min_edge=None,
      candidates=None,
      pick_mm=None,
      pick_deg=None,
      target_x=None,
      target_y=None,
      target_yaw=None,
      tilt_at_read=None,
      read_center_mm=None,
      placement_mm=None,
      angle_deg=None,
      height_mm=None,
      tilt_deg=None,
      post_mm=None,
      post_deg=None,
      q_correction=0.0,
      calibrated=0,
      cal_mm=None,
      cal_deg=None,
      plate_count=0,
      drift_mm=None,
      adhesion_error=None,
      watched=0,
      delayed=0,
      flow_mm=None,
      active_feed=digest(*feed),
      learned_steps=0,
      physical_calls=0,
      refit=0,
      refit_reason="none",
      refit_mm=None,
      refit_deg=None,
      policy_ms=0.0,
    )
    t = -1
    try:
      obs = observe(*feed)
      info.update(
        seen=1,
        pick_mm=float(np.linalg.norm(obs.center - [c.x, c.y])),
        pick_deg=separation(obs.yaw, c.yaw),
      )
      if getattr(policy, "watch", False):
        b.hold(0.056, "watch")
        probe = snap(b, self.r, "pick", True, shot=1)
        current = observe(*probe)
        delta = float(np.linalg.norm(current.center - obs.center))
        info.update(flow_mm=delta, watched=1)
        if delta > 0.55 or separation(obs.yaw, current.yaw) > 0.8:
          b.hold(0.19, "watch")
          info["delayed"] = 1
          if policy.watch != "wait":
            final = snap(b, self.r, "pick", True, shot=2)
            archive.update(initial=feed[0], rgb=final[0], depth=final[1])
            info.update(active_feed=digest(*final))
            obs = observe(*final)
            b.event("relocalize", observed_mm=delta)
      g = choose(obs, policy.name if policy.name in ("center", "legacy") else "surface")
      info.update(
        planned=1,
        angle=g.roll,
        offset_x=g.rel[0],
        offset_y=g.rel[1],
        min_edge=float(min(g.margins)),
        candidates=g.valid_count,
      )
      ctx = Inputs.start(obs, g, Command.of(c))
      archive.update(obs=obs, grasp=g, image=ctx.image)
      if getattr(policy, "calibrate", False):
        from .registration import calibrate

        ctx, fit = calibrate(ctx)
        archive["calibration"] = fit
        info.update(
          calibrated=int(fit["applied"]),
          cal_mm=fit.get("shift_mm"),
          cal_deg=fit.get("angle_deg"),
          plate_count=fit.get("count", 0),
        )
      for t in range(8):
        enc = b.d.qpos[:6].copy()
        now = time.perf_counter()
        q, gate, raw = policy.next(ctx, t, enc)
        info["policy_ms"] += (time.perf_counter() - now) * 1e3
        info["n"] += 1
        info["q_correction"] = max(
          info["q_correction"], float(np.rad2deg(abs(q - raw).max()))
        )
        archive["actions"].append(np.r_[q, gate])
        archive["raw"].append(raw)
        archive["encoder"].append(enc)
        archive["fields"].append(ctx.fields())
        archive["times"].append(b.d.time)
        execute(b, q, t, gate, ctx)
        archive["states"].append(b.d.qpos[:6].copy())
        if t == 0:
          # Evaluator bookkeeping; never fed to next or to the image estimator.
          info["drift_mm"] = float(np.linalg.norm(b.d.qpos[6:8] * 1000 - [c.x, c.y]))
        if t == 1:
          if b.tcp_at_seal is not None:
            info["adhesion_error"] = float(np.linalg.norm(b.tcp_at_seal - g.rel))
          info["picked"] = int(b.holding)
        if t == 2:
          info["lifted"] = int(b.holding and not b.supported)
          if not info["lifted"]:
            raise Reject("proof")
        if t == 3:
          fk = tip(b.d.qpos[:6])
          pitch = np.arctan2(fk[1, 2], -fk[2, 2])
          info.update(
            tilt_at_read=float(np.rad2deg(pitch)),
            read_center_mm=float(1e3 * np.linalg.norm(fk[:3, 3] - STATION)),
          )
          img = snap(b, self.r, "reader" + str(int(ctx.command.sign > 0)))
          archive["read"] = img
          if (
            abs(pitch - PITCH * ctx.command.sign) > 0.06982
            or info["read_center_mm"] > 17
          ):
            raise Reject("reader_pose")
          route, counts = read_tag(img)
          archive["counts"] = counts
          info["route"] = route
          info["read"] = 1
          ctx = ctx.reveal(route, img)
          if getattr(policy, "feedback", False):
            from .feedback import refit

            ctx, check = refit(ctx, b.d.qpos[:6].copy(), img)
            archive["refit"] = check
            info.update(
              refit=int(check["applied"]),
              refit_reason=check["reason"],
              refit_mm=check["shift_mm"],
              refit_deg=check["angle_deg"],
            )

          archive.update(target=ctx.target, second=ctx.code_image)
          info.update(
            target_x=ctx.target[0], target_y=ctx.target[1], target_yaw=ctx.target[2]
          )
          b.event("scan_result", value=route)
        if t == 5:
          info["vented"] = int(not b.holding)
      # Evaluation only: no true label, object transform or terminal error can
      # be queried by the learned actor or by the visual inverse solver.
      target = c.target
      d = b.d
      R = d.xmat[b.sample].reshape(3, 3)
      actual = float(np.rad2deg(np.arctan2(R[1, 0], R[0, 0])))
      info.update(
        placement_mm=float(np.linalg.norm(d.qpos[6:8] * 1e3 - target[:2])),
        angle_deg=separation(actual, target[2]),
        height_mm=float((d.qpos[8] - b.z0) * 1e3),
        tilt_deg=float(np.rad2deg(np.arccos(np.clip(R[2, 2], -1, 1)))),
      )
      flat = (
        "receiver" in b.supported
        and not b.holding
        and not b.bad_contacts
        and not b.broken
        and abs(info["height_mm"]) <= 2
        and info["tilt_deg"] < 3
        and np.linalg.norm(d.qvel[6:9]) < 0.01
      )
      info["landed"] = int(flat)
      if inspect:
        post = snap(b, self.r, "place", True)
        archive.update(post=post[0], post_depth=post[1])
        try:
          final = observe(*post, view="place")
          info.update(
            post_mm=float(np.linalg.norm(final.center - target[:2])),
            post_deg=separation(final.yaw, target[2]),
            vision_verify=1,
          )
        except Reject:
          pass
      if not flat:
        raise Reject("unstable")
      if info["route"] != c.code:
        raise Reject("misread")
      if info["placement_mm"] > 6:
        raise Reject("position")
      if info["angle_deg"] > 5:
        raise Reject("heading")
      info.update(success=1, state="ok")
    except Reject as failure:
      info.update(state=str(failure), where=t)
      if b.broken:
        b.command = b.d.qpos[:6].copy()
        b.hold(0.32, "fault")
    if hasattr(policy, "predictions") and info["n"]:
      info["learned_steps"] = info["n"]
      info["physical_calls"] = len(policy.predictions)
      archive["predictions"] = policy.predictions
    info.update(
      seconds=float(b.d.time),
      physics_and_vision_ms=(time.perf_counter() - start) * 1000,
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
      mass_g=c.mass,
      pressure_kpa=c.pressure,
      **{f"j{j + 1}_range": float(v) for j, v in enumerate(np.rad2deg(b.jhi - b.jlo))},
    )
    if record and b.records[-1][0] != b.steps:
      b.capture()
    archive.update(events=b.events, info=info)
    return archive
