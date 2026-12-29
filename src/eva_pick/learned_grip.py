"""Use learned visual grasp ranking as an independent action proposal."""

from dataclasses import replace

import numpy as np

from .control import Inputs
from .grip import propose
from .policy import actor
from .vision import transport

TITLES = {"grasp_act": "吸点网络 + ACT", "grasp_rule": "吸点网络 + 逆解"}


class Proposal:
  # The shared runner accepts a centroid-only sensor entry. Use that to
  # bypass the heuristic planner entirely. Its dummy grasp, image tiles and
  # dummy finish are never used by this controller, even for failed episodes.
  name = "center"
  calibrate = False
  feedback = False

  def __init__(self, key, dual):
    if key not in TITLES:
      raise ValueError("Unknown grasp controller")
    self.key = key
    self.watch = dual
    self.net = actor(
      "act_fk" if key == "grasp_act" else "geometry", tag="r2" if dual else "r1"
    )
    self.fields = []
    self.decisions = []
    self.mem = None

  @property
  def predictions(self):
    return self.net.predictions

  def next(self, ctx, t, encoder):
    if t == 0:
      obs = ctx.obs
      grasp, choice = propose(obs)
      self.mem = Inputs.start(obs, grasp, ctx.command)
      self.decisions.append((grasp, choice))
    if t == 4:
      # Both the second camera image and destination are now available.
      if ctx.route < 0:
        raise ValueError("Missing reader")
      self.mem = replace(
        self.mem,
        command=ctx.command,
        code_image=ctx.code_image,
        target=ctx.target,
        route=ctx.route,
        finish=transport(self.mem.obs, self.mem.grasp, ctx.target),
      )
    self.fields.append(self.mem.fields())
    return self.net.next(self.mem, t, encoder)


def run(bench, c, key, feed=None, *, record=False):
  dual = hasattr(c, "items")
  p = Proposal(key, dual)
  data = bench.run(c, p, feed, record=record)
  r = data["info"]
  r["method"] = key
  data["fields"] = p.fields
  r["planned"] = len(p.decisions)
  r["vetoes"] = sum(d["veto"] for g, d in p.decisions)
  frames = data["packets"] if dual else [data]
  for i, packet in enumerate(frames):
    if i >= len(p.decisions):
      packet.pop("grasp", None)
      packet.pop("obs", None)
      if not dual:
        r.update(angle=None, offset_x=None, offset_y=None, min_edge=None, candidates=0)
      continue
    g, choice = p.decisions[i]
    packet["grasp"] = g
    packet["scoremap"] = choice
    if not dual:
      data["image"] = p.mem.image
      r.update(
        angle=g.roll,
        offset_x=g.rel[0],
        offset_y=g.rel[1],
        min_edge=float(min(g.margins)),
        candidates=g.valid_count,
      )
      if bench.b.tcp_at_seal is not None:
        r["adhesion_error"] = float(np.linalg.norm(bench.b.tcp_at_seal - g.rel))
  return data
