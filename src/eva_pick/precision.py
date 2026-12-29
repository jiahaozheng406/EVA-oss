"""Small-gap pick controller. Encoder-integral compensation around the unchanged EVA PD servo.

The command sent to each actuator stays torque-clamped. The extra term is
local to the first lift and leaks away on departure. Neither the true gap
nor simulated payload masses are read by this controller.
"""

import mujoco as mj
import numpy as np

from eva_twin.motion import KP

from .clearance import ClearBench, ClearPlant
from .control import tip
from .pair_scene import PairPlant
from .world import EDGE

ENGAGE_MM = 4.0
GAIN = 25.0  # per second
CAP_NM = 1.2
FADE = 0.94
TITLES = {
  "fine": "ACT · 试提补偿",
  "fine_rule": "几何 · 试提补偿",
  "trim": "ACT · 短距直提",
}
ORIGINAL = {"fine": "mix", "fine_rule": "rule_active", "trim": "mix"}


class FinePlant(ClearPlant):
  def reset(self, task=None):
    self.integrate = True
    self.bias = np.zeros(6)
    self.bias_max = 0.0
    self.bias_steps = 0
    self.proof_start = None
    self.worst_proof = 0.0
    self.first_proof = 0.0
    self.proof_count = 0
    return super().reset(task)

  @property
  def crowded(self):
    return self.gap is not None and self.gap < ENGAGE_MM

  def step(self, q, qd, qdd):
    if self.phase == "seal":
      self.bias.fill(0)
      self.proof_start = None
    if self.phase == "proof" and self.proof_start is None:
      self.proof_start = tip(self.d.qpos[:6])[:2, 3].copy()
      self.proof_count += 1
    if (
      self.integrate
      and self.crowded
      and self.holding
      and self.phase in ("proof", "straight", "lift")
    ):
      if self.phase == "lift":
        self.bias *= FADE
      else:
        e = q - self.d.qpos[:6]
        self.bias = np.clip(self.bias + (self.dt * GAIN) * KP * e, -CAP_NM, CAP_NM)
      self.bias_steps += 1
      self.bias_max = max(self.bias_max, float(abs(self.bias).max()))
      # Existing Cell.step computes KP*(target-encoder) plus velocity, bias
      # and inverse-dynamics terms; the increment is thus exactly bias Nm.
      q = q + self.bias / KP
    super().step(q, qd, qdd)
    if self.phase == "proof" and self.steps % 4 == 0:
      xy = tip(self.d.qpos[:6])[:2, 3]
      err = 1000.0 * float(np.linalg.norm(xy - self.proof_start))
      self.worst_proof = max(err, self.worst_proof)
      if self.proof_count == 1:
        self.first_proof = max(err, self.first_proof)

  def move(self, goal, phase, scale=1.0, seconds=0.0):
    if phase == "lift" and not self.crowded:
      return PairPlant.move(self, goal, phase, scale, seconds)
    return super().move(goal, phase, scale, seconds)


class FineBench(ClearBench):
  def __init__(self, integrate=True):
    super().__init__()
    self.integrate = integrate

  def reset(self, c, record=False):
    if self.b is None or self.b.items != tuple(i.item for i in c.items):
      self.close()
      self.b = FinePlant(c, record)
      self.r = mj.Renderer(self.b.m, EDGE, EDGE)
    else:
      self.b.record = record
      self.b.reset(c)
    self.b.integrate = self.integrate
    return self.b

  def run(self, c, policy, feed=None, record=False):
    record = super().run(c, policy, feed, record)
    b = self.b
    record["info"].update(
      bias_nm=b.bias_max,
      bias_steps=b.bias_steps,
      proof_shift=b.first_proof if b.proof_count else None,
      proof_max=b.worst_proof if b.proof_count else None,
    )
    return record
