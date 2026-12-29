"""Frozen deployments, including the extra unmarked-object demonstration set."""

from .control import VALVE, expert
from .policy import NAMES, actor, base, checked

EXTENDED = {
  "mix": "active",
  "mix_bc": "bc_active",
  "mix_act": "act",
  "mix_open": "act_fk",
}
TITLES = {
  **NAMES,
  "wrist": "仅 J6 学习 · 对照",
  "mix": "ACT · 联合训练",
  "mix_bc": "行为克隆 · 联合训练",
  "mix_act": "ACT · 联合无反馈",
  "mix_open": "ACT · 联合位姿约束",
}
MIXED = ("mix", "mix_bc", "mix_open", "mix_act")
ENRICHED = (
  "mix",
  "active",
  "act",
  "bc",
  "geometry",
  "legacy",
  "rule_active",
  "mix_bc",
  "mix_open",
  "act_fk",
  "closed",
  "bc_active",
  "center",
  "act_block",
  "act_first",
  "registered",
  "inhand",
  "wait",
  "late",
  "wrist",
)
DUAL = (
  "mix",
  "active",
  "mix_bc",
  "rule_active",
  "geometry",
  "legacy",
  "bc_active",
  "act",
  "mix_open",
  "mix_act",
  "center",
)


class WristOnly:
  """Matched architecture ablation, not the old inspection classifier."""

  name = "wrist"

  def __init__(self, net):
    self.net = net

  @property
  def predictions(self):
    return self.net.predictions

  def next(self, ctx, t, enc):
    q = expert(ctx, t)
    learned, _, raw = self.net.next(ctx, t, enc)
    q[5] = learned[5]
    return q, float(VALVE[t]), raw


def resolved(name):
  return "act_fk" if name == "wrist" else EXTENDED.get(name, name)


def policy(name, seed=31, tag=None, verify=True):
  key = resolved(name)
  tag = tag or ("r2" if name in EXTENDED else "r1")
  if verify and base(key) is not None:
    checked(key, seed, tag)
  x = actor(key, seed, tag)
  x.name = name
  return WristOnly(x) if name == "wrist" else x


def model_file(name, seed=31, tag=None):
  key = resolved(name)
  if base(key) is None:
    return None
  return checked(key, seed, tag or ("r2" if name in EXTENDED else "r1"))
