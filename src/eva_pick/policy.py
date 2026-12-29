"""A registry of frozen controllers. No online adaptation on held-out scenes."""

from .control import Rule
from .dataset import fingerprint, load
from .features import ACTORS, Learned

KEYS = ("legacy", "geometry", "bc", "act", "act_fk", "closed", "active", "rule_active")
EXTRAS = (
  "center",
  "act_block",
  "act_first",
  "registered",
  "inhand",
  "wait",
  "late",
  "plain_block",
  "bc_active",
)
NAMES = {
  "legacy": "原方片规划",
  "center": "质心直吸",
  "geometry": "轮廓规划 + 逆解",
  "bc": "单步行为克隆",
  "act": "ACT",
  "act_fk": "ACT · 位姿约束",
  "closed": "ACT · 双视角",
  "active": "ACT · 动态复测",
  "rule_active": "几何 · 动态复测",
  "bc_active": "行为克隆 · 动态复测",
  "act_block": "ACT · 整块执行",
  "act_first": "ACT · 逐步重算",
  "registered": "ACT · 台面校正",
  "inhand": "ACT · 在手校正",
  "wait": "ACT · 等时对照",
  "late": "ACT · 复测上料",
  "plain_block": "ACT · 普通整块",
}
SEEDS = (31, 47, 73)


def base(name):
  if name in ("center", "legacy", "geometry", "rule_active"):
    return None
  if name in ("bc", "bc_active"):
    return "bc"
  if name in ("act", "plain_block"):
    return "act"
  if name in KEYS + EXTRAS:
    return "act_fk"
  raise ValueError("Unknown policy")


def checkpoint(name, seed=31, tag="r1"):
  if not str(tag).isalnum() or int(seed) < 0:
    raise ValueError("Unknown training tag")
  return ACTORS / tag / (base(name) + "_" + str(int(seed))) / "actor.onnx"


def checked(name, seed=31, tag="r1"):
  path = checkpoint(name, seed, tag)
  if fingerprint(path) != load(path.parent / "result.json")["deploy_sha"]:
    raise ValueError("Model digest mismatch")
  return path


def actor(name, seed=31, tag="r1"):
  if base(name) is None:
    p = Rule(name if name != "rule_active" else "geometry")
    p.name = name
  else:
    mode = "temporal"
    if name in ("plain_block", "act_block"):
      mode = "block"
    elif name == "act_first":
      mode = "first"
    p = Learned(name, [checkpoint(name, seed, tag)], strategy=mode)
  full = name in ("active", "rule_active", "bc_active")
  p.calibrate = full or name in ("closed", "registered", "wait")
  p.feedback = full or name in ("closed", "inhand", "wait")
  p.watch = "wait" if name == "wait" else full or name == "late"
  return p
