"""Check stored actions without MuJoCo stepping or a simulator pose query.

The replay controller gets the recorded RGB-D frame(s), the goal image,
the observed underside color, encoder vectors and the requested sequence /
reader sign. It does not receive program drawings, angles, true object
transforms, terminal results, measured slip or simulator state.
"""

import argparse
from collections import Counter
from dataclasses import replace

import cv2
import numpy as np

from .bare import detect, reader
from .control import Command, Inputs
from .dataset import fingerprint, load, read, save
from .deploy import policy
from .episode import digest
from .grip import propose
from .sketch import ACTOR, basis, preflight, refine, register_pair
from .sketch_bench import ROOT, methods
from .sketch_scene import arrange
from .stencil import match
from .vision import Reject, choose


def controller(key, init):
  if key == "outline":
    return policy("mix", seed=init)
  engine = policy(ACTOR[key], seed=init, tag="r2" if key == "dial_wrist" else None)
  if key == "dial_trim":
    engine.filter_fn = refine
  return engine


def infer(key, init, source, template, order, signs, encoder, images, next_frame):
  n = len(encoder)
  try:
    if key == "outline":
      mapping = match(*source, template, key)
    else:
      mapping = register_pair(*source, template, direct=key == "dial_fixed")
      preflight(source, mapping, key)
  except Reject as exc:
    assert n == 0
    return [], [], str(exc)
  if not n:
    return [], [], ""
  actor = controller(key, init)
  values = []
  raw = []
  context = None
  for i, enc in enumerate(encoder):
    j, t = divmod(i, 8)
    if t == 0:
      frame = source if j == 0 else next_frame
      seen = detect(*frame)
      if key != "outline":
        seen = basis(seen, mapping["reference"])
      obs = seen[order[j]].obs
      if key in ("dial_center", "outline", "dial_mask"):
        head = choose(obs, "center" if key == "dial_center" else "surface")
      else:
        head, _ = propose(obs)
      context = Inputs.start(obs, head, Command(signs[j], "desk", (0.0, 0.0, 0.0)))
    if t == 4:
      image = images[j]
      code, _ = reader(image)
      assert code == order[j]
      context = replace(
        context, command=replace(context.command, user=mapping["slots"][code])
      ).reveal(code, image)
    q, gate, raw_q = actor.next(context, t, enc)
    raw.append(raw_q)
    values.append(np.r_[q, gate])
  return raw, values, ""


def shard(file, records):
  rows = read(file)
  ids = {int(r["seed"]) for r in rows}
  assert {
    (r["request"]["seed"], k, v)
    for r in records
    if r["request"]["seed"] in ids
    for k, v in methods(r)
  } == {(int(r["seed"]), r["method"], int(r["init"])) for r in rows}
  assert len({(r["seed"], r["method"], r["init"]) for r in rows}) == len(rows)
  plans = {
    r["request"]["seed"]: arrange(**r["request"])
    for r in records
    if r["request"]["seed"] in ids
  }
  count = Counter()
  max_raw = max_sent = 0.0
  axes = np.zeros(6, dtype=int)
  with np.load(ROOT / "raw" / (file.stem + ".npz"), allow_pickle=False) as history:
    cameras = {
      sid: ((history[f"{sid}_rgb"], history[f"{sid}_depth"]), history[f"{sid}_goal"])
      for sid in ids
    }
    for r in rows:
      s, m, init, n = int(r["seed"]), r["method"], int(r["init"]), int(r["n"])
      k = f"{s}_{m}_{init}"
      c = plans[s]
      # Extract only public commands from the generation recipe.
      order, signs = c.order, c.pitch
      source, target = cameras[s]
      assert r["feed"] == digest(*source, target)
      assert r["source_feed"] == digest(*source) and r["goal_feed"] == digest(target)
      a = history[k + "_action"]
      q = history[k + "_raw"]
      t = history[k + "_times"]
      frames = history[k + "_trace"]
      assert a.shape == (n, 7) and q.shape == (n, 6) and len(t) == n
      assert np.isfinite(a).all() and digest(a) == r["actions_sha"]
      assert np.isfinite(frames).all() and (np.diff(frames[:, 0]) > 0).all()
      assert np.all(np.diff(t) > 0) and (not n or t[-1] <= frames[-1, 0])
      if r["success"] == "1":
        if m in ("dial", "dial_trim"):
          assert np.all(np.ptp(a[:, :6], axis=0) > np.deg2rad(1.0))
          assert np.ptp(frames[:, 1:7], axis=0).min() > np.deg2rad(1.0)
          axes += np.ptp(q, axis=0) > np.deg2rad(1.0)
          count["full_joint_runs"] += 1
        assert np.array_equal(a[:, 6] > 0.5, [0, 1, 1, 1, 1, 0, 0, 0] * 2)
      if n and int(r["delayed"]) and r["active_0"] != r["source_feed"]:
        # The original trace format has no second version of the first
        # observation. Do not claim to have re-inferred from a different frame.
        count["unarchived_motion"] += 1
        continue
      images = [history[f"{k}_{i}_reader"] if n > i * 8 + 4 else None for i in (0, 1)]
      second = None
      if n > 8:
        second = (history[k + "_1_rgb"], history[k + "_1_depth"])
        assert digest(*second) == r["active_1"]
      raw, sent, refusal = infer(
        m, init, source, target, order, signs, history[k + "_encoder"], images, second
      )
      if refusal:
        assert refusal == r["state"], (k, refusal, r["state"])
        count["stops_reproduced"] += 1
      elif not n:
        count["stopped_after_match"] += 1
      if n:
        u = float(abs(q - np.asarray(raw)).max())
        v = float(abs(a - np.asarray(sent)).max())
        assert max(u, v) < 2e-5, (k, u, v)
        count["decisions"] += n
        count["inferred_runs"] += 1
        if m != "dial_rule":
          count["learned"] += n
        if m == "dial_trim":
          assert (
            abs(np.rad2deg(abs(a[:, :6] - q).max()) - float(r["max_refine"])) < 1e-5
          )
        max_raw = max(u, max_raw)
        max_sent = max(v, max_sent)
      count["episodes"] += 1
  return dict(
    rows=len(rows), **count, max_raw=max_raw, max_sent=max_sent, axes=axes.tolist()
  )


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument(
    "--one", type=str, help="Only one shard, diagnostic mode, no results written"
  )
  p.add_argument("--files-only", action="store_true")
  a = p.parse_args()
  cv2.setNumThreads(1)
  cases = load(ROOT / "scenes.json")
  spec = load(ROOT / "protocol.json")
  for key, sha in spec["weights"].items():
    assert fingerprint(ROOT.parent / key) == sha
  output = {}
  files = sorted((ROOT / "records").glob("*.csv"))
  if a.one:
    files = [f for f in files if f.stem == a.one]
    if len(files) != 1:
      raise ValueError("Unknown shard")
  for f in files:
    output[f.stem] = shard(f, cases)
    print(f.stem, output[f.stem], flush=True)
  if a.one or a.files_only:
    return
  assert sum(r["rows"] for r in output.values()) == spec["runs"]
  assert sum(r["episodes"] for r in output.values()) == spec["runs"]
  aggregate = {
    k: sum(v.get(k, 0) for v in output.values())
    for k in (
      "episodes",
      "full_joint_runs",
      "learned",
      "decisions",
      "inferred_runs",
      "stops_reproduced",
      "stopped_after_match",
      "unarchived_motion",
    )
  }
  aggregate.update(
    max_raw=max(v["max_raw"] for v in output.values()),
    max_sent=max(v["max_sent"] for v in output.values()),
    axes=np.sum([v["axes"] for v in output.values()], axis=0).astype(int).tolist(),
  )
  assert aggregate["axes"] == [aggregate["full_joint_runs"]] * 6
  print(aggregate, flush=True)
  save(
    ROOT / "replay.json",
    dict(
      summary=aggregate, shards=output, manifest=fingerprint(ROOT / "manifest.json")
    ),
  )


if __name__ == "__main__":
  main()
