"""Joint interventions on entirely new closed-loop episodes, not just motion ranges.

'Omit j' replaces that keyframe channel with a training-only phase average
conditioned on the commanded inspection pitch. The same encoded feedback,
load and full suction logic run in MuJoCo. 'wrist' is the strong matched
counterpart with analytical J1--J5. The ablation is not the previous system.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache

import cv2
import numpy as np

from . import HERE, OUT
from .dataset import DATA, fingerprint, load, raw_save, read, save, table
from .deploy import model_file, policy
from .episode import Bench, digest
from .objects import ID, NOVEL, SCALES, scene

ROOT = OUT / "ablation"
MASKS = {**{f"omit{i + 1}": (i,) for i in range(6)}, "only6": (0, 1, 2, 3, 4)}
LABELS = {
  **{f"omit{i + 1}": f"J{i + 1} 改用阶段均值" for i in range(6)},
  "only6": "仅 J6 自适应 · 其他轴取均值",
}
METHODS = ("act_fk", "wrist", "geometry", *MASKS)


@lru_cache(maxsize=1)
def means():
  tmp = ROOT / "nominal.npz"
  if tmp.exists():
    if load(ROOT / "protocol.json")["means"] != fingerprint(tmp):
      raise ValueError("Invalid phase averages")
    with np.load(tmp, allow_pickle=False) as f:
      return f["mean"]
  return reference()[0]


def reference():
  q = []
  pitch = []
  root = DATA / "fit"
  files = load(root / "manifest.json")["digests"]
  for path in sorted((root / "samples").glob("*.npz")):
    assert files[path.relative_to(root).as_posix()] == fingerprint(path)
    with np.load(path, allow_pickle=False) as d:
      q.append(d["actions"][:, :, :6])
      pitch.append(d["fields"][:, 0, 7])
  commands = np.concatenate(q)
  ind = np.concatenate(pitch)
  assert set(ind.tolist()) == {-1.0, 1.0}
  return np.stack([commands[ind == s].mean(0, dtype="f8") for s in (-1, 1)]), [
    int((ind == s).sum()) for s in (-1, 1)
  ]


class Intervention:
  def __init__(self, name):
    self.name = name
    self.drop = list(MASKS[name])
    self.core = policy("act_fk", verify=False)
    self.reference = means()

  @property
  def predictions(self):
    return self.core.predictions

  def next(self, ctx, t, encoder):
    q, gate, raw = self.core.next(ctx, t, encoder)
    proposed = q.copy()
    proposed[self.drop] = self.reference[int(ctx.command.sign > 0), t, self.drop]
    return proposed, gate, raw


def tasks():
  for i, k in enumerate(ID + NOVEL):
    for j, s in enumerate(SCALES):
      yield (
        f"{i:02d}_{j}",
        [scene(7110000 + i * 5000 + j * 200 + n, k, s) for n in range(2)],
      )


def run(job):
  cv2.setNumThreads(1)
  key, g = job
  loc = ROOT / "samples" / (key + ".npz")
  csv = ROOT / "records" / (key + ".csv")
  if csv.exists() and loc.exists():
    rows = read(csv)
    assert [(int(r["seed"]), r["method"]) for r in rows] == [
      (c.seed, m) for c in g for m in METHODS
    ]
    return len(rows)
  arr = {}
  out = []
  with Bench() as bench:
    for i, c in enumerate(g):
      feed = bench.photograph(c)
      arr[str(i) + "_rgb"], arr[str(i) + "_depth"] = feed
      for m in METHODS:
        p = Intervention(m) if m in MASKS else policy(m, verify=False)
        d = bench.run(c, p, feed, record=True)
        r = d["info"]
        assert r["feed"] == digest(*feed)
        action = np.asarray(d["actions"], dtype="f4").reshape(-1, 7)
        raw = np.asarray(d["raw"], dtype="f4").reshape(-1, 6)
        if m in MASKS:
          keep = sorted(set(range(6)) - set(MASKS[m]))
          assert np.array_equal(action[:, keep], raw[:, keep])
          idx = list(MASKS[m])
          avg = means()[int(c.pitch > 0), : len(action)][:, idx]
          assert np.array_equal(action[:, idx], avg.astype("f4"))
        if m == "act_fk":
          assert np.array_equal(action[:, :6], raw)
        tag = f"{i}_{m}"
        arr[tag + "_actual"] = action
        arr[tag + "_raw"] = raw
        arr[tag + "_d"] = np.stack(
          [np.r_[v[0] * bench.b.dt, v[2], v[5], v[6]] for v in bench.b.records]
        ).astype("f4")
        out.append(dict(split="axis", shard=key, idx=i, init=31, **r))
  raw_save(loc, arr)
  table(csv, out)
  return len(out)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--workers", type=int, default=2, choices=range(1, 5))
  a = p.parse_args()
  jobs = list(tasks())
  poses, numbers = reference()
  f = ROOT / "nominal.npz"
  if f.exists():
    with np.load(f, allow_pickle=False) as old:
      assert np.array_equal(poses, old["mean"])
  else:
    raw_save(f, dict(mean=poses))
  h = ROOT / "protocol.json"
  count = sum(len(g) for k, g in jobs)
  path = model_file("act_fk")
  cfg = dict(
    scenes=count,
    runs=count * len(METHODS),
    actors=list(METHODS),
    means=fingerprint(f),
    data=fingerprint(DATA / "fit" / "manifest.json"),
    counts=numbers,
    weights={path.relative_to(OUT).as_posix(): fingerprint(path)},
    code={
      k: fingerprint(HERE / (k + ".py"))
      for k in (
        "axis_trials",
        "objects",
        "plant",
        "world",
        "episode",
        "control",
        "policy",
        "deploy",
        "features",
        "vision",
      )
    },
    replace={k: list(v) for k, v in MASKS.items()},
    note="Indices start at zero. Phase mean depends only on phase and requested inspection pitch. This is a deliberate out-of-distribution intervention, not the original inspection controller.",
  )
  if h.exists() and load(h) != cfg:
    raise ValueError("Protocols differ")
  save(h, cfg)
  table(ROOT / "scenes.csv", [dict(shard=k, **c.data()) for k, g in jobs for c in g])
  start = time.monotonic()
  n = 0
  with ProcessPoolExecutor(max_workers=a.workers) as pool:
    for task in as_completed([pool.submit(run, j) for j in jobs]):
      n += task.result()
      print(n, cfg["runs"], round(time.monotonic() - start, 1), flush=True)
  hashes = {}
  rows = []
  for key, g in jobs:
    r = ROOT / "records" / (key + ".csv")
    rows += read(r)
    for file in (r, ROOT / "samples" / (key + ".npz")):
      hashes[file.relative_to(ROOT).as_posix()] = fingerprint(file)
  assert len(rows) == cfg["runs"]
  table(ROOT / "results.csv", rows)
  for k in ("nominal.npz", "protocol.json", "scenes.csv", "results.csv"):
    hashes[k] = fingerprint(ROOT / k)
  save(ROOT / "manifest.json", hashes)


if __name__ == "__main__":
  main()
