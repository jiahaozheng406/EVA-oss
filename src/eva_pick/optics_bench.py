"""Independent light stress, held out from perception fitting and pilot diagnostics."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

from . import HERE
from .dataset import fingerprint, load, raw_save, read, save, table
from .episode import digest
from .objects import ID, NOVEL, SCALES, scene
from .photometry import NET, ROOT
from .policy import actor, checked
from .sensing import BASE as BRANCH
from .sensing import SensingBench as Bench
from .sensing import run as vision_run

DEST = ROOT / "challenge"
METHODS = (
  "geometry",
  "act_fk",
  "adaptive",
  "net",
  "adaptive_rule",
  "net_rule",
  "active",
  "rule_active",
  "rescue",
  "rescue_rule",
)
SETS = ("exposure", "reference", "motion")


def panels():
  return [
    (
      split,
      f"{i:02d}_{int(round(s * 1000))}",
      [scene(first + 5000 * i + 200 * j + k, kind, s, mode) for k in range(n)],
    )
    for split, first, n, mode in (
      ("exposure", 4110000, 2, "light"),
      ("reference", 4210000, 1, "normal"),
      ("motion", 4310000, 1, "combined"),
    )
    for i, kind in enumerate(ID + NOVEL)
    for j, s in enumerate(SCALES)
  ]


def evaluate(job):
  cv2.setNumThreads(1)
  name, k, g = job
  data = DEST / name / "camera" / (k + ".npz")
  out = DEST / name / "records" / (k + ".csv")
  if out.exists() and data.exists():
    rows = read(out)
    if [(int(r["seed"]), r["method"]) for r in rows] != [
      (c.seed, m) for c in g for m in METHODS
    ]:
      raise ValueError("Partial sensor evaluation")
    return len(rows)
  arrays = {}
  rows = []
  with Bench() as a:
    for i, c in enumerate(g):
      raw = a.photograph(c)
      arrays["rgb_" + str(i)], arrays["z_" + str(i)] = raw
      for m in METHODS:
        if m in BRANCH:
          d = vision_run(a, c, m, raw, record=True)
          if "classified" in d:
            arrays[f"{i}_{m}_map"] = d["classified"]
        else:
          d = a.run(c, actor(m), raw, record=True)
        r = d["info"]
        r.setdefault("network_input", r["feed"])
        r.setdefault("vision_source", m if m in BRANCH else "rgb")
        if "initial" in d:
          arrays[f"{i}_{m}_updated"] = d["rgb"]
          arrays[f"{i}_{m}_z"] = d["depth"]
        if r["feed"] != digest(*raw):
          raise ValueError("Unpaired sensor ablation")
        key = f"{i}_{m}"
        arrays[key + "_q"] = np.array(d["actions"], "f4")
        arrays[key + "_d"] = np.stack(
          [np.concatenate(([o[0] * a.b.dt], o[2], o[5], o[6])) for o in a.b.records]
        ).astype("f4")
        rows.append(
          dict(
            split=name,
            shard=k,
            idx=i,
            init=31,
            **r,
          )
        )
  raw_save(data, arrays)
  table(out, rows)
  return len(rows)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--workers", type=int, choices=range(1, 5), default=2)
  args = p.parse_args()
  jobs = panels()
  scenes = [c.data() for _, _, g in jobs for c in g]
  for split in ("fit", "valid"):
    with np.load(ROOT / (split + ".npz"), allow_pickle=False) as f:
      if set(f["seed"]) & {c["seed"] for c in scenes}:
        raise ValueError("Camera overlap")
  cfg = dict(
    shots=len(scenes),
    runs=len(scenes) * len(METHODS),
    methods=list(METHODS),
    seed=31,
    optics=fingerprint(NET),
    act=fingerprint(checked("act_fk")),
    sources={
      k: fingerprint(HERE / (k + ".py"))
      for k in (
        "optics_bench",
        "photometry",
        "sensing",
        "episode",
        "control",
        "features",
        "world",
        "vision",
      )
    },
    conditions="RGB-D shared, image class mask in adaptive and net, fixed one-shot methods vs active re-observation and depth-gated rescue (same act_fk or geometry)",
  )
  f = DEST / "protocol.json"
  if f.exists() and load(f) != cfg:
    raise ValueError("Sensor protocol mismatch")
  save(f, cfg)
  table(DEST / "scenes.csv", scenes)
  t = time.monotonic()
  total = 0
  with ProcessPoolExecutor(max_workers=args.workers) as pool:
    for i, x in enumerate(as_completed([pool.submit(evaluate, j) for j in jobs]), 1):
      total += x.result()
      if i % 5 == 0:
        print(
          i, len(jobs), total, cfg["runs"], round(time.monotonic() - t, 1), flush=True
        )
  rows = []
  files = {}
  for s, k, _ in jobs:
    idx = DEST / s / "records" / (k + ".csv")
    rows += read(idx)
    for path in (idx, DEST / s / "camera" / (k + ".npz")):
      files[path.relative_to(DEST).as_posix()] = fingerprint(path)
  assert len(rows) == cfg["runs"]
  table(DEST / "results.csv", rows)
  for path in ("results.csv", "scenes.csv", "protocol.json"):
    files[path] = fingerprint(DEST / path)
  save(DEST / "manifest.json", files)
  print("finished", len(rows), flush=True)


if __name__ == "__main__":
  main()
