"""Collect complete torque-driven demonstrations, separated by episode.

The actor loader reads 'samples' only. Full pose and telemetry for audit live
in separate trace files. Failed attempts are logged even when not imitated.
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from . import OUT
from .control import STEPS, Rule
from .episode import Bench
from .objects import ID, NEG, NOVEL, SCALES, scene

DATA = OUT / "dataset"
# Separate domains; all physical changes are generated before observing results.
SPLITS = {
  "fit": (1310000, ID, SCALES, 56, "normal"),
  "valid": (1410000, ID, SCALES, 7, "normal"),
  "dev": (1510000, ID, SCALES, 2, "normal"),
  "known": (1610000, ID, SCALES, 4, "normal"),
  "new_shape": (1710000, NOVEL, SCALES, 10, "normal"),
  "new_size": (1810000, ID, (0.87, 0.975, 1.025, 1.13), 3, "normal"),
  "light": (1910000, ID + NOVEL, SCALES, 2, "light"),
  "payload": (2010000, ID + NOVEL, SCALES, 2, "payload"),
  "reject": (2110000, NEG, SCALES, 4, "normal"),
}


def blocks(split):
  first, objects, scales, n, noise = SPLITS[split]
  return [
    (
      split,
      f"{i:02d}_{k}_{int(round(s * 1000)):04d}",
      [scene(first + i * 5000 + j * 200 + idx, k, s, noise) for idx in range(n)],
    )
    for i, k in enumerate(objects)
    for j, s in enumerate(scales)
  ]


def fingerprint(p):
  return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, obj):
  p = Path(p)
  p.parent.mkdir(exist_ok=True, parents=True)
  p.write_text(
    json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
    encoding="utf8",
  )


def load(p):
  return json.loads(Path(p).read_text(encoding="utf8"))


def table(p, rows):
  p = Path(p)
  p.parent.mkdir(exist_ok=True, parents=True)
  with p.open("w", encoding="utf8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)


def read(p):
  with Path(p).open(encoding="utf8", newline="") as f:
    return list(csv.DictReader(f))


def raw_save(p, fields):
  p.parent.mkdir(exist_ok=True, parents=True)
  with p.open("wb") as fd:
    np.savez_compressed(fd, **fields)


def collect(job):
  split, key, cases = job
  cv2.setNumThreads(1)
  path = DATA / split
  base = path / "records" / (key + ".csv")
  if base.is_file():
    found = read(base)
    if [int(r["seed"]) for r in found] != [c.seed for c in cases]:
      raise ValueError("Previous run differs")
    for folder in ("samples", "traces", "camera"):
      if not (path / folder / (key + ".npz")).exists():
        raise ValueError("Incomplete data")
    return len(cases), sum(int(r["success"]) for r in found), key
  rows = []
  inputs = []
  frames = {}
  trace = {}
  with Bench("plain") as bench:
    for c in cases:
      a = bench.run(c, Rule(), record=True, inspect=False)
      r = a["info"]
      rows.append(r)
      idx = str(c.seed)
      frames["rgb_" + idx] = a["rgb"]
      frames["depth_" + idx] = a["depth"]
      if a["read"] is not None:
        frames["read_" + idx] = a["read"]
      b = bench.b
      # Time, six actual joint angles, object XYZ+WXYZ, six joint speeds,
      # six actuator torques, three seal states and three equivalent loads.
      trace[idx] = np.stack(
        [np.r_[s[0] * b.dt, s[2], s[3], s[4], s[5], s[6]] for s in b.records]
      ).astype("f4")
      if r["success"]:
        if not np.allclose(np.asarray(a["fields"])[:4, 8:14], 0):
          raise AssertionError("future route leaked")
        inputs.append(
          dict(
            seed=c.seed,
            image=a["image"],
            reader=a["second"],
            encoder=np.asarray(a["encoder"], "f4"),
            actions=np.asarray(a["actions"], "f4"),
            fields=np.asarray(a["fields"], "f4"),
            sample_times=np.asarray(a["times"], "f4"),
          )
        )
  if not inputs:
    raise ValueError("No feasible demonstrations for " + key)
  raw_save(
    path / "samples" / (key + ".npz"),
    {k: np.stack([e[k] for e in inputs]) for k in inputs[0]},
  )
  raw_save(path / "traces" / (key + ".npz"), trace)
  raw_save(path / "camera" / (key + ".npz"), frames)
  table(base, rows)
  return len(cases), len(inputs), key


def gather(split):
  dirs = DATA / split
  packets = []
  for d, key, group in blocks(split):
    with np.load(dirs / "samples" / (key + ".npz"), allow_pickle=False) as f:
      packets.append(dict(f))
  return {k: np.concatenate([e[k] for e in packets]) for k in packets[0]}


def finalize(split):
  root = DATA / split
  log = []
  hashes = {}
  for _, key, examples in blocks(split):
    rows = read(root / "records" / (key + ".csv"))
    if [c.seed for c in examples] != [int(r["seed"]) for r in rows]:
      raise ValueError(key)
    log += rows
    for folder in ("samples", "traces", "camera"):
      p = root / folder / (key + ".npz")
      hashes[p.relative_to(root).as_posix()] = fingerprint(p)
  table(root / "index.csv", log)
  save(
    root / "manifest.json",
    dict(
      sequence=STEPS,
      split=split,
      cases=len(log),
      passes=sum(int(e["success"]) for e in log),
      observed_six_axis=sum(
        all(float(e[f"j{i}_range"]) > 1.0 for i in range(1, 7)) for e in log
      ),
      trace_fields="s, q1..6 rad, item xyz m, WXYZ, qdot1..6 rad/s, tau1..6 N m, switch1..3, load1..3 N",
      inputs="samples: RGB-D foreground features, 64x64 RGB/masks and underside RGB, encoder, phase. No scene ID or hidden poses are model inputs. Only complete successes retained as demonstration targets.",
      since="The first 4 steps have no destination or bottom image; the last 4 have the route obtained from the underside image.",
      digests=hashes,
    ),
  )


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--split", choices=["fit", "valid", "both"], default="both")
  p.add_argument("--workers", type=int, choices=range(1, 9), default=4)
  args = p.parse_args()
  splits = ("valid", "fit") if args.split == "both" else (args.split,)
  jobs = [j for split in splits for j in blocks(split)]
  for split in splits:
    rows = [c.data() for _, k, b in blocks(split) for c in b]
    table(DATA / split / "scenes.csv", rows)
  save(
    DATA / "setup.json",
    dict(
      release=1,
      argv=sys.argv[1:],
      python=sys.version.split()[0],
      mujoco=mj.__version__,
      numpy=np.__version__,
      opencv=cv2.__version__,
      partitions=SPLITS,
      simulator="MuJoCo 500 Hz torque servo from EVA URDF. Single arm. One free, rigid, flat-top object per experiment.",
      probes="Validation selects models. Development pilots are disjoint. Known / new_shape / new_size / light / payload / reject are reserved for final tests.",
    ),
  )
  start = time.monotonic()
  count = ok = 0
  print("PID", os.getpid(), "workers", args.workers, "shards", len(jobs), flush=True)
  with ProcessPoolExecutor(max_workers=args.workers) as pool:
    futures = [pool.submit(collect, j) for j in jobs]
    for i, f in enumerate(as_completed(futures)):
      total, done, key = f.result()
      count += total
      ok += done
      if (i + 1) % 4 == 0 or i == len(jobs) - 1:
        print(
          i + 1,
          len(jobs),
          count,
          ok,
          round(time.monotonic() - start, 2),
          key,
          flush=True,
        )
  for split in splits:
    finalize(split)
  print("finished", count, ok, flush=True)


if __name__ == "__main__":
  main()
