"""Frozen ranker vs contour planner. Same objects, cameras, phase and servo."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

from . import HERE
from .bench import ORDINARY, groups, paths
from .dataset import fingerprint, load, raw_save, read, save, table
from .episode import Bench, digest
from .grip import NET_DIR
from .learned_grip import TITLES, run
from .pair import PairBench
from .pair_data import blocks
from .policy import checked
from .shelf import pantry_blocks

ROOT = NET_DIR / "rollout"


def jobs():
  single = [q for s in (*ORDINARY, "reject") for q in groups(s)]
  return single + blocks("plain") + pantry_blocks("shelf")


def outputs(tag, key):
  return ROOT / tag / "records" / (key + ".csv"), ROOT / tag / "data" / (key + ".npz")


def prep():
  cfg = dict(
    models=list(TITLES),
    single="act_fk / r1 and geometric inverse",
    paired="act_fk / r2 and geometric inverse; pre-motion recheck",
    policy="Neural tripod proposals. Vetoes check footprint and positive support. No geometric ranking fallback.",
    trials=sum(len(t) * len(TITLES) for s, k, t in jobs()),
    sources={
      k: fingerprint(HERE / (k + ".py"))
      for k in (
        "learned_grip",
        "grip",
        "grip_bench",
        "vision",
        "episode",
        "pair",
        "control",
        "layout",
        "shelf",
      )
    },
    checkpoints={k: fingerprint(checked("act_fk", 31, k)) for k in ("r1", "r2")},
    rank=fingerprint(NET_DIR / "rank.onnx"),
  )
  p = ROOT / "protocol.json"
  if p.exists() and load(p) != cfg:
    raise ValueError("Configuration changed")
  save(p, cfg)
  return cfg


def worker(job):
  cv2.setNumThreads(1)
  group, key, cases = job
  csv, raw = outputs(group, key)
  if csv.exists() and raw.exists():
    rows = read(csv)
    if [(int(r["seed"]), r["method"]) for r in rows] != [
      (t.seed, m) for t in cases for m in TITLES
    ]:
      raise ValueError("Partial ranking runs")
    return len(rows)
  rows = []
  frames = {}
  dual = group in ("shelf", "plain")
  if not dual:
    p, _ = paths("main", group, key)
    with np.load(p, allow_pickle=False) as f:
      first = [(f[f"rgb_{j}"], f[f"z_{j}"]) for j in range(len(cases))]
  with PairBench() if dual else Bench() as b:
    for i, t in enumerate(cases):
      feed = b.photograph(t) if dual else first[i]
      for method in TITLES:
        d = run(b, t, method, feed, record=True)
        r = d["info"]
        if r["feed"] != digest(*feed):
          raise ValueError("Sensor mismatch")
        tag = f"{i}_{method}"
        frames[tag + "_actions"] = np.array(d["actions"], "f4")
        frames[tag + "_fields"] = np.array(d["fields"], "f4")
        frames[tag + "_d"] = np.stack(
          [np.concatenate(([v[0] * b.b.dt], v[2], v[5], v[6])) for v in b.b.records]
        ).astype("f4")
        for j, packet in enumerate(d["packets"] if dual else [d]):
          if "scoremap" in packet:
            frames[f"{tag}_decision{j}"] = np.array(
              [packet["scoremap"]["index"], packet["scoremap"]["raw_index"]]
            )
          if j:
            frames[f"{tag}_second"] = packet["rgb"]
        rows.append(
          dict(
            split=group,
            shard=key,
            idx=i,
            init=31,
            actions_hash=digest(frames[tag + "_actions"]),
            **r,
          )
        )
  raw_save(raw, frames)
  table(csv, rows)
  return len(rows)


def main():
  a = argparse.ArgumentParser(description=__doc__)
  a.add_argument("--workers", type=int, choices=range(1, 5), default=2)
  opts = a.parse_args()
  cfg = prep()
  tasks = jobs()
  start = time.monotonic()
  count = 0
  with ProcessPoolExecutor(max_workers=opts.workers) as pool:
    for i, task in enumerate(as_completed([pool.submit(worker, t) for t in tasks]), 1):
      count += task.result()
      if i % 4 == 0:
        print(
          i,
          len(tasks),
          count,
          cfg["trials"],
          round(time.monotonic() - start, 1),
          flush=True,
        )
  hashes = {}
  results = {"single": [], "pair": []}
  for tag, key, g in tasks:
    idx, data = outputs(tag, key)
    results["pair" if tag in ("plain", "shelf") else "single"].extend(read(idx))
    for p in (idx, data):
      hashes[p.relative_to(ROOT).as_posix()] = fingerprint(p)
  for s, v in results.items():
    f = ROOT / (s + ".csv")
    table(f, v)
    hashes[f.name] = fingerprint(f)
  save(ROOT / "manifest.json", hashes)
  assert count == cfg["trials"]
  print("finished", count, flush=True)


if __name__ == "__main__":
  main()
