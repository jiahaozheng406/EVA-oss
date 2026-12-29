"""Prospective retest of the entire trial lift on fresh, disjoint configurations."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace

import cv2
import numpy as np

from . import HERE, OUT
from .clearance import ClearBench
from .dataset import fingerprint, load, raw_save, read, save, table
from .deploy import model_file, policy
from .episode import digest
from .near import GAPS, close_task, gap_fn, polygon
from .near import ORIGINAL as STRAIGHT
from .pair import PairBench
from .precision import CAP_NM, ENGAGE_MM, GAIN, ORIGINAL, FineBench
from .shelf import PAIRS

ROOT = OUT / "tight"
GAPS_NEW = (0.65, 1.45, 3.2, 6.5, 15.0)
METHODS = ("mix", "clear", "trim", "fine", "rule_active", "fine_rule")
REPEAT = 6


def spacing(seed, index, gap):
  if gap in GAPS:
    return close_task(seed, index, gap)
  if not 0.5 <= gap <= 20:
    raise ValueError("Spacing outside target tray range")
  c = close_task(seed, index, min(GAPS, key=lambda x: abs(x - gap)))
  a, b = c.items
  lo = 0.0
  hi = 220.0
  fn = gap_fn(a, b)
  r = np.array([b.x - a.x, b.y - a.y])
  u = r / np.linalg.norm(r)
  for _ in range(25):
    mid = (lo + hi) / 2
    if fn(mid * u) < gap:
      lo = mid
    else:
      hi = mid
  d = hi * u
  centre = np.array([a.x + b.x, a.y + b.y]) * 0.5
  pts = [centre - 0.5 * d, centre + 0.5 * d]
  assert abs(fn(pts[1] - pts[0]) - gap) < 0.002
  for s, p in zip(c.items, pts):
    if not 239.0 < np.linalg.norm(p) < 308.0 or np.any(
      np.abs(polygon(s) + p - [-240.0, -170.0]).max(axis=0) > [166.0, 108.5]
    ):
      raise ValueError("Footprint would leave tray")
  return replace(
    c,
    items=tuple(replace(s, x=float(p[0]), y=float(p[1])) for s, p in zip(c.items, pts)),
  )


def jobs():
  for i in range(len(PAIRS)):
    for j, gap in enumerate(GAPS_NEW):
      cases = []
      invalid = []
      for k in range(100):
        seed = 5710000 + 5000 * i + 200 * j + k
        try:
          c = spacing(seed, i, gap)
        except ValueError as why:
          invalid.append([seed, str(why)])
          continue
        cases.append(c)
        if len(cases) == REPEAT:
          break
      assert len(cases) == REPEAT
      yield f"{i}_{j}", gap, cases, invalid


def worker(job):
  idx, gap, cases, _ = job
  cv2.setNumThreads(1)
  arr = ROOT / "raw" / f"{idx}.npz"
  tab = ROOT / "scores" / f"{idx}.csv"
  if tab.exists() and arr.exists():
    rows = read(tab)
    if [(int(r["seed"]), r["method"]) for r in rows] != [
      (c.seed, m) for c in cases for m in METHODS
    ]:
      raise ValueError("Partial group")
    return len(rows)
  data = {}
  records = []
  with PairBench() as ref, ClearBench() as clear, FineBench() as fine:
    for i, c in enumerate(cases):
      feed = ref.photograph(c)
      data[f"{i}_rgb"], data[f"{i}_depth"] = feed
      for method in METHODS:
        bench = fine if method in ORIGINAL else clear if method in STRAIGHT else ref
        fine.integrate = method != "trim"
        pname = ORIGINAL.get(method, STRAIGHT.get(method, method))
        p = policy(pname, verify=False)
        episode = bench.run(c, p, feed, record=True)
        info = episode["info"]
        assert info["feed"] == digest(*feed)
        for k, v in dict(
          cleared=0,
          gap_mm=None,
          straight_s=0.0,
          lateral_mm=None,
          bias_nm=0.0,
          bias_steps=0,
          proof_shift=None,
          proof_max=None,
        ).items():
          info.setdefault(k, v)
        info["method"] = method
        actions = np.asarray(episode["actions"], dtype="f4")
        records.append(
          dict(
            split="tight",
            shard=idx,
            idx=i,
            init=31,
            true_gap=gap,
            first_two=digest(actions[:2]),
            **info,
          )
        )
        data[f"{i}_{method}_actions"] = actions
        data[f"{i}_{method}_trace"] = np.stack(
          [np.r_[v[0] * bench.b.dt, v[2], v[5], v[6], v[4]] for v in bench.b.records]
        ).astype("f4")
  raw_save(arr, data)
  table(tab, records)
  return len(records)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--workers", type=int, choices=range(1, 5), default=3)
  a = p.parse_args()
  tasks = list(jobs())
  n = len(tasks) * REPEAT
  spec = dict(
    scenes=n,
    runs=n * len(METHODS),
    actors=list(METHODS),
    distances=list(GAPS_NEW),
    gain=GAIN,
    limit_nm=CAP_NM,
    gate=ENGAGE_MM,
    checkpoint=fingerprint(model_file("mix")),
    selection="Original 96-case near suite used to develop trim and fine only. Fresh object poses and spacings. Placement exclusions before rollout only. Task time excludes camera processing.",
    code={
      k: fingerprint(HERE / (k + ".py"))
      for k in (
        "precision",
        "tight",
        "near",
        "clearance",
        "pair",
        "pair_scene",
        "shelf",
        "bare",
        "deploy",
        "control",
        "vision",
      )
    },
  )
  cfg = ROOT / "protocol.json"
  if cfg.exists() and load(cfg) != spec:
    raise ValueError("Frozen study changed")
  save(cfg, spec)
  save(
    ROOT / "scenes.json",
    [
      dict(key=i, gap=g, excluded=x, cases=[c.data() for c in cases])
      for i, g, cases, x in tasks
    ],
  )
  rows = []
  hashes = {}
  start = time.monotonic()
  count = 0
  with ProcessPoolExecutor(max_workers=a.workers) as pool:
    for f in as_completed([pool.submit(worker, t) for t in tasks]):
      count += f.result()
      print(count, spec["runs"], round(time.monotonic() - start, 1), flush=True)
  for i, g, cases, x in tasks:
    for path in (ROOT / "scores" / (i + ".csv"), ROOT / "raw" / (i + ".npz")):
      hashes[path.relative_to(ROOT).as_posix()] = fingerprint(path)
    rows += read(ROOT / "scores" / (i + ".csv"))
  assert len(rows) == spec["runs"]
  table(ROOT / "results.csv", rows)
  for f in ("protocol.json", "results.csv", "scenes.json"):
    hashes[f] = fingerprint(ROOT / f)
  save(ROOT / "manifest.json", hashes)


if __name__ == "__main__":
  main()
