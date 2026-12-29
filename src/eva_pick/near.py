"""Paired close-spacing experiment independent of the single shelf failure."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace

import cv2
import numpy as np

from . import HERE, OUT
from .clearance import EXTRA, LIMIT, ClearBench
from .dataset import fingerprint, load, raw_save, read, save, table
from .deploy import model_file, policy
from .episode import digest
from .pair import PairBench
from .shelf import PAIRS, pantry
from .vision import rot

ROOT = OUT / "clearance"
GAPS = (0.8, 2.0, 5.0, 18.0)
ACTORS = ("mix", "clear", "rule_active", "clear_rule")
ORIGINAL = {"clear": "mix", "clear_rule": "rule_active"}


def polygon(c):
  a = c.item
  return (
    np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    * [a.width / 2, a.length / 2]
  ) @ rot(c.yaw).T


def gap_fn(a, b):
  """Signed distance on the separated half-line, for scene generation only."""
  A = polygon(a).astype("f4")
  B = polygon(b).astype("f4")
  if a.reference == 7:

    def circle(v):
      return -cv2.pointPolygonTest(B, tuple(map(float, -v)), True) - a.item.width / 2

    return circle

  def rectangles(v):
    C = (B + v).astype("f4")
    if cv2.intersectConvexConvex(A, C)[0] > 0:
      return -1.0
    return min(
      -cv2.pointPolygonTest(p, tuple(map(float, point)), True)
      for p, q in ((A, C), (C, A))
      for point in q
    )

  return rectangles


def close_task(seed, index, distance):
  if not 0 <= index < len(PAIRS) or distance not in GAPS:
    raise ValueError("Bad shelf spacing")
  raw = pantry(seed, index)
  rng = np.random.default_rng(seed + 821)
  first = raw.items[0].x < raw.items[1].x
  fn = gap_fn(*raw.items)
  for _ in range(80):
    w = np.deg2rad(rng.uniform(29.0, 42.0))
    direction = np.array([np.cos(w), -np.sin(w)]) * (1 if first else -1)
    lo, hi = 0.0, 200.0
    for step in range(24):
      mid = 0.5 * (lo + hi)
      if fn(mid * direction) < distance:
        lo = mid
      else:
        hi = mid
    vec = direction * hi
    center = rng.uniform([-219.0, -173.0], [-208.0, -167.0])
    places = [center - vec * 0.5, center + vec * 0.5]
    if not all(242.0 < np.linalg.norm(p) < 306.0 for p in places):
      continue
    if not all(
      np.abs(polygon(c) + p - [-240.0, -170.0]).max(axis=0)[1] < 107.0
      for c, p in zip(raw.items, places)
    ):
      continue
    if abs(fn(vec) - distance) > 0.002:
      raise ValueError("Incorrect separation")
    result = tuple(
      replace(c, x=float(p[0]), y=float(p[1])) for c, p in zip(raw.items, places)
    )
    return replace(raw, items=result)
  raise ValueError((seed, index, distance))


def batches():
  return [
    (
      i,
      [
        (close_task(5510000 + 5000 * i + j * 200 + k, i, g), g)
        for j, g in enumerate(GAPS)
        for k in range(4)
      ],
    )
    for i in range(len(PAIRS))
  ]


def run(job):
  cv2.setNumThreads(1)
  index, cases = job
  p = ROOT / "data" / f"{index}.npz"
  f = ROOT / "records" / f"{index}.csv"
  if p.exists() and f.exists():
    rows = read(f)
    assert [(int(r["seed"]), r["method"]) for r in rows] == [
      (c.seed, m) for c, g in cases for m in ACTORS
    ]
    return len(rows)
  data = {}
  rows = []
  with PairBench() as base, ClearBench() as shield:
    for i, (task, gap) in enumerate(cases):
      feed = base.photograph(task)
      data[f"rgb_{i}"], data[f"z_{i}"] = feed
      for method in ACTORS:
        b = shield if method in ORIGINAL else base
        actor = policy(ORIGINAL.get(method, method), verify=False)
        d = b.run(task, actor, feed, record=True)
        r = d["info"]
        assert digest(*feed) == r["feed"]
        r["method"] = method
        r.setdefault("gap_mm", None)
        r.setdefault("cleared", 0)
        r.setdefault("straight_s", 0.0)
        r.setdefault("lateral_mm", None)
        raw = np.array(d["actions"], "f4")
        data[f"{i}_{method}_actions"] = raw
        data[f"{i}_{method}_d"] = np.stack(
          [np.concatenate(([v[0] * b.b.dt], v[2], v[5], v[6])) for v in b.b.records]
        ).astype("f4")
        rows.append(
          dict(
            split="near",
            shard=index,
            idx=i,
            init=31,
            true_gap=gap,
            first_three=digest(raw[:3]),
            **r,
          )
        )
  raw_save(p, data)
  table(f, rows)
  return len(rows)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--workers", type=int, choices=range(1, 4), default=2)
  a = p.parse_args()
  jobs = batches()
  assert len(set(c.seed for i, g in jobs for c, v in g)) == 96
  protocol = dict(
    scenes=96,
    runs=384,
    gaps=list(GAPS),
    actors=list(ACTORS),
    limit=LIMIT,
    extra=EXTRA,
    checkpoint=fingerprint(model_file("mix")),
    original_case="4635006 is an excluded development example, never pooled with these results.",
    code={
      k: fingerprint(HERE / (k + ".py"))
      for k in ("near", "clearance", "pair", "pair_scene", "shelf", "bare", "deploy")
    },
  )
  path = ROOT / "protocol.json"
  if path.exists() and load(path) != protocol:
    raise ValueError("Different guard protocol")
  save(path, protocol)
  save(
    ROOT / "scenes.json",
    [dict(index=i, gap=v, scene=c.data()) for i, g in jobs for c, v in g],
  )
  start = time.monotonic()
  n = 0
  with ProcessPoolExecutor(max_workers=a.workers) as pool:
    for x in as_completed([pool.submit(run, j) for j in jobs]):
      n += x.result()
      print(n, protocol["runs"], round(time.monotonic() - start, 1), flush=True)
  digests = {}
  rows = []
  for j, g in jobs:
    f = ROOT / "records" / f"{j}.csv"
    rows += read(f)
    for file in (f, ROOT / "data" / f"{j}.npz"):
      digests[file.relative_to(ROOT).as_posix()] = fingerprint(file)
  assert len(rows) == protocol["runs"]
  table(ROOT / "results.csv", rows)
  for k in ("results.csv", "protocol.json", "scenes.json"):
    digests[k] = fingerprint(ROOT / k)
  save(ROOT / "manifest.json", digests)


if __name__ == "__main__":
  main()
