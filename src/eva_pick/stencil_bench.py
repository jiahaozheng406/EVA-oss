"""Paired, blinded target-camera task. Swap and missing-template trials are reported separately."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

from . import HERE, OUT
from .dataset import fingerprint, load, raw_save, read, save, table
from .deploy import model_file
from .episode import digest
from .stencil import KITS, MIN_OVERLAP, ORIGINAL, TITLES, StencilBench, kit

ROOT = OUT / "templates"
GROUPS = {
  "pattern": (6310000, 12, "normal"),
  "pattern_move": (6410000, 6, "combined"),
  "pattern_light": (6510000, 6, "light"),
}
METHODS = tuple(TITLES)
SWAPS = 3


def groups():
  return [
    (s, i, [kit(base + 5000 * i + n, i, noise) for n in range(num)])
    for s, (base, num, noise) in GROUPS.items()
    for i in range(len(KITS))
  ]


def worker(job):
  s, i, cases = job
  cv2.setNumThreads(1)
  name = f"{s}_{i}"
  out = ROOT / "data" / f"{name}.npz"
  idx = ROOT / "records" / f"{name}.csv"
  counter = ROOT / "counter" / f"{name}.csv"
  extra = s == "pattern"
  if out.exists() and idx.exists() and (not extra or counter.exists()):
    if [(int(r["seed"]), r["method"]) for r in read(idx)] != [
      (c.seed, m) for c in cases for m in METHODS
    ]:
      raise ValueError("Incomplete group")
    return len(read(idx))
  data = {}
  rows = []
  changes = []
  with StencilBench() as b:
    for j, c in enumerate(cases):
      f, goal = b.observe(c)
      data[f"{j}_rgb"], data[f"{j}_z"] = f
      data[f"{j}_target"] = goal
      for k in METHODS:
        d = b.run(c, k, (f, goal), record=True)
        r = d["info"]
        assert r["source_feed"] == digest(*f) and r["feed"] == digest(*f, goal)
        actions = np.asarray(d["actions"], dtype="f4")
        tag = f"{j}_{k}"
        data[tag + "_actions"] = actions
        data[tag + "_d"] = np.stack(
          [np.r_[v[0] * b.b.dt, v[2], v[5], v[6]] for v in b.b.records]
        ).astype("f4")
        data[tag + "_slots"] = np.array(
          (d["guide"]["match"] or {}).get("slots", []), "f4"
        )
        if d["packets"] and d["packets"][-1].get("post") is not None:
          data[tag + "_placed"] = d["packets"][-1]["post"]
        rows.append(
          dict(
            split=s,
            shard=i,
            idx=j,
            init=31,
            first_four=digest(actions[:4]),
            positions=digest(actions),
            **r,
          )
        )
        if k != "outline" or not extra or j >= SWAPS:
          continue
        flipped = kit(c.seed, i, flip=True)
        f2, g2 = b.observe(flipped)
        assert digest(*f2) == r["source_feed"] and digest(g2) != r["goal_feed"]
        d2 = b.run(flipped, k, (f2, g2), record=True)
        a2 = np.asarray(d2["actions"], dtype="f4")
        data[f"{j}_swap"] = g2
        data[f"{j}_swap_actions"] = a2
        f3, g3 = b.observe(c, missing=True)
        assert digest(*f3) == r["source_feed"] and digest(g3) != r["goal_feed"]
        d3 = b.run(c, k, (f3, g3), record=True)
        data[f"{j}_partial"] = g3
        changes.append(
          dict(
            seed=c.seed,
            shard=i,
            source=r["source_feed"],
            goal=r["goal_feed"],
            alt=digest(g2),
            primary=r["state"],
            swapped=d2["info"]["state"],
            withheld=d3["info"]["state"],
            prefix=int(
              len(actions) >= 4 and len(a2) >= 4 and np.array_equal(actions[:4], a2[:4])
            ),
            reroute=int(
              len(actions) > 5
              and len(a2) > 5
              and not np.allclose(actions[5, :6], a2[5, :6])
            ),
            both=int(r["success"] and d2["info"]["success"]),
            no_action=int(d3["info"]["n"] == 0 and d3["info"]["state"] == "template"),
          )
        )
  raw_save(out, data)
  table(idx, rows)
  if changes:
    table(counter, changes)
  return len(rows)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--workers", type=int, choices=range(1, 5), default=3)
  a = p.parse_args()
  jobs = groups()
  n = sum(len(g) for s, i, g in jobs)
  assert len({c.seed for s, i, g in jobs for c in g}) == n
  spec = dict(
    scenes=n,
    runs=n * len(METHODS),
    actors=list(METHODS),
    extra=2 * SWAPS * len(KITS),
    coverage=MIN_OVERLAP,
    test="Two same-area objects with different silhouettes. Target poses measured in a separate RGB image. Both placements must satisfy the dual benchmark and the overhead silhouette check. Two target-only interventions per designated source outside the main tally.",
    weights={
      model_file(k).relative_to(OUT).as_posix(): fingerprint(model_file(k))
      for k in ORIGINAL.values()
      if model_file(k)
    },
    code={
      k: fingerprint(HERE / (k + ".py"))
      for k in (
        "stencil",
        "stencil_bench",
        "pair",
        "pair_scene",
        "layout",
        "bare",
        "world",
        "objects",
        "deploy",
        "policy",
        "control",
        "features",
        "registration",
        "vision",
      )
    },
  )
  cfg = ROOT / "protocol.json"
  if cfg.exists() and load(cfg) != spec:
    raise ValueError("Different target study")
  save(cfg, spec)
  save(
    ROOT / "scenes.json",
    [dict(split=s, index=i, scenes=[c.data() for c in g]) for s, i, g in jobs],
  )
  hashes = {}
  start = time.monotonic()
  n = 0
  with ProcessPoolExecutor(max_workers=a.workers) as pool:
    for f in as_completed([pool.submit(worker, t) for t in jobs]):
      n += f.result()
      print(n, spec["runs"], round(time.monotonic() - start, 1), flush=True)
  rows = []
  extra = []
  for s, i, g in jobs:
    name = f"{s}_{i}"
    idx = ROOT / "records" / f"{name}.csv"
    counter = ROOT / "counter" / f"{name}.csv"
    out = ROOT / "data" / f"{name}.npz"
    rows += read(idx)
    files = [idx, out]
    if s == "pattern":
      extra += read(counter)
      files.append(counter)
    for k in files:
      hashes[k.relative_to(ROOT).as_posix()] = fingerprint(k)
  assert n == spec["runs"] and len(extra) * 2 == spec["extra"]
  table(ROOT / "results.csv", rows)
  table(ROOT / "switches.csv", extra)
  save(
    ROOT / "switches.json",
    dict(
      scenes=len(extra),
      **{
        k: sum(int(x[k]) for x in extra)
        for k in ("prefix", "reroute", "both", "no_action")
      },
    ),
  )
  for f in (
    "protocol.json",
    "results.csv",
    "scenes.json",
    "switches.csv",
    "switches.json",
  ):
    hashes[f] = fingerprint(ROOT / f)
  save(ROOT / "manifest.json", hashes)


if __name__ == "__main__":
  main()
