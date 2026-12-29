"""Controller-only local timing on common recorded observations (no physics/GL)."""

import argparse
import gc
import platform
import random
import sys
import time

import cv2
import numpy as np

from . import OUT
from .bench import ORDINARY, groups, paths
from .control import Command, Inputs
from .dataset import read, save, table
from .deploy import policy
from .vision import choose, observe

SUITE = ("geometry", "wrist", "bc", "act", "act_fk", "act_block")
RANDOM = 150719


def packets():
  for split in ORDINARY:
    for group, key, g in groups(split):
      path, idx = paths("main", group, key)
      rows = read(idx)
      passes = [r for r in rows if r["method"] == "act_fk" and int(r["success"])]
      if not passes:
        continue
      cindex = int(passes[0]["idx"])
      c = g[cindex]
      with np.load(path, allow_pickle=False) as data:
        rgb = data["rgb_" + str(cindex)]
        z = data["z_" + str(cindex)]
        tag = f"{cindex}_act_fk_31_"
        positions = data[tag + "encoder"]
        bottom = cv2.imdecode(data[tag + "reader"], cv2.IMREAD_COLOR)[:, :, ::-1]
        before = observe(rgb, z)
        ctx = Inputs.start(before, choose(before), Command.of(c))
        nxt = ctx.reveal(int(passes[0]["route"]), bottom)
        yield c.seed, [ctx] * 4 + [nxt] * 4, positions


def perform(p, ctx, enc):
  a = time.thread_time_ns()
  t = time.perf_counter_ns()
  for j in range(8):
    p.next(ctx[j], j, enc[j])
  return (time.perf_counter_ns() - t) / 1.0e6, (time.thread_time_ns() - a) / 1.0e6


def main():
  args = argparse.ArgumentParser(description=__doc__)
  args.add_argument("--repetitions", type=int, default=3)
  n = args.parse_args().repetitions
  cv2.setNumThreads(1)
  order = random.Random(RANDOM)
  for _, ctx, enc in packets():
    for m in SUITE:
      p = policy(m)
      for k in range(5):
        perform(p, ctx, enc)
    break
  measurements = []
  for seed, x, q in packets():
    for j in range(n):
      names = list(SUITE)
      order.shuffle(names)
      for k, m in enumerate(names):
        p = policy(m, verify=False)
        gc.disable()
        try:
          wall, cpu = perform(p, x, q)
        finally:
          gc.enable()
        measurements.append(
          dict(seed=seed, method=m, repeat=j, order=k, wall_ms=wall, cpu_ms=cpu)
        )
  table(OUT / "latency" / "raw.csv", measurements)
  ids = {r["seed"] for r in measurements}
  results = {}
  for name in SUITE:
    times = [r for r in measurements if r["method"] == name]
    assert len(times) == len(ids) * n
    agg = {}
    for kind in ("wall_ms", "cpu_ms"):
      per_scene = [
        np.median([r[kind] for r in times if r["seed"] == sid]) for sid in ids
      ]
      agg[kind] = np.percentile(per_scene, [50, 95]).tolist()
    results[name] = agg
  save(
    OUT / "latency" / "metrics.json",
    dict(
      actors=results,
      repetitions=n,
      scenes=len(ids),
      why="Median and P95 over scenes, median of randomized repeated controller timings per scene. Eight decisions. Same precomputed image measurements and encoder inputs. Includes model feature construction, forward calls and temporal averaging or IK. Excludes model loading, detection, suction planning, servo and rendering. Not real-time deployment latency.",
      generator=RANDOM,
      python=sys.version.split()[0],
      platform=platform.system(),
      cpu=platform.processor(),
    ),
  )
  print(len(ids), results, flush=True)


if __name__ == "__main__":
  main()
