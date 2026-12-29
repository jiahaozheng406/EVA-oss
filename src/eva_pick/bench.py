"""Paired, fixed-protocol MuJoCo rollouts. Python -m eva_pick.bench --workers 3."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from importlib.metadata import version

import cv2
import numpy as np

from . import HERE, OUT
from .dataset import (
  DATA,
  SPLITS,
  blocks,
  fingerprint,
  load,
  raw_save,
  read,
  save,
  table,
)
from .episode import Bench, digest
from .objects import ID, NOVEL, SCALES, scene
from .policy import KEYS, SEEDS, actor, base, checked

ROOT = OUT / "paired"
ORDINARY = ("known", "new_shape", "new_size")
STRESS = ("light", "payload", "drift", "slide", "combined")
SPLIT = ORDINARY + STRESS + ("reject",)
REPEATS = ("known", "new_shape", "combined")
STUDIES = ("main", "repeat", "counter")
COMMON = (*KEYS, "bc_active", "center")
PIN = (
  "__init__",
  "objects",
  "world",
  "plant",
  "vision",
  "control",
  "episode",
  "registration",
  "feedback",
  "policy",
  "features",
  "dataset",
  "bench",
)
POINTS = ("actions", "raw", "states", "fields", "encoder", "times")


def groups(split):
  if split in SPLITS:
    return blocks(split)
  if split == "counter":
    categories = ("parcel", "tag", "tin", "twin")
    return [
      (
        split,
        f"{k}_{int(s * 1000)}",
        [
          replace(scene(2510000 + i * 5000 + j * 200 + n, k, s), code=code)
          for n in range(3)
          for code in range(3)
        ],
      )
      for i, k in enumerate(categories)
      for j, s in enumerate(SCALES)
    ]
  first = {"drift": 2210000, "slide": 2310000, "combined": 2410000}[split]
  return [
    (
      split,
      f"{i:02d}_{k}_{int(round(s * 1000)):04d}",
      [scene(first + i * 5000 + j * 200 + n, k, s, split) for n in range(2)],
    )
    for i, k in enumerate((*ID, *NOVEL))
    for j, s in enumerate(SCALES)
  ]


def jobs(study):
  if study == "counter":
    return groups("counter")
  if study == "repeat":
    return [(s, k, c[:1]) for d in REPEATS for s, k, c in groups(d)]
  return [j for s in SPLIT for j in groups(s)]


def methods(study, split):
  if study == "counter":
    return [("active", 31)]
  if study == "repeat":
    return [(m, n) for n in SEEDS[1:] for m in ("bc", "act", "act_fk", "active")]
  more = ()
  if split in ORDINARY:
    more = ("act_block", "act_first", "plain_block")
  if split in ("drift", "slide", "combined"):
    more = ("registered", "inhand", "late", "wait")
  return [(m, 31) for m in COMMON + more]


def setup(study):
  todo = jobs(study)
  methods_used = {s: methods(study, s) for s, key, group in todo}
  root = ROOT / study
  policy = {
    p.relative_to(OUT).as_posix(): fingerprint(p)
    for v in methods_used.values()
    for name, n in v
    if base(name)
    for p in [checked(name, n)]
  }
  rows = [dict(split=s, shard=k, **c.data()) for s, k, group in todo for c in group]
  excluded = {
    c.seed for d in ("fit", "valid", "dev") for _, _, g in blocks(d) for c in g
  }
  assert not any(r["seed"] in excluded for r in rows)
  assert len(set(r["seed"] for r in rows)) * (3 if study == "counter" else 1) == len(
    rows
  )
  protocol = dict(
    study=study,
    initialization="31 fixed before test; 47,73 on same stratified scene subset only",
    scenes=len(rows),
    runs=sum(len(group) * len(methods_used[s]) for s, k, group in todo),
    methods=methods_used,
    models=policy,
    code={p.name: fingerprint(p) for name in PIN for p in [HERE / (name + ".py")]},
    libraries={k: version(k) for k in ("mujoco", "numpy", "onnxruntime", "scipy")},
    opencv=cv2.__version__,
    criteria="Three seals, lift, correct underside label, no collision / break / saturation / joint or solver fault, settled on tray, height within 2 mm, tilt <3 deg, translational speed <10 mm/s, center <=6 mm, heading <=5 deg. Negative class is reported as pre-contact rejection separately.",
    archived="Identical first top RGB-D for all methods. Extra images for watch/relocalization. d: 50Hz t,six q,object xyz+wxyz,3 seals+3 N, q in radians, positions m. policy [actions] radians+valve. No access to terminal images at decision time.",
    training={p: fingerprint(DATA / p / "manifest.json") for p in ("fit", "valid")},
  )
  path = root / "protocol.json"
  if path.exists():
    import json

    if load(path) != json.loads(json.dumps(protocol)):
      raise ValueError(
        "Existing protocol or weights have changed. Choose a fresh experiment directory."
      )
    if [str(r["seed"]) for r in rows] != [r["seed"] for r in read(root / "scenes.csv")]:
      raise ValueError("Scene identity changed")
  else:
    table(root / "scenes.csv", rows)
    save(path, protocol)
  return todo, protocol


def paths(study, split, key):
  p = ROOT / study / split
  return p / "data" / (key + ".npz"), p / "records" / (key + ".csv")


def single(study, job):
  cv2.setNumThreads(1)
  split, key, group = job
  runs = methods(study, split)
  payload, index = paths(study, split, key)
  if index.exists() and payload.exists():
    rows = read(index)
    expected = [(c.seed, c.code, m, n) for c in group for m, n in runs]
    if [
      (int(r["seed"]), int(r["route_expected"]), r["method"], int(r["init"]))
      for r in rows
    ] != expected:
      raise ValueError("Scene / policy mismatch " + str(index))
    return len(rows), split
  rows = []
  arr = {}
  with Bench() as bench:
    for i, c in enumerate(group):
      feed = bench.photograph(c)
      arr[f"rgb_{i}"], arr[f"z_{i}"] = feed
      for m, n in runs:
        data = bench.run(c, actor(m, n), feed, record=True)
        r = data["info"]
        if r["feed"] != digest(*feed):
          raise AssertionError("Sensor mutation")
        b = bench.b
        tag = f"{i}_{m}_{n}"
        for a in POINTS:
          arr[tag + "_" + a] = np.asarray(data[a], "f4")
        if r["active_feed"] != r["feed"]:
          arr[f"second_rgb_{i}"] = data["rgb"]
          arr[f"second_z_{i}"] = data["depth"]
        arr[tag + "_d"] = np.stack(
          [np.concatenate(([e[0] * b.dt], e[2], e[5], e[6])) for e in b.records]
        ).astype("f4")
        if data["read"] is not None:
          arr[tag + "_reader"] = cv2.imencode(
            ".png", data["read"][:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]
          )[1]
        rows.append(
          dict(
            split=split,
            shard=key,
            idx=i,
            init=n,
            actions_hash=digest(arr[tag + "_actions"]),
            first4=digest(arr[tag + "_actions"][:4]),
            **r,
          )
        )
  raw_save(payload, arr)
  table(index, rows)
  return len(rows), split


def finish(study):
  root = ROOT / study
  hashes = {}
  all_rows = []
  for s, key, cases in jobs(study):
    arr, path = paths(study, s, key)
    rows = read(path)
    if len(rows) != len(cases) * len(methods(study, s)):
      raise ValueError(path)
    all_rows.extend(rows)
    for p in (arr, path):
      hashes[p.relative_to(root).as_posix()] = fingerprint(p)
  for p in (root / "protocol.json", root / "scenes.csv"):
    hashes[p.name] = fingerprint(p)
  if len(all_rows) != load(root / "protocol.json")["runs"]:
    raise ValueError("Missing runs")
  table(root / "results.csv", all_rows)
  hashes["results.csv"] = fingerprint(root / "results.csv")
  save(root / "manifest.json", hashes)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--study", choices=STUDIES, default="main")
  parser.add_argument("--workers", type=int, choices=range(1, 7), default=3)
  args = parser.parse_args()
  todo, spec = setup(args.study)
  start = time.perf_counter()
  n = 0
  print(
    args.study,
    spec["scenes"],
    "scenes",
    spec["runs"],
    "rollouts",
    len(todo),
    "shards",
    flush=True,
  )
  with ProcessPoolExecutor(max_workers=args.workers) as pool:
    futures = [pool.submit(single, args.study, j) for j in todo]
    for i, f in enumerate(as_completed(futures), 1):
      rows, split = f.result()
      n += rows
      if i % 3 == 0 or i == len(todo):
        print(
          split,
          i,
          len(todo),
          n,
          spec["runs"],
          round(time.perf_counter() - start, 1),
          flush=True,
        )
  finish(args.study)
  print("finished", args.study, n, flush=True)


if __name__ == "__main__":
  main()
