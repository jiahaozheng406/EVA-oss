"""Single-arm, two-object fit/validation sets. Both halves remain in one split."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

from . import HERE, OUT
from .dataset import fingerprint, gather, load, raw_save, read, save, table
from .layout import arrange, feasible
from .pair import PairBench
from .pair_scene import DUOS, SIZES
from .policy import actor
from .vision import tiles

ROOT = OUT / "pairs"
FIT = (0, 1, 3, 4)
EXTRA = tuple(j for j in range(len(DUOS)) if j not in FIT)
PARTS = {
  "fit": (3110000, FIT, 24, "normal"),
  "valid": (3210000, FIT, 4, "normal"),
  "plain": (3310000, tuple(range(8)), 4, "normal"),
  "mix": (3410000, tuple(range(8)), 4, "combined"),
  "glare": (3510000, tuple(range(8)), 4, "light"),
  "offset": (3610000, tuple(range(8)), 4, "drift"),
}


def blocks(key):
  base, indices, counts, noise = PARTS[key]
  return [
    (
      key,
      f"{i:02d}_{int(round(scale * 1000))}",
      [arrange(base + i * 5000 + j * 500 + y, i, scale, noise) for y in range(counts)],
    )
    for i in indices
    for j, scale in enumerate(SIZES)
  ]


def snapshots(d):
  inputs = []
  for i, p in enumerate(d["packets"]):
    section = slice(8 * i, 8 * i + 8)
    t = np.asarray(d["times"][section], "f4")
    inputs.append(
      dict(
        seed=10 * d["info"]["seed"] + i,
        image=tiles(p["obs"], p["grasp"]),
        reader=cv2.resize(p["read"], (64, 64), interpolation=cv2.INTER_AREA),
        encoder=np.array(d["encoder"][section], "f4"),
        actions=np.array(d["actions"][section], "f4"),
        fields=np.array(d["fields"][section], "f4"),
        sample_times=t,
      )
    )
  return inputs


def raw(a, b, d, idx):
  for j, k in enumerate(d["packets"]):
    for key in ("rgb", "depth", "initial", "read", "post"):
      if k.get(key) is not None:
        a[f"{idx}_{j}_{key}"] = k[key]
  a[f"trace_{idx}"] = np.stack(
    [np.concatenate(([e[0] * b.dt], e[2], e[3], e[4], e[5], e[6])) for e in b.records]
  ).astype("f4")
  for key in ("actions", "states", "encoder", "fields", "times"):
    a[f"{key}_{idx}"] = np.asarray(d[key], "f4")


def record(job):
  cv2.setNumThreads(1)
  key, group, tasks = job
  root = ROOT / key
  base = root / "records" / (group + ".csv")
  raw_file = root / "camera" / (group + ".npz")
  path = root / "samples" / (group + ".npz")
  rows = []
  if base.exists() and raw_file.exists() and path.exists():
    rows = read(base)
    if [int(r["seed"]) for r in rows] != [t.seed for t in tasks]:
      raise ValueError(base)
  else:
    frames = {}
    data = []
    with PairBench() as bench:
      for i, t in enumerate(tasks):
        d = bench.run(t, actor("geometry"), record=True)
        rows.append(d["info"])
        raw(frames, bench.b, d, i)
        if d["info"]["success"]:
          data.extend(snapshots(d))
    raw_save(raw_file, frames)
    if not data:
      raise ValueError("No demonstrations")
    raw_save(path, {f: np.stack([v[f] for v in data]) for f in data[0]})
    table(base, rows)
  return key, group, len(rows), sum(int(r["success"]) for r in rows)


def combine(key):
  a = gather(key)
  extra = []
  for _, label, _ in blocks(key):
    with np.load(ROOT / key / "samples" / (label + ".npz"), allow_pickle=False) as f:
      extra.append(dict(f))
  merged = {k: np.concatenate([a[k], *[r[k] for r in extra]]) for k in a}
  assert len(np.unique(merged["seed"])) == len(merged["seed"])
  assert not np.any(merged["fields"][:, :4, 8:14])
  return merged


def manifest(key):
  out = ROOT / key
  rows = []
  ids = {}
  for _, label, tasks in blocks(key):
    p = out / "records" / (label + ".csv")
    data = read(p)
    assert [int(r["seed"]) for r in data] == [t.seed for t in tasks]
    rows.extend(data)
    for f in (p, out / "samples" / (label + ".npz"), out / "camera" / (label + ".npz")):
      ids[f.relative_to(out).as_posix()] = fingerprint(f)
  table(out / "index.csv", rows)
  ok = sum(int(x["success"]) for x in rows)
  save(
    out / "manifest.json",
    dict(
      attempted=len(rows),
      success=ok,
      moves=ok * 2,
      digests=ids,
      trace="time s, 20 qpos incl two free objects, 6 velocities, 6 torques, 6 connect flags, 3 loads (N)",
    ),
  )


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
  a = p.parse_args()
  todo = blocks("valid") + blocks("fit")
  assert all(feasible(t) for _, _, g in todo for t in g)
  cfg = dict(
    parts=PARTS,
    held_out_pairs=EXTRA,
    training_pairs=FIT,
    shapes=DUOS,
    sources={
      k: fingerprint(HERE / (k + ".py"))
      for k in ("pair_scene", "pair", "bare", "pair_data", "layout")
    },
    records=[t.data() for _, _, g in todo for t in g],
  )
  dest = ROOT / "collection.json"
  if dest.exists():
    if load(dest)["sources"] != cfg["sources"]:
      # A later interactive-only change must never append mixed-version batches.
      # If the original recording is complete, verify and reuse it as one unit.
      import json

      if load(dest)["records"] != json.loads(json.dumps(cfg["records"])):
        raise ValueError("Scene list changed; use a separate collection")
      for split in ("fit", "valid"):
        path = ROOT / split
        files = load(path / "manifest.json")["digests"]
        for name, digest in files.items():
          if fingerprint(path / name) != digest:
            raise ValueError("Invalid saved recording")
      print("Verified existing complete collection; no new samples written")
      return
  else:
    save(dest, cfg)
  start = time.perf_counter()
  with ProcessPoolExecutor(max_workers=a.workers) as pool:
    for done in as_completed([pool.submit(record, j) for j in todo]):
      print(*done.result(), round(time.perf_counter() - start, 1), flush=True)
  for part in ("valid", "fit"):
    manifest(part)


if __name__ == "__main__":
  main()
