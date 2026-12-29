"""Fresh varied slopes and lighting. All six controllers receive the same initial RGB-D."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

from . import HERE, OUT
from .dataset import fingerprint, load, raw_save, read, save, table
from .deploy import model_file
from .episode import digest
from .incline import InclineBench
from .incline_model import ROOT
from .incline_optics import CORE, run
from .incline_scene import case
from .objects import ID, NOVEL

DEST = ROOT / "exposure"
METHODS = (
  "slope",
  "slope_adapt",
  "slope_check",
  "slope_stack",
  "slope_rule",
  "slope_check_rule",
)


def tasks():
  for i, k in enumerate(ID + NOVEL):
    for j, s in enumerate((0.94, 1.04)):
      cases = []
      for v in range(7):
        seed = 8810000 + i * 5000 + 300 * j + v
        noise = "light" if v < 5 else "normal"
        name = "recheck_light" if v < 5 else "recheck_normal"
        angle = (2.5, 4.5, 5.0, 7.5, 8.5, 2.5, 8.5)[v]
        c = case(seed, k, angle, None, s, noise)
        cases.append((name, c))
      yield f"{i:02d}_{j}", cases


def worker(job):
  cv2.setNumThreads(1)
  key, cases = job
  f = DEST / "records" / (key + ".csv")
  archive = DEST / "raw" / (key + ".npz")
  if f.exists() and archive.exists():
    out = read(f)
    assert [(int(r["seed"]), r["method"]) for r in out] == [
      (c.seed, m) for _, c in cases for m in METHODS
    ]
    return len(out)
  rows = []
  data = {}
  with InclineBench() as b:
    for j, (split, c) in enumerate(cases):
      feed = b.photograph(c)
      data[f"{j}_top"], data[f"{j}_depth"] = feed
      for m in METHODS:
        d = run(b, c, m, feed, True) if m in CORE else b.run(c, m, feed, True)
        info = d["info"]
        assert info["feed"] == digest(*feed)
        info.setdefault("vision_source", "rgb")
        info.setdefault("network_input", info["feed"])
        tag = f"{j}_{m}"
        data[tag + "_actions"] = np.asarray(d["actions"], "f4")
        data[tag + "_raw"] = np.asarray(d["raw"], "f4")
        data[tag + "_trace"] = np.stack(
          [np.r_[t[0] * b.b.dt, t[2], t[5], t[6]] for t in b.b.records]
        ).astype("f4")
        if "classified" in d:
          data[tag + "_classified"] = d["classified"]
        rows.append(dict(split=split, shard=key, idx=j, init=31, **info))
  raw_save(archive, data)
  table(f, rows)
  return len(rows)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--workers", type=int, choices=range(1, 5), default=2)
  a = p.parse_args()
  groups = list(tasks())
  cases = [dict(split=s, shard=k, **c.data()) for k, g in groups for s, c in g]
  assert len({c["seed"] for c in cases}) == len(cases)
  files = [
    model_file("act_fk"),
    OUT / "grasp" / "rank.onnx",
    OUT / "optics" / "segment.onnx",
    ROOT / "models" / "31" / "slope.onnx",
  ]
  spec = dict(
    scenes=len(cases),
    runs=len(cases) * len(METHODS),
    actors=list(METHODS),
    slope_adapter=True,
    weights={f.relative_to(OUT).as_posix(): fingerprint(f) for f in files},
    code={
      n: fingerprint(HERE / (n + ".py"))
      for n in (
        "incline_check",
        "incline_optics",
        "incline",
        "incline_model",
        "incline_scene",
        "incline_vision",
        "photometry",
        "control",
        "world",
        "plant",
        "features",
        "vision",
        "deploy",
        "grip",
        "objects",
      )
    },
    note="Re-evaluation using fresh positions, angles, scales and illuminants. Only a marker-quality failure may invoke image reclassification. No retries after action execution; identical sensor inputs across methods.",
  )
  cfg = DEST / "protocol.json"
  if cfg.exists() and load(cfg) != spec:
    raise ValueError("Recheck protocol changed")
  save(cfg, spec)
  table(DEST / "scenes.csv", cases)
  start = time.monotonic()
  count = 0
  with ProcessPoolExecutor(max_workers=a.workers) as pool:
    for f in as_completed([pool.submit(worker, j) for j in groups]):
      count += f.result()
      print(count, spec["runs"], round(time.monotonic() - start, 1), flush=True)
  rows = []
  hashes = {}
  for key, _ in groups:
    idx = DEST / "records" / (key + ".csv")
    rows.extend(read(idx))
    for p in (idx, DEST / "raw" / (key + ".npz")):
      hashes[p.relative_to(DEST).as_posix()] = fingerprint(p)
  assert count == spec["runs"] == len(rows)
  table(DEST / "results.csv", rows)
  for k in ("scenes.csv", "results.csv", "protocol.json"):
    hashes[k] = fingerprint(DEST / k)
  save(DEST / "manifest.json", hashes)


if __name__ == "__main__":
  main()
