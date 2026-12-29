"""Controlled shape and scale sweep. The three branches share the same ACT.

A scene number selects a fixture. Each of the four fixtures has one fixed
camera-noise seed per view irrespective of object, size or planner.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace

import cv2
import numpy as np

from . import HERE, OUT
from .dataset import fingerprint, load, raw_save, read, save, table
from .deploy import model_file, policy
from .episode import Bench, digest
from .layout import hull
from .learned_grip import run as neural
from .objects import KINDS, NEG, scene
from .vision import NOMINAL, Reject, observe, rot

ROOT = OUT / "scale"
METHODS = ("center_act", "act_fk", "grasp_act")
SIZES = (0.84, 0.92, 1.0, 1.08, 1.16)
FIXTURES = (
  ((-221.0, -170.0, 0.0), (-224.0, 170.0, -16.0)),
  ((-223.0, -167.0, -15.0), (-213.0, 169.0, 18.0)),
  ((-215.0, -172.0, 17.0), (-221.0, 171.0, -22.0)),
  ((-227.0, -169.0, 25.0), (-220.0, 170.0, -17.0)),
)
BASE = 8110000


def code(k, j, v):
  return BASE + tuple(KINDS).index(k) * 1000 + j * 10 + v


def decode(sid):
  i, t = divmod(sid - BASE, 1000)
  j, v = divmod(t, 10)
  if not (0 <= i < len(KINDS) and j < len(SIZES) and v < len(FIXTURES)):
    raise ValueError("Invalid size fixture")
  return tuple(KINDS)[i], j, v


def specimen(sid):
  kind, j, v = decode(sid)
  a, b = FIXTURES[v]
  c = scene(BASE + 51000 + v, kind, SIZES[j])
  out = replace(
    c,
    x=a[0],
    y=a[1],
    yaw=a[2],
    dx=b[0],
    dy=b[1],
    heading=b[2],
    pressure=18.0,
    mass=120.0,
    code=1,
    paint=0,
    pitch=1 if not v % 2 else -1,
    task="reject" if kind in NEG else "puzzle",
  )
  for row in (a, b):
    extent = abs(
      hull(out.item, row[2]) + row[:2] - np.array([-240.0, 170.0 * np.sign(row[1])])
    ).max(axis=0)
    if np.any(extent > [167.0, 109.0]):
      raise ValueError(f"Off tray {sid} {extent}")
  return out


def execute(b, c, method, feed=None, record=False):
  if method == "grasp_act":
    return neural(b, c, method, feed, record=record)
  if method not in METHODS:
    raise ValueError("Invalid surface selector")
  actor = policy("act_fk")
  if method == "center_act":
    actor.name = "center"
  data = b.run(c, actor, feed, record=record)
  data["info"]["method"] = method
  return data


def jobs():
  return [
    (k, [code(k, j, v) for j in range(len(SIZES)) for v in range(len(FIXTURES))])
    for k in KINDS
  ]


def run(job):
  cv2.setNumThreads(1)
  k, ids = job
  file = ROOT / "records" / (k + ".csv")
  arr = ROOT / "raw" / (k + ".npz")
  if file.exists() and arr.exists():
    rows = read(file)
    assert [(int(r["seed"]), r["method"]) for r in rows] == [
      (sid, m) for sid in ids for m in METHODS
    ]
    return len(rows)
  outputs = {}
  rows = []
  with Bench() as bench:
    for i, sid in enumerate(ids):
      c = specimen(sid)
      _, j, v = decode(sid)
      f = bench.photograph(c)
      outputs[f"{sid}_rgb"], outputs[f"{sid}_depth"] = f
      try:
        o = observe(*f)
      except Reject:
        o = None
      for m in METHODS:
        d = execute(bench, c, m, f, True)
        info = d["info"]
        assert info["feed"] == digest(*f)
        info.update(sensor_seed=info["seed"], seed=sid)
        info.setdefault("vetoes", 0)
        g = d.get("grasp")
        coords = (
          o.project(g.cups)
          if o is not None and g is not None
          else np.full((3, 2), np.nan)
        )
        note = {
          f"cup{ii + 1}_{axis}": float(val) if np.isfinite(val) else None
          for ii, entry in enumerate(coords)
          for axis, val in zip(("x", "y"), entry)
        }
        if g is not None:
          geometric = c.item.usable((g.cups - [c.x, c.y]) @ rot(c.yaw))
          note["centers_inside"] = int(geometric.all())
        else:
          note["centers_inside"] = None
        rows.append(
          dict(
            split="reject" if k in NEG else "scale",
            shard=k,
            idx=i,
            fixture=v,
            size_index=j,
            init=31,
            width=c.item.width,
            length=c.item.length,
            object_height=c.item.height,
            radius=NOMINAL / o.pitch_mm if o else None,
            u=o.mass_center_px[0] if o else None,
            v=o.mass_center_px[1] if o else None,
            **note,
            **info,
          )
        )
        name = f"{sid}_{m}"
        outputs[name + "_action"] = np.asarray(d["actions"], dtype="f4")
        outputs[name + "_trace"] = np.stack(
          [np.r_[t[0] * bench.b.dt, t[2], t[5], t[6]] for t in bench.b.records]
        ).astype("f4")
  raw_save(arr, outputs)
  table(file, rows)
  return len(rows)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--workers", type=int, default=3, choices=range(1, 5))
  a = parser.parse_args()
  tasks = jobs()
  cases = [dict(id=sid, **specimen(sid).data()) for k, ids in tasks for sid in ids]
  spec = dict(
    scenes=len(cases),
    runs=len(cases) * len(METHODS),
    methods=list(METHODS),
    scales=list(SIZES),
    pose_sets=FIXTURES,
    design="Pose, pressure, mass, paint, camera noise, read angle and requested destination held fixed within each fixture. Shape changes also change footprint and height. Three selector branches share the same six-joint actor. Diagnostic group, not new iid camera seeds.",
    weights={
      q.relative_to(OUT).as_posix(): fingerprint(q)
      for q in (model_file("act_fk"), OUT / "grasp" / "rank.onnx")
    },
    code={
      k: fingerprint(HERE / (k + ".py"))
      for k in (
        "atlas",
        "grip",
        "learned_grip",
        "objects",
        "episode",
        "layout",
        "vision",
        "control",
        "world",
        "plant",
        "deploy",
        "features",
        "policy",
      )
    },
  )
  cfg = ROOT / "protocol.json"
  spec["pose_sets"] = [[list(x) for x in row] for row in FIXTURES]
  if cfg.exists() and load(cfg) != spec:
    raise ValueError("Different protocol")
  save(cfg, spec)
  table(ROOT / "scenes.csv", cases)
  n = 0
  start = time.monotonic()
  with ProcessPoolExecutor(max_workers=a.workers) as pool:
    for f in as_completed([pool.submit(run, j) for j in tasks]):
      n += f.result()
      print(n, spec["runs"], round(time.monotonic() - start, 1), flush=True)
  hashes = {}
  rows = []
  for k, ids in tasks:
    for path in (ROOT / "raw" / (k + ".npz"), ROOT / "records" / (k + ".csv")):
      hashes[path.relative_to(ROOT).as_posix()] = fingerprint(path)
    rows.extend(read(ROOT / "records" / (k + ".csv")))
  assert len(rows) == spec["runs"]
  table(ROOT / "results.csv", rows)
  for k in ("protocol.json", "scenes.csv", "results.csv"):
    hashes[k] = fingerprint(ROOT / k)
  save(ROOT / "manifest.json", hashes)


if __name__ == "__main__":
  main()
