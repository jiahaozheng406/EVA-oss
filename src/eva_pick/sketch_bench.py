"""Fixed, image-registered reorientation benchmark, plus pre-action stops.

Every trial in the positive pool counts, even when an irregular drawing
does not admit a seal or the visual target is too ambiguous. No sampling
based on an algorithm's results or on a geometric grasp oracle.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

from . import HERE, OUT
from .dataset import fingerprint, load, raw_save, read, save, table
from .deploy import model_file
from .episode import digest
from .sketch import OPTIONS, DrawingBench
from .sketch_scene import arrange, grid

ROOT = OUT / "sketch"
BANDS = {
  "small": (6.0, 29.0),
  "medium": (35.0, 55.0),
  "wide": (60.0, 80.0),
  "quarter": (85.0, 108.0),
}
COUNT = 30
CHECK = 12
RECHECK = (47, 73)
START = 9530000
DATA = (
  "sketch",
  "sketch_bench",
  "sketch_scene",
  "stencil",
  "pair",
  "pair_scene",
  "plant",
  "bare",
  "deploy",
  "policy",
  "grip",
  "learned_grip",
  "model",
  "features",
  "vision",
  "world",
  "layout",
  "control",
  "registration",
)


def string(a):
  return "".join(map(str, a.ravel()))


def novel(rng, n, hole, coating):
  a = np.ones((9, 9), dtype=int)
  y, x = np.ogrid[-4:5, -4:5]
  if hole:
    j, k = rng.integers(3, 6, 2)
    a[j : j + 2, k : k + 2] = 0
  # Choose exposed cells one at a time. Keep a connected footprint,
  # never check the suction head, placement or loaded motion here.
  weights = rng.uniform(0.5, 1.4, 4)
  pref = (x * x + y * y + 1) * weights[2 * (y > 0).astype(int) + (x > 0).astype(int)]
  while a.sum() > n:
    nb = cv2.filter2D(
      a.astype("u1"),
      -1,
      np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.float32),
      borderType=cv2.BORDER_CONSTANT,
    )
    prob = pref * (a != 0) * (nb < 4)
    for i in np.argsort(-prob.ravel() * rng.exponential(size=81)):
      i = int(i)
      if prob.flat[i] == 0:
        raise ValueError("No removable grid cell")
      a.flat[i] = 0
      if cv2.connectedComponents(a.astype("u1"), connectivity=4)[0] == 2:
        break
      a.flat[i] = 1
  if coating:
    # Short strip along a visible face, not necessarily at a corner.
    points = np.argwhere(a)
    u, v = points[int(rng.integers(len(points)))]
    if rng.integers(2):
      a[u, max(0, v - 1) : v + 2] *= 2
    else:
      a[max(0, u - 1) : u + 2, v] *= 2
  return string(a)


def recipes():
  all_cases = []
  for k, (group, (lo, hi)) in enumerate(BANDS.items()):
    for j in range(COUNT):
      sid = START + k * 1000 + j
      rng = np.random.default_rng(sid + 1735)
      n = int(rng.integers(54, 68))
      drawings = [
        novel(rng, n, (i + j) % 5 == 0, (j + i * 2) % 6 == 0) for i in range(2)
      ]
      u = float(rng.choice([10.5, 11.0, 11.5, 12.0, 12.5, 13.0]))
      # Identical nominal area for the two shapes. Reorientation and
      # assignment must come from the images, not the size ordering.
      turns = rng.uniform(lo, hi, 2) * rng.choice([-1, 1], 2)
      req = dict(
        seed=sid,
        drawings=drawings,
        turns=np.round(turns, 2).tolist(),
        units=[u, u],
        heights=rng.integers(27, 44, 2).tolist(),
        noise="light" if j % 3 == 2 else "normal",
      )
      # Projection and tray bounds depend on the contour and angle. Fit
      # large pieces with one common pitch before freezing any controller;
      # never discard a scene or rerun a failed attempt.
      for pitch in np.arange(u, 9.99, -0.5):
        req["units"] = [float(pitch)] * 2
        try:
          arrange(**req)
        except ValueError as exc:
          if "无法同时放入" not in str(exc):
            raise
          continue
        break
      else:
        raise ValueError("Cannot fit this grid pair")
      all_cases.append(dict(split=group, idx=j, requested_pitch=u, request=req))
  for k, group in enumerate(("ribbon", "ambiguous")):
    for j in range(CHECK):
      sid = START + (k + 4) * 1000 + j
      rng = np.random.default_rng(sid + 1735)
      pic = novel(rng, 61, False, False)
      # Three cells across (<= 39 mm) is less than the smallest width of
      # the three-cup triangle plus two lip radii. A complete seal is impossible.
      thin = np.zeros((9, 9), int)
      thin[3:6] = 1
      drawings = [pic, string(thin)] if k == 0 else [pic, pic]
      d = float(rng.uniform(12.0, 32.0))
      req = dict(
        seed=sid,
        drawings=drawings,
        turns=[d, -d],
        units=[12.0, 12.0],
        heights=[36.0, 36.0],
        first=j % 2,
      )
      all_cases.append(dict(split=group, idx=j, request=req))
  return all_cases


def methods(rec):
  if rec["split"] not in BANDS:
    return [(m, 31) for m in ("dial_trim", "dial", "dial_center", "outline")]
  repeats = [("dial_trim", init) for init in RECHECK] if rec["idx"] < 6 else []
  return [(m, 31) for m in OPTIONS] + repeats


def config(records):
  paths = [model_file("mix", s) for s in (31, *RECHECK)]
  paths += [model_file("active"), model_file("mix_bc"), OUT / "grasp" / "rank.onnx"]
  return dict(
    scenes=len(records),
    runs=sum(len(methods(rec)) for rec in records),
    methods=list(OPTIONS),
    repeats=list(RECHECK),
    positive_scenes=COUNT * len(BANDS),
    turns={k: list(v) for k, v in BANDS.items()},
    coverage=0.80,
    repeat="First six tasks per turn stratum for two additional ACT checkpoints. Shared visual ranker.",
    design="Unmarked, equal-area extruded pairs from a separate grid generator. RGB-D source and color-free goal image. Strict two-object execution with no pose resets or repeat attempts. Non-sealing and ambiguous pairs scored separately. Simulation only.",
    weights={p.relative_to(OUT).as_posix(): fingerprint(p) for p in paths},
    code={k: fingerprint(HERE / (k + ".py")) for k in DATA},
  )


def block(task):
  cv2.setNumThreads(1)
  key, records = task
  csv = ROOT / "records" / (key + ".csv")
  raw = ROOT / "raw" / (key + ".npz")
  if csv.is_file() and raw.is_file():
    rows = read(csv)
    expected = [(r["request"]["seed"], m, s) for r in records for m, s in methods(r)]
    assert [(int(x["seed"]), x["method"], int(x["init"])) for x in rows] == expected
    return len(rows)
  rows = []
  bundle = {}
  with DrawingBench() as lab:
    for row in records:
      req = row["request"]
      c = arrange(**req)
      frame = lab.observe(c)
      (rgb, z), goal = frame
      ident = digest(rgb, z, goal)
      for s, arr in zip(("rgb", "depth", "goal"), (rgb, z, goal)):
        bundle[str(c.seed) + "_" + s] = arr
      for m, init in methods(row):
        d = lab.run(c, m, frame, True, seed=init)
        r = d["info"]
        assert r["feed"] == ident
        if m == "dial_trim":
          assert r["max_refine"] <= 2.50001
        elif m != "dial_wrist":
          assert r.get("max_refine", 0.0) == 0.0
        if r["success"]:
          assert r["goal_ok"] and r["final_overlap"] >= 0.8 and r["n"] == 16
          assert r["physical_calls"] == (0 if m == "dial_rule" else 16)
        name = f"{c.seed}_{m}_{init}"
        actual = np.asarray(d["actions"], float).reshape(-1, 7)
        command = np.asarray(d["raw"], float).reshape(-1, 6)
        assert len(actual) == len(command) == r["n"]
        trace = np.stack(
          [np.r_[v[0] * lab.b.dt, v[2], v[5], v[6]] for v in lab.b.records]
        ).astype("f4")
        bundle[name + "_action"] = actual
        bundle[name + "_raw"] = command
        bundle[name + "_trace"] = trace
        bundle[name + "_encoder"] = np.asarray(d["encoder"], "f4")
        bundle[name + "_times"] = np.asarray(d["times"], "f4")
        if "post_check" in d:
          bundle[name + "_post"] = d["post_check"][0]
        for i, p in enumerate(d["packets"]):
          if p.get("read") is not None:
            bundle[name + f"_{i}_reader"] = p["read"]
          if i:
            bundle[name + f"_{i}_rgb"] = p["rgb"]
            bundle[name + f"_{i}_depth"] = p["depth"]
          for label in ("offset_x", "offset_y", "roll", "edge"):
            r[f"{label}{i}"] = None
          g = p.get("grasp")
          if g is not None:
            for label, val in zip(
              ("offset_x", "offset_y", "roll", "edge"), (*g.rel, g.roll, min(g.margins))
            ):
              r[f"{label}{i}"] = float(val)
        rows.append(
          dict(
            split=row["split"],
            shard=key,
            idx=row["idx"],
            init=init,
            actions_sha=digest(actual),
            **r,
          )
        )
  keys = list(dict.fromkeys(k for row in rows for k in row))
  raw_save(raw, bundle)
  table(csv, [{k: r.get(k, 0 if k == "vetoes" else None) for k in keys} for r in rows])
  return len(rows)


def prepare():
  cases = recipes()
  output = set()
  for row in cases:
    req = row["request"]
    c = arrange(**req)
    if row["split"] not in BANDS:
      continue
    assert abs(c.items[0].item.area - c.items[1].item.area) < 0.0001
    for d in req["drawings"]:
      # Do not count a rotated copy as a new design.
      key = min(string(np.rot90(grid(d) > 0, i).astype(int)) for i in range(4))
      assert key not in output
      output.add(key)
  assert len(output) == 2 * COUNT * len(BANDS)
  for path, obj in (
    (ROOT / "protocol.json", config(cases)),
    (ROOT / "scenes.json", cases),
  ):
    if path.is_file():
      if load(path) != obj:
        raise ValueError(f"Frozen benchmark differs: {path.name}")
    else:
      save(path, obj)
  return [
    (f"{r['split']}_{r['idx']:02d}", cases[j : j + 3])
    for j, r in enumerate(cases)
    if j % 3 == 0
  ]


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
  p.add_argument("--check", action="store_true")
  a = p.parse_args()
  cv2.setNumThreads(1)
  tasks = prepare()
  n = load(ROOT / "protocol.json")["runs"]
  print(len(tasks), "batches", n, "attempts", flush=True)
  if a.check:
    return
  tic = time.monotonic()
  count = 0

  def update(delta):
    nonlocal count
    count += delta
    print(count, n, round(time.monotonic() - tic, 1), flush=True)

  if a.workers == 1:
    for job in tasks:
      update(block(job))
  else:
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
      for f in as_completed([pool.submit(block, task) for task in tasks]):
        update(f.result())
  assert count == n
  hashes = {}
  rows = []
  for k, group in tasks:
    csv = ROOT / "records" / (k + ".csv")
    rows += read(csv)
    for path in (csv, ROOT / "raw" / (k + ".npz")):
      hashes[path.relative_to(ROOT).as_posix()] = fingerprint(path)
  all_keys = list(dict.fromkeys(k for row in rows for k in row))
  table(
    ROOT / "results.csv",
    [{k: r.get(k, 0 if k == "vetoes" else None) for k in all_keys} for r in rows],
  )
  for filename in ("protocol.json", "scenes.json", "results.csv"):
    hashes[filename] = fingerprint(ROOT / filename)
  save(ROOT / "manifest.json", hashes)


if __name__ == "__main__":
  main()
