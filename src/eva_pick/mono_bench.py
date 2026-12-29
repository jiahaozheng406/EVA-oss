"""Equal-area, same-color novel pairs. Reuse a frozen subset for sensor dropout."""

from time import monotonic

import cv2
import numpy as np

from . import HERE, OUT
from .dataset import fingerprint, load, raw_save, read, save, table
from .deploy import model_file
from .episode import digest
from .monochrome import VERIFY, MonoBench, tray
from .sketch_bench import BANDS, DATA, novel
from .sketch_scene import grid

BASE = 9720000
ROOT = OUT / "mono"
MAIN = ("mono", "mono_act", "mono_wrist", "mono_rule", "mono_bc", "mono_color")
MISSING = ("mono", "mono_once", "mono_no_check")


def settings(index, group):
  start = BASE + index * 1000
  low, high = BANDS[group]
  for k in range(12):
    rng = np.random.default_rng(start + k + 93021)
    n = int(rng.integers(54, 68))
    masks = [novel(rng, n, (k + i) % 5 == 0, (k + i * 3) % 6 == 0) for i in range(2)]
    turns = rng.uniform(low, high, 2) * rng.choice([-1, 1], 2)
    unit = float(rng.choice([10.5, 11.0, 11.5, 12.0, 12.5]))
    q = dict(
      seed=start + k,
      turns=np.round(turns, 2).tolist(),
      drawings=masks,
      heights=rng.integers(27, 43, 2).tolist(),
      units=[unit, unit],
      noise="light" if k % 2 else "normal",
    )
    tray(**q)
    yield dict(band=group, idx=k, request=q)


def runs(case):
  row = [("clear", m) for m in MAIN]
  if case["idx"] < 4:
    row.extend((loss, m) for loss in ("one", "both") for m in MISSING)
  return row


def prepare():
  cases = [case for i, g in enumerate(BANDS) for case in settings(i, g)]

  def signature(s):
    arr = (grid(s) > 0).astype("u1")
    return min(np.rot90(arr, i).tobytes() for i in range(4))

  old = set()
  for r in load(OUT / "sketch" / "scenes.json"):
    old.update(signature(x) for x in r["request"]["drawings"])
  for r in cases:
    a, b = r["request"]["drawings"]
    assert sum(int(x != "0") for x in a) == sum(int(x != "0") for x in b)
    for x in (a, b):
      key = signature(x)
      assert key not in old
      old.add(key)
  paths = [model_file("mix"), model_file("mix_bc"), OUT / "grasp" / "rank.onnx"]
  protocol = dict(
    scenes=len(cases),
    runs=sum(len(runs(r)) for r in cases),
    methods=list(MAIN),
    camera_comparison=list(MISSING),
    verification_threshold=VERIFY,
    coverage=0.8,
    design="New equal-area masks. Both articles use identical blue surfaces and have no marks. Ordered by estimated per-cup clearance unless commanded. First four scenes per turn stratum also run with a missing right half in one/both reader depth maps. Fault trials excluded from normal take rates. The object remains suspended if shape verification fails. Only in-simulation stops.",
    weights={p.relative_to(OUT).as_posix(): fingerprint(p) for p in paths},
    code={
      name: fingerprint(HERE / (name + ".py"))
      for name in (*DATA, "monochrome", "mono_bench")
    },
  )
  for name, data in (("scenes", cases), ("protocol", protocol)):
    path = ROOT / (name + ".json")
    if path.exists() and load(path) != data:
      raise ValueError("Protocol changed")
    if not path.exists():
      save(path, data)
  return cases


def record(case):
  req = case["request"]
  key = str(req["seed"])
  table_path = ROOT / "records" / (key + ".csv")
  raw_path = ROOT / "raw" / (key + ".npz")
  if table_path.exists() and raw_path.exists():
    rows = read(table_path)
    assert [(r["camera"], r["method"]) for r in rows] == runs(case)
    return rows
  c = tray(**req)
  assert len({item.paint for item in c.items}) == 1
  rows = []
  with MonoBench() as bench:
    feed = bench.observe(c)
    (rgb, z), target = feed
    common = digest(rgb, z, target)
    raw = dict(source=rgb, depth=z, goal=target)
    for name, m in runs(case):
      d = bench.run(c, m, feed, True, occlusion=False if name == "clear" else name)
      r = d["info"]
      assert r["feed"] == common
      if r["success"]:
        assert r["goal_ok"] and r["landed"] == r["completed"] == 2 and r["n"] == 16
        assert r["physical_calls"] == (0 if m == "mono_rule" else 16)
        if m not in ("mono_no_check", "mono_color"):
          assert r["checked"] == 2 and min(r["check0"], r["check1"]) >= VERIFY
      prefix = f"{name}_{m}_"
      raw[prefix + "trace"] = np.stack(
        [np.r_[v[0] * bench.b.dt, v[2], v[5], v[6]] for v in bench.b.records]
      ).astype("f4")
      keys = ("actions", "raw", "times", "encoder", "fields")
      for k in keys:
        raw[prefix + k] = np.asarray(d[k])
      for j, x in enumerate(d["packets"]):
        for k in (
          "read",
          "reader_depth",
          "acquired",
          "read_enc",
          "mask_expected",
          "mask_seen",
          "primary",
          "primary_depth",
          "primary_expected",
          "primary_seen",
          "primary_encoder",
        ):
          if x.get(k) is not None:
            raw[prefix + str(j) + "_" + k] = x[k]
        if j and "depth" in x:
          raw[prefix + "second_rgb"] = x["rgb"]
          raw[prefix + "second_depth"] = x["depth"]
        if j and "post" in x:
          raw[prefix + "post"] = x["post"]
          raw[prefix + "post_z"] = x["post_depth"]
      # Record true holding and vent state for the stop test only.
      rows.append(
        dict(
          init=31,
          split=case["band"],
          camera=name,
          idx=case["idx"],
          shard=key,
          held=int(bench.b.holding),
          prefix=digest(np.asarray(d["actions"][:4])),
          **r,
        )
      )
  keys = list(dict.fromkeys(k for row in rows for k in row))
  raw_save(raw_path, raw)
  table(
    table_path,
    [{k: r.get(k, 0 if k == "vetoes" else None) for k in keys} for r in rows],
  )
  return read(table_path)


def main():
  cv2.setNumThreads(1)
  cases = prepare()
  start = monotonic()
  rows = []
  hashes = {}
  for i, case in enumerate(cases):
    rows += record(case)
    for name in ("raw/%d.npz", "records/%d.csv"):
      p = name % case["request"]["seed"]
      hashes[p] = fingerprint(ROOT / p)
    print(i + 1, len(rows), round(monotonic() - start, 1), flush=True)
  keys = list(dict.fromkeys(k for row in rows for k in row))
  table(ROOT / "results.csv", [{k: r.get(k, None) for k in keys} for r in rows])
  assert len(rows) == load(ROOT / "protocol.json")["runs"]
  for f in ("scenes.json", "protocol.json", "results.csv"):
    hashes[f] = fingerprint(ROOT / f)
  save(ROOT / "manifest.json", hashes)


if __name__ == "__main__":
  main()
