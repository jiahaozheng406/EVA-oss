"""Independent pick from a physical ramp to a level tray. Rollout groups and repeat seeds."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

from . import HERE, OUT
from .dataset import fingerprint, load, raw_save, read, save, table
from .deploy import model_file
from .episode import digest
from .incline import TITLES, InclineBench
from .incline_model import ROOT
from .incline_scene import case
from .objects import ID, NOVEL

DEST = ROOT / "rollout"
SLOPES = (0.0, 1.5, 3.0, 6.0, 9.5)
SIZES = (0.91, 1.0, 1.07)
CONDITIONS = tuple((f"slope{angle:g}", angle, "normal") for angle in SLOPES) + (
  ("slope_light", 6.0, "light"),
)
MAIN = tuple((k, 31) for k in TITLES)
REPEAT = (("slope", 47), ("slope", 73))


def tasks():
  for i, k in enumerate(ID + NOVEL):
    for j, s in enumerate(SIZES):
      key = f"{i:02d}_{j}"
      yield (
        key,
        [
          (
            name,
            case(
              8410000 + 5000 * i + 300 * j + 8 * h + v,
              k,
              angle,
              -143 + v * 180 + 30 * j + 11 * (i % 3),
              s,
              noise,
            ),
            j == 1 and v == 0,
          )
          for h, (name, angle, noise) in enumerate(CONDITIONS)
          for v in range(2)
        ],
      )


def worker(job):
  key, seq = job
  store = DEST / "data" / (key + ".npz")
  file = DEST / "records" / (key + ".csv")
  cv2.setNumThreads(1)
  if store.exists() and file.exists():
    out = read(file)
    assert [(int(r["seed"]), r["method"], int(r["init"])) for r in out] == [
      (c.seed, m, seed)
      for name, c, extra in seq
      for m, seed in (MAIN + REPEAT if extra else MAIN)
    ]
    return len(out)
  data = {}
  rows = []
  with InclineBench() as bench:
    for j, (name, c, extra) in enumerate(seq):
      f = bench.photograph(c)
      data[f"{j}_top"], data[f"{j}_z"] = f
      for method, seed in MAIN + REPEAT if extra else MAIN:
        d = bench.run(c, method, f, True, seed)
        r = d["info"]
        assert r["feed"] == digest(*f)
        tag = f"{j}_{method}_{seed}"
        y = np.array(d["actions"], "f4").reshape(-1, 7)
        base = np.array(d["raw"], "f4").reshape(-1, 6)
        assert np.array_equal(y[3:, :6], base[3:])
        if method == "hold5":
          assert np.array_equal(y[:, 4], base[:, 4])
        if method == "slope_rule":
          assert np.array_equal(y[:, :6], base)
        data[tag + "_actual"] = y
        data[tag + "_base"] = base
        data[tag + "_encoder"] = np.asarray(d["encoder"], "f4")
        data[tag + "_fields"] = np.asarray(d["fields"], "f4")
        data[tag + "_trace"] = np.stack(
          [np.r_[v[0] * bench.b.dt, v[2], v[5], v[6], v[4]] for v in bench.b.records]
        ).astype("f4")
        for k in ("read", "post"):
          if d.get(k) is None:
            continue
          data[tag + "_" + k] = cv2.imencode(
            ".jpg", d[k][:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90]
          )[1]
        if "plane" in d:
          data[tag + "_fitted"] = np.r_[
            d["plane"].normal, d["plane"].height, d["plane"].thickness
          ]
        rows.append(dict(split=name, shard=key, idx=j, init=seed, **r))
  raw_save(store, data)
  table(file, rows)
  return len(rows)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--workers", type=int, choices=range(1, 6), default=3)
  args = p.parse_args()
  groups = list(tasks())
  cases = [
    dict(split=s, shard=k, repeat=extra, **c.data())
    for k, g in groups
    for s, c, extra in g
  ]
  assert len(cases) == len({c["seed"] for c in cases})
  checkpoints = [
    model_file("act_fk"),
    OUT / "grasp" / "rank.onnx",
    *[ROOT / "models" / str(seed) / "slope.onnx" for seed in (31, 47, 73)],
  ]
  spec = dict(
    scenes=len(cases),
    runs=len(cases) * len(MAIN) + sum(x["repeat"] for x in cases) * len(REPEAT),
    weights={p.relative_to(OUT).as_posix(): fingerprint(p) for p in checkpoints},
    actors=list(TITLES),
    slope_adapter=True,
    primary=31,
    code={
      k: fingerprint(HERE / (k + ".py"))
      for k in (
        "incline",
        "incline_model",
        "incline_scene",
        "incline_vision",
        "incline_fit",
        "incline_bench",
        "world",
        "control",
        "vision",
        "objects",
        "plant",
        "grip",
        "policy",
        "features",
        "deploy",
      )
    },
    task="Physical inclined approach, three contact switches + load limits, first lift, tilted reader, horizontal delivery. All controllers share a 9 N probe force stop and measured lowest-lip check. Level and omit-J5 comparisons use identical RGB-D, heights and contact planning. 47/73 vary the adapter only, same base ACT. Slope 0 is a raised level control, illumination tests separate.",
  )
  path = DEST / "protocol.json"
  if path.exists() and load(path) != spec:
    raise ValueError("Different slope protocol")
  save(path, spec)
  table(DEST / "scenes.csv", cases)
  start = time.monotonic()
  n = 0
  with ProcessPoolExecutor(max_workers=args.workers) as pool:
    for f in as_completed([pool.submit(worker, t) for t in groups]):
      n += f.result()
      print(n, spec["runs"], round(time.monotonic() - start, 1), flush=True)
  rows = []
  hashes = {}
  for k, g in groups:
    f = DEST / "records" / (k + ".csv")
    rows += read(f)
    for q in (f, DEST / "data" / (k + ".npz")):
      hashes[q.relative_to(DEST).as_posix()] = fingerprint(q)
  assert n == spec["runs"] == len(rows)
  table(DEST / "results.csv", rows)
  for k in ("scenes.csv", "protocol.json", "results.csv"):
    hashes[k] = fingerprint(DEST / k)
  save(DEST / "manifest.json", hashes)


if __name__ == "__main__":
  main()
