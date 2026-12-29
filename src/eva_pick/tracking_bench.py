"""Equal-time interventions on previously unseen drawings. MuJoCo only."""

from time import monotonic

import cv2
import numpy as np

from . import HERE, OUT
from .dataset import fingerprint, load, raw_save, read, save, table
from .deploy import model_file
from .episode import digest
from .mono_bench import settings
from .monochrome import VERIFY, tray
from .sketch_bench import BANDS, DATA
from .sketch_scene import grid
from .tracking import TITLES, TrackBench

ROOT = OUT / "tracking"
METHODS = tuple(TITLES)


def design():
  cases = []
  signatures = set()

  def accept(x):
    mask = (grid(x) > 0).astype("u1")
    key = min(np.rot90(mask, k).tobytes() for k in range(4))
    new = key not in signatures
    signatures.add(key)
    return new

  for s in ("sketch", "mono"):
    for test in load(OUT / s / "scenes.json"):
      for x in test["request"]["drawings"]:
        accept(x)
  for k, band in enumerate(BANDS):
    for test in settings(80 + k, band):
      a, b = test["request"]["drawings"]
      assert accept(a) and accept(b)
      # 24 late, 12 early and 12 static. Independent of observed performance.
      j = test["idx"]
      condition = "late" if j < 6 else ("early" if (j + k) % 6 < 3 else "static")
      cases.append(dict(condition=condition, **test))
  protocol = dict(
    scenes=len(cases),
    runs=len(cases) * len(METHODS),
    methods=METHODS,
    verification_threshold=VERIFY,
    coverage=0.8,
    weights={
      p.relative_to(OUT).as_posix(): fingerprint(p)
      for p in (model_file("mix"), OUT / "grasp/rank.onnx")
    },
    code={
      n: fingerprint(HERE / (n + ".py"))
      for n in (*DATA, "monochrome", "mono_bench", "tracking", "tracking_bench")
    },
    design="Three interventions share one initial frame, three additional RGB-D captures, same pre-approach and impulse in physics time. Only the policy's choice of the source observation differs. First two arms of comparison use either initial or early evidence. Third permits a late update. All use the same trained six-axis controller, the same stop thresholds and a fresh observation for the second pick. Monitoring uses one additional inference outside the sixteen keyframes. No pose assignments or stimulus labels in policy inputs.",
  )
  protocol["methods"] = list(METHODS)
  for key, payload in (("protocol", protocol), ("scenes", cases)):
    path = ROOT / (key + ".json")
    if path.exists():
      if load(path) != payload:
        raise ValueError("Experiment definition changed")
    else:
      save(path, payload)
  return cases


def save_rows(path, rows):
  keys = list(dict.fromkeys(k for r in rows for k in r))
  table(path, [{k: r.get(k) for k in keys} for r in rows])


def run(case):
  q = case["request"]
  seed = str(q["seed"])
  a = ROOT / "raw" / (seed + ".npz")
  f = ROOT / "records" / (seed + ".csv")
  if a.exists() and f.exists():
    rows = read(f)
    assert tuple(v["method"] for v in rows) == METHODS
    return rows
  c = tray(**q)
  rows = []
  with TrackBench() as bench:
    feed = bench.observe(c)
    blob = dict(source=feed[0][0], depth=feed[0][1], goal=feed[1])
    for method in METHODS:
      res = bench.run(c, method, feed, True, disturbance=case["condition"])
      b = bench.b
      mon = res.get("monitor")
      r = res["info"]
      assert r["feed"] == digest(*feed[0], feed[1])
      if r["success"]:
        assert r["n"] == r["physical_calls"] == 16 and r["checked"] == 2
        assert r["goal_ok"] and r["final_overlap"] >= 0.8
      key = method + "_"
      impulse = [v["t"] for v in b.events if v["kind"] == "impulse"]
      samples = np.stack([np.r_[v[0] * b.dt, v[2], v[5], v[6]] for v in b.records])
      blob[key + "trace"] = samples
      for name in ("actions", "raw", "fields", "encoder", "times"):
        blob[key + name] = np.asarray(res[name])
      if mon is not None:
        assert len(impulse) == int(case["condition"] != "static")
        if case["condition"] == "late":
          assert mon["begin"] < impulse[0] < mon["times"][-1]
        state = samples[samples[:, 0] < mon["times"][-1] - 1e-6]
        if "prefix" not in blob:
          blob.update(
            {k: np.asarray(v) for k, v in mon.items() if k not in ("views", "used")}
          )
          blob["prefix"] = state
          for i, (rgb, z) in enumerate(mon["views"][1:], 1):
            blob[f"image{i}"] = rgb
            blob[f"depth{i}"] = z
        else:
          np.testing.assert_array_equal(state, blob["prefix"])
          np.testing.assert_array_equal(mon["command"], blob["command"])
          for i, (rgb, z) in enumerate(mon["views"][1:], 1):
            np.testing.assert_array_equal(rgb, blob[f"image{i}"])
            np.testing.assert_array_equal(z, blob[f"depth{i}"])
        i = mon["used"]
        s = mon["views"][i]
        assert r["active_feed"] == digest(*s, feed[1])
        # Measurement is kept entirely outside the policy and only computed after the attempt.
        delta = np.stack(
          [(state[-1, j : j + 2] - state[0, j : j + 2]) * 1000 for j in (7, 14)]
        )
        r["true_shift"] = float(np.max(np.linalg.norm(delta, axis=1)))
        if res["actions"]:
          r["replan_deg"] = float(
            np.rad2deg(abs(res["actions"][0][:6] - mon["q"]).max())
          )
      for j, packet in enumerate(res["packets"]):
        for slot in ["read", "reader_depth", "post", "post_depth"] + (
          ["rgb", "depth"] if j else []
        ):
          if packet.get(slot) is not None:
            blob[key + str(j) + "_" + slot] = packet[slot]
      rows.append(
        dict(
          init=31,
          split=case["condition"],
          band=case["band"],
          pulse_s=impulse[0] if impulse else None,
          **r,
        )
      )
    assert len({r.get("prefix_sha") for r in rows}) == 1
  raw_save(a, blob)
  save_rows(f, rows)
  return read(f)


def main():
  cv2.setNumThreads(1)
  cases = design()
  begin = monotonic()
  rows = []
  hashes = {}
  for i, test in enumerate(cases):
    rows += run(test)
    for pat in ["raw/%d.npz", "records/%d.csv"]:
      name = pat % test["request"]["seed"]
      hashes[name] = fingerprint(ROOT / name)
    print(
      i + 1,
      len(rows),
      test["condition"],
      [r["state"] for r in rows[-3:]],
      round(monotonic() - begin, 1),
      flush=True,
    )
  save_rows(ROOT / "results.csv", rows)
  assert len(rows) == load(ROOT / "protocol.json")["runs"]
  for k in ("protocol.json", "scenes.json", "results.csv"):
    hashes[k] = fingerprint(ROOT / k)
  save(ROOT / "manifest.json", hashes)


if __name__ == "__main__":
  main()
