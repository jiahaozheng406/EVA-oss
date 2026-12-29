"""Paired, fresh high-rotation check of two bounded residual variants."""

from time import monotonic

import cv2
import numpy as np

from . import HERE, OUT
from .dataset import fingerprint, load, read, save, table
from .deploy import model_file
from .mono_bench import settings
from .monochrome import MonoBench, tray
from .quota import run
from .sketch_scene import grid

DIR = OUT / "quota" / "fresh"
ARMS = ("scale", "box", "carried")


def main():
  cv2.setNumThreads(1)
  signatures = set()

  def accept(x):
    mask = (grid(x) > 0).astype("u1")
    k = min(np.rot90(mask, t).tobytes() for t in range(4))
    unseen = k not in signatures
    signatures.add(k)
    return unseen

  for s in ("mono", "sketch", "tracking"):
    for test in load(OUT / s / "scenes.json"):
      for x in test["request"]["drawings"]:
        accept(x)
  cases = [case for i in range(95, 99) for case in settings(i, "quarter")]
  for case in cases:
    assert all(accept(x) for x in case["request"]["drawings"])
  protocol = dict(
    cases=len(cases),
    arms=list(ARMS),
    actor=fingerprint(model_file("mix")),
    code={
      k: fingerprint(HERE / (k + ".py"))
      for k in (
        "quota",
        "stress_quota",
        "monochrome",
        "control",
        "sketch",
        "deploy",
        "tracking",
        "mono_bench",
        "sketch_bench",
      )
    },
    scope="New same-color cases. Reorientation 85 to 108 degrees, including strong lighting. No camera outages. Count both objects as one trial. Kept separate from original paired study.",
  )
  for k, x in (("scenes", cases), ("protocol", protocol)):
    loc = DIR / (k + ".json")
    if loc.exists():
      assert load(loc) == x
    else:
      save(loc, x)
  rows = []
  start = monotonic()
  for case in cases:
    c = tray(**case["request"])
    path = DIR / "records" / (str(c.seed) + ".json")
    if path.is_file():
      data = load(path)
    else:
      data = {}
      with MonoBench() as lab:
        feed = lab.observe(c)
        for key in ARMS:
          report, detail = run(lab, c, feed, key)
          assert report["angular_cap"] <= 2.500001
          data[key] = dict(result=report, diagnostic=detail)
      assert len({r["result"]["feed"] for r in data.values()}) == 1
      save(path, data)
    rows.extend(data[k]["result"] for k in ARMS)
    print(
      c.seed, [x["state"] for x in rows[-3:]], round(monotonic() - start, 1), flush=True
    )
  table(DIR / "results.csv", rows)
  assert len(read(DIR / "results.csv")) == 3 * len(cases)
  summary = {}
  for k in ARMS:
    group = [r for r in rows if r["mode"] == k]
    pairs = list(zip(rows[::3], group))
    assert all(a["feed"] == b["feed"] for a, b in pairs)
    summary[k] = dict(
      n=len(group),
      ok=sum(r["success"] for r in group),
      wins=sum(1 for a, b in pairs if a["success"] < b["success"]),
      losses=sum(1 for a, b in pairs if a["success"] > b["success"]),
      saturation=sum(r["angular_cap"] > 2.499 for r in group),
      protected=sum(r["state"] == "overload" for r in group),
      median_mm=float(np.median([r["error_mm"] for r in group if r["success"]])),
    )
  save(DIR / "summary.json", summary)
  print(summary, flush=True)


if __name__ == "__main__":
  main()
