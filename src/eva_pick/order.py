"""Counterfactual pairs: change only which color must be picked first."""

from dataclasses import replace

import cv2
import numpy as np

from . import OUT
from .dataset import fingerprint, raw_save, save, table
from .deploy import model_file, policy
from .episode import digest
from .layout import arrange
from .pair import PairBench
from .pair_scene import DUOS, SIZES
from .shelf import PAIRS, pantry

DEST = OUT / "order"


def examples():
  for i in range(len(DUOS)):
    for j, s in enumerate(SIZES):
      yield arrange(5110000 + i * 5000 + j * 200, i, s)
  for i in range(len(PAIRS)):
    for n in range(2):
      yield pantry(5210000 + i * 5000 + n, i)


def main():
  cv2.setNumThreads(1)
  groups = list(examples())
  save(
    DEST / "protocol.json",
    dict(
      weights=fingerprint(model_file("mix")),
      scenes=[t.data() for t in groups],
      perturbation="Toggle only priority. Both actors must observe the same raw RGB-D frame, match the requested first color and preserve it when placing its companion.",
    ),
  )
  rows = []
  heldout = 0
  with PairBench() as a:
    for t in groups:
      data = {}
      pair = []
      for color in (0, 1):
        changed = replace(t, order=(color, 1 - color))
        d = a.run(changed, policy("mix"), record=True)
        r = d["info"]
        arr = np.array(d["actions"], "f4")
        q = digest(arr[:2])
        data[f"actions_{color}"] = arr
        data[f"raw_{color}"] = d["packets"][0]["rgb"]
        data[f"trace_{color}"] = np.stack(
          [np.r_[v[0] * a.b.dt, v[2], v[5], v[6]] for v in a.b.records]
        ).astype("f4")
        row = dict(
          seed=t.seed,
          kind="+".join(i.item.kind for i in t.items),
          first=color,
          read_first=r["read_0"],
          read_second=r["read_1"],
          frame=r["feed"],
          prefix=q,
          success=r["success"],
          state=r["state"],
          placement_mm=r["placement_mm"],
          first_shift_mm=r["first_shift_mm"],
        )
        pair.append(row)
        rows.append(row)
      assert pair[0]["frame"] == pair[1]["frame"]
      assert np.array_equal(data["raw_0"], data["raw_1"])
      if pair[0]["prefix"] != pair[1]["prefix"] and all(
        p["success"]
        and p["first"] == p["read_first"]
        and 1 - p["first"] == p["read_second"]
        for p in pair
      ):
        heldout += 1
      raw_save(DEST / "sequences" / f"{t.seed}.npz", data)
      if len(rows) % 12 == 0:
        print(len(rows), heldout, flush=True)
  table(DEST / "results.csv", rows)
  stats = dict(
    groups=len(groups),
    correct_pairs=heldout,
    trials=len(rows),
    ok=sum(r["success"] for r in rows),
  )
  save(DEST / "metrics.json", stats)
  print(stats, flush=True)


if __name__ == "__main__":
  main()
