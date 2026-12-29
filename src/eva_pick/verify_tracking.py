"""Recompute triggering, prefix and first replan from archived views only."""

from collections import Counter

import cv2
import numpy as np

from .dataset import fingerprint, load, read, save
from .episode import digest
from .monochrome import tray
from .plant import HOME
from .tracking import APPROACH_FRACTION, approach, decide
from .tracking_bench import METHODS, ROOT


def replay(case):
  # Only the reader direction in the original task command is needed.
  q = case["request"]
  pitch = tray(**q).pitch[0]
  records = read(ROOT / "records" / f"{q['seed']}.csv")
  assert tuple(x["method"] for x in records) == METHODS
  stats = Counter()
  with np.load(ROOT / "raw" / f"{q['seed']}.npz", allow_pickle=False) as blob:
    views = [(blob["source"], blob["depth"])] + [
      (blob[f"image{i}"], blob[f"depth{i}"]) for i in range(1, 4)
    ]
    goal = blob["goal"]
    enc = blob["encoder"]
    first, start, valve, raw, point = approach(views[0], goal, pitch, enc)
    assert first == blob["first"] and valve == blob["valve"]
    np.testing.assert_allclose(raw, blob["raw"], rtol=0, atol=1e-7)
    np.testing.assert_allclose(start, blob["q"], rtol=0, atol=1e-7)
    np.testing.assert_allclose(
      HOME + APPROACH_FRACTION * (start - HOME), blob["command"], rtol=0, atol=1e-7
    )
    assert len({x["prefix_sha"] for x in records}) == 1
    assert len({x["feed"] for x in records}) == 1
    prefix = blob["prefix"]
    assert (
      all(np.diff(blob["times"]) > 0) and np.ptp(prefix[:, 1:7], axis=0).max() > 0.001
    )
    for r in records:
      m = r["method"]
      select, a, b = decide(views, m)
      assert select == int(r["refresh"])
      assert abs(a.mm - float(r["early_mm"])) < 1e-7
      assert abs(b.mm - float(r["late_mm"])) < 1e-7
      assert digest(*views[select], goal) == r["active_feed"]
      trace = blob[m + "_trace"]
      np.testing.assert_array_equal(trace[: len(prefix)], prefix)
      assert not np.any(prefix[:, 21:27])
      if int(r["n"]):
        p, post, gate, pre, _ = approach(
          views[select], goal, pitch, blob[m + "_encoder"][0], first=first
        )
        assert p == first
        np.testing.assert_allclose(post, blob[m + "_actions"][0, :6], rtol=0, atol=1e-7)
        assert abs(gate - blob[m + "_actions"][0, 6]) < 1e-7
        np.testing.assert_allclose(pre, blob[m + "_raw"][0], rtol=0, atol=1e-7)
        stats["replanned"] += 1
      else:
        stats["stops"] += 1
      stats["runs"] += 1
      if m == "track":
        stats["late_updates"] += int(select == 3)
        stats["early_updates"] += int(select == 2)
        stats["false_updates"] += int(case["condition"] == "static" and select != 0)
    stats["common_prefix"] += 1
  return stats


if __name__ == "__main__":
  cv2.setNumThreads(1)
  stats = Counter()
  for c in load(ROOT / "scenes.json"):
    stats.update(replay(c))
  assert stats["runs"] == load(ROOT / "protocol.json")["runs"]
  print(dict(stats))
  save(
    ROOT / "replay.json",
    dict(summary=dict(stats), manifest=fingerprint(ROOT / "manifest.json")),
  )
