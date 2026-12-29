"""Re-evaluate depth overlaps and probe-view interventions from raw camera records."""

from collections import Counter

import cv2
import numpy as np

from .dataset import fingerprint, load, read, save
from .episode import digest
from .mono_bench import ROOT, runs
from .monochrome import VERIFY, bind, bottom_plan, compare_masks, regions, tray, verify
from .vision import Reject


def evaluate(case):
  req = case["request"]
  sid = str(req["seed"])
  task = tray(**req)
  records = read(ROOT / "records" / (sid + ".csv"))
  assert [(r["camera"], r["method"]) for r in records] == runs(case)
  assert all(item.paint == 0 and item.code == 0 for item in task.items)
  stats = Counter()
  with np.load(ROOT / "raw" / (sid + ".npz"), allow_pickle=False) as data:
    source = (data["source"], data["depth"])
    template = data["goal"]
    same = digest(*source, template)
    try:
      pieces, goals, _ = bind(source, template)
    except Reject:
      pieces = None
    base = None
    for r in records:
      assert same == r["feed"]
      m = r["method"]
      condition = r["camera"]
      k = f"{condition}_{m}_"
      actions = data[k + "actions"]
      assert len(actions) == int(r["n"])
      assert np.isfinite(actions).all()
      stats["runs"] += 1
      if m == "mono_color":
        stats["color_denied"] += int(not len(actions))
        continue
      if m == "mono" and condition == "clear":
        base = actions[:4]
      if m in ("mono", "mono_once", "mono_no_check") and condition != "clear":
        np.testing.assert_array_equal(actions[:4], base)
        stats["same_prefix"] += 1
      if not len(actions):
        continue
      assert pieces is not None
      first = int(r["first"])
      for j in range(2):
        name = k + str(j) + "_"
        if name + "reader_depth" not in data:
          continue
        ob = (
          pieces[first]
          if not j
          else regions(data[k + "second_rgb"], data[k + "second_depth"])[0]
        )
        changed = name + "primary" in data
        for initial in [True, False] if changed else [False]:
          early = initial or not changed
          sign = task.pitch[j] * (1 if early else -1)
          enc = data[name + ("primary_encoder" if initial else "read_enc")]
          expected, Z = bottom_plan(ob, sign, data[name + "acquired"], enc)
          depth = data[name + ("primary_depth" if initial else "reader_depth")]
          if not j and condition != "clear" and (early or condition == "both"):
            assert not depth[:, depth.shape[1] // 2 :].any()
          ratio, observed = verify(expected, Z, depth)
          if early and not j:
            assert abs(ratio - float(r["initial_check"])) < 1e-8
          if not initial:
            assert abs(ratio - float(r["check" + str(j)])) < 1e-8
          else:
            assert ratio < VERIFY
          prefix = name + ("primary_" if initial else "mask_")
          assert np.array_equal(data[prefix + "expected"], expected)
          assert np.array_equal(data[prefix + "seen"], observed)
          stats["maps"] += 1
          stats["view_changes"] += int(initial)
      if r["state"] == "bottom_shape":
        assert int(r["held"]) and not int(r["vented"])
        assert len(actions) in (4, 12)
        stats["holds"] += 1
      if r["success"] == "1":
        actual = regions(data[k + "post"], data[k + "post_z"], "place")
        score = compare_masks(actual, goals)
        assert abs(score - float(r["final_overlap"])) < 1e-8
        stats["pair_outcomes"] += 1
  return stats


def main():
  cv2.setNumThreads(1)
  total = Counter()
  for row in load(ROOT / "scenes.json"):
    total.update(evaluate(row))
  assert total["runs"] == load(ROOT / "protocol.json")["runs"]
  assert total["same_prefix"] == 96
  print(dict(total), flush=True)
  save(
    ROOT / "replay.json",
    dict(summary=dict(total), manifest=fingerprint(ROOT / "manifest.json")),
  )


if __name__ == "__main__":
  main()
