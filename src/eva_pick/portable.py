"""Small CPU-only inference check, suitable for an extracted experiment bundle."""

import argparse
import gzip
import json
from collections import Counter

import cv2
import numpy as np

from . import OUT, PUBLIC
from .capture import Lab
from .dataset import fingerprint, load
from .live import Archive


def verify_samples():
  counts = {}
  for split in ("fit", "valid"):
    keys = set()
    for collection in ("dataset", "pairs"):
      folder = OUT / collection / split
      manifest = load(folder / "manifest.json")
      files = sorted((folder / "samples").glob("*.npz"))
      assert files
      for file in files:
        digests = manifest.get("digests", manifest.get("hashes"))
        if digests:
          assert digests[file.relative_to(folder).as_posix()] == fingerprint(file)
        with np.load(file, allow_pickle=False) as d:
          seeds = d["seed"]
          assert not keys.intersection(seeds.tolist())
          keys.update(seeds.tolist())
          assert d["actions"].shape == (len(seeds), 8, 7)
          assert d["encoder"].shape == (len(seeds), 8, 6)
          assert d["image"].shape == (len(seeds), 64, 64, 6)
          assert not np.any(d["fields"][:, :4, 8:14])
    assert keys == set(
      load(OUT / "models" / "r2" / "act_fk_31" / "config.json")[split + "_keys"]
    )
    counts[split] = len(keys)
  return counts


def check(all_cases=False):
  cv2.setNumThreads(1)
  browser = Archive(PUBLIC / "index.html")
  stats = Counter()
  if all_cases:
    keys = [k.decode("ascii") for k in browser.keys]
  else:
    keys = [
      "sketch_dial_trim",
      "sketch_dial_wrist",
      "duo2_mix",
      "kit0_outline",
      "slope_tee_slope_grip",
      "slope_light_slope_stack",
      "size8119000_grasp_act",
      "sketchThin_dial_trim",
      "sketchSame_dial_trim",
      "axes_only6",
      "monoView_mono",
      "monoDark_mono",
      "jolt_late_track",
      "jolt_late_track_early",
      "load_trip_axis_carry",
      "load_trip_axis_box",
    ]
  lab = Lab()
  try:
    for key in keys:
      recorded = json.loads(gzip.decompress(browser.get(key)))
      actual = lab.run(recorded["request"])
      assert recorded["model"] == actual["model"]
      for field in ("state", "success", "n", "picked", "read", "landed", "warnings"):
        assert recorded["info"][field] == actual["info"][field], (key, field)
      assert np.allclose(recorded["actions"], actual["actions"], atol=2e-6, rtol=0.0), (
        key
      )
      assert np.allclose(recorded["frames"], actual["frames"], atol=2e-6, rtol=0.0), key
      stats["same_pixels"] += int(recorded["info"]["feed"] == actual["info"]["feed"])
      stats["calls"] += actual["info"]["physical_calls"]
      stats["matched"] += 1
      print(key, actual["info"]["state"], flush=True)
  finally:
    lab.close()
  print(dict(stats), verify_samples(), flush=True)


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--all", action="store_true")
  check(p.parse_args().all)
