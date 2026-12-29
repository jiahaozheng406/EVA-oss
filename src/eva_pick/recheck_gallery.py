"""Independently regenerate public examples and compare with the original takes.

Retain the original gzip archives for comparison. Verified captures include
the unmodified six policy outputs, even for J6-only and omitted-joint controls.
"""

import argparse
import gzip
import json

import cv2
import numpy as np

from . import OUT
from .capture import Lab, pack
from .dataset import fingerprint, save
from .export import FINAL, full

VERIFIED = FINAL.parent / "verified"


def aggregates(r):
  # Reconstruct inference-time temporal ensembling from independent chunks.
  # The unobserved side of the read barrier must never contribute.
  for i in range(len(r["actions"])):
    pending = [
      a[i - j] for j, a in r["predictions"] if i // 4 == j // 4 and 0 <= i - j < len(a)
    ]
    if not pending:
      raise ValueError("No chunk covers decision")
    if r["info"]["method"] == "act_first":
      yield pending[-1]
    else:
      yield np.average(pending, axis=0, weights=np.exp(-0.01 * np.arange(len(pending))))


def inspect(a, b):
  assert a["request"] == b["request"] and a["model"] == b["model"]
  for key in (
    "feed",
    "state",
    "success",
    "n",
    "physical_calls",
    "picked",
    "read",
    "landed",
    "warnings",
    "collisions",
    "method",
  ):
    assert a["info"].get(key) == b["info"].get(key), key
  assert len(a["packets"]) == len(b["packets"])
  for x, y in zip(a["packets"], b["packets"]):
    assert all(
      x.get(k) == y.get(k)
      for k in ("top", "reader", "depth", "placed", "monitor", "checks")
    )
  for key in ("actions", "frames", "times"):
    assert np.allclose(a[key], b[key], rtol=0.0, atol=2.0e-6), key
  assert a["phases"] == b["phases"]
  result = dict(
    seed=b["seed"],
    method=b["info"]["method"],
    status=b["info"]["state"],
    frames=len(b["frames"]),
    commands=len(b["actions"]),
    model=b["model"],
    feed=b["info"]["feed"],
  )
  if b["model"] and b["actions"]:
    raw = np.array(b["base_actions"])[:, :6]
    predicted = np.asarray(list(aggregates(b)))[:, :6]
    err = float(np.abs(raw - predicted).max())
    assert err < 2e-6, err
    result["chunk_max_abs"] = err
  return result


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--verify-only", action="store_true")
  p.add_argument("--case", type=str)
  a = p.parse_args()
  cv2.setNumThreads(1)
  VERIFIED.mkdir(parents=True, exist_ok=True)
  checks = {}
  lab = Lab()
  try:
    for case in full():
      if a.case and case["id"] != a.case:
        continue
      for name in case["methods"]:
        key = case["id"] + "_" + name
        original = FINAL / (key + ".gz")
        copy = VERIFIED / (key + ".gz")
        try:
          before = json.loads(gzip.decompress(original.read_bytes()))
          if not copy.exists():
            if a.verify_only:
              raise FileNotFoundError(copy.name)
            regenerated = pack(lab.run(dict(**case["request"], method=name)))
          else:
            regenerated = copy.read_bytes()
          after = json.loads(gzip.decompress(regenerated))
          checks[key] = inspect(before, after)
          if not copy.exists():
            copy.write_bytes(regenerated)
          checks[key].update(
            first_sha256=fingerprint(original), verified_sha256=fingerprint(copy)
          )
        except Exception:
          print("Mismatch", key, flush=True)
          raise
      print(len(checks), case["id"], flush=True)
  finally:
    lab.close()
  if not checks:
    raise ValueError("Empty gallery")
  if not a.case:
    summary = dict(
      count=len(checks),
      frames=sum(x["frames"] for x in checks.values()),
      commands=sum(x["commands"] for x in checks.values()),
      with_model=sum("chunk_max_abs" in x for x in checks.values()),
      max_reconstruction_error=max(x.get("chunk_max_abs", 0) for x in checks.values()),
    )
    save(OUT / "recordings.json", dict(summary=summary, checks=checks))
    print(summary, flush=True)


if __name__ == "__main__":
  main()
