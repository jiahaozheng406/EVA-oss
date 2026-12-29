"""Validate record counts, geometry, motion provenance and recoverable source versions."""

import argparse
import hashlib
from collections import Counter

import numpy as np

from . import HERE, OUT
from .bench import ROOT as SINGLE
from .challenge import ROOT as DUAL
from .dataset import DATA, blocks, fingerprint, load, read, save
from .features import ACTORS
from .optics_bench import DEST as SENSORS
from .pair_data import ROOT as PAIRS
from .pair_data import blocks as pairs
from .policy import SEEDS
from .policy import checked as verified_actor
from .world import TABLE

# The recorded code remains immutable. Two packaging edits are pinned to
# exact before/after bytes. Other source changes require a new evaluation.
EDITS = {
  "__init__.py": (
    "7dc3674060590f9182c5015fa32a7f07c710412e8728e8908680aa49c3163a27",
    "01f37f774a1dd451331292832566b51f60aca2c167c9f7e53433c47ae3aadcb4",
    "viewer path fallback",
  ),
  "shelf.py": (
    "8d3610b2517353cc58bf261b3988f5608e12cde3b48c4aaaf38736952f56cb21",
    "1a0475f7947d5f7f2eba6514716b9cb16755f7a5cead1721b57870c5fbc542b7",
    "YCB source link only",
  ),
}


def check_source(path, expected, counts=None):
  actual = fingerprint(path)
  if actual == expected:
    return
  change = EDITS.get(path.name)
  if not change or (expected, actual) != change[:2]:
    raise ValueError(f"Unrecognized source change in {path.name}")
  if counts is not None:
    counts[change[2]] += 1
  else:
    print("Source edition", path.name, change[2])


def check_files(folder, values, counts=None):
  if counts is not None:
    from .package import include

  for k, v in values.items():
    path = folder / k
    if not path.resolve().is_relative_to(folder.resolve()):
      raise ValueError("Invalid manifest path")
    if (
      counts is not None
      and path.suffix == ".npz"
      and not path.exists()
      and not include(path)
    ):
      counts["raw archives outside this edition"] += 1
      continue
    if fingerprint(path) != v:
      raise ValueError(str(path))
    if counts is not None:
      counts["verified entries"] += 1
  return len(values)


def footprint_z(c, records):
  # Sweep the oriented bottom support extrema at every recorded frame.
  # qpos begins at record index 1, first 6 are the arm.
  v = records[:, 7:14].astype(float)
  h = c.item.height
  w, x, y, z = v[:, 3:].T
  X, Y, Z = 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)
  extent = []
  for typ, u, t, a, b in c.item.pieces:
    support = a * np.hypot(X, Y) if typ == "disk" else a * np.abs(X) + b * np.abs(Y)
    extent.append(X * u + Y * t - support)
  return (v[:, 2] - TABLE) * 1000 - h * Z + np.min(extent, axis=0)


def training():
  result = {}
  split_ids = {}
  for label, folder, select in (("single", DATA, blocks), ("pairs", PAIRS, pairs)):
    for split in ("fit", "valid"):
      root = folder / split
      files = load(root / "manifest.json")
      nm = check_files(root, files["digests"])
      rows = read(root / "index.csv")
      checked = 0
      ids = set()
      greatest = []
      width = []
      for _, key, g in select(split):
        samples = root / "samples" / (key + ".npz")
        with np.load(samples, allow_pickle=False) as f:
          seeds = f["seed"].tolist()
          ids.update(seeds)
          flds = f["fields"]
          assert not np.any(flds[:, :4, 8:14])
          assert np.all(flds[:, 4:, 8] != 0)
          assert f["actions"].shape == (len(seeds), 8, 7)
          assert f["image"].shape == (len(seeds), 64, 64, 6)
          assert f["reader"].shape == (len(seeds), 64, 64, 3)
          assert np.all(np.diff(f["sample_times"], axis=1) > 0.0)
        metrics = read(root / "records" / (key + ".csv"))
        assert [int(r["seed"]) for r in metrics] == [c.seed for c in g]
        good = [int(r["seed"]) for r in metrics if int(r["success"])]
        if label == "pairs":
          assert seeds == [i * 10 + j for i in good for j in range(2)]
          assert all(
            int(r["completed"]) == 2
            and int(r["wrong"]) == 0
            and float(r["first_shift_mm"]) <= 1.0
            for r in metrics
            if int(r["success"])
          )
          greatest.extend(
            float(r["penetration_mm"]) for r in metrics if int(r["success"])
          )
          checked += len(good)
        else:
          assert seeds == good
          with np.load(root / "traces" / (key + ".npz"), allow_pickle=False) as record:
            for c, m in zip(g, metrics):
              seq = record[str(c.seed)]
              assert (
                seq.shape[1] == 32
                and np.all(np.isfinite(seq))
                and np.all(np.diff(seq[:, 0]) > 0.0)
              )
              if not int(m["success"]):
                continue
              err = np.linalg.norm(seq[-1, 7:9].astype(float) * 1000 - c.target[:2])
              assert abs(err - float(m["placement_mm"])) < 0.0001
              assert np.any(seq[:, -6:-3] == 1) and not np.any(seq[-1, -6:-3])
              greatest.append(max(0.0, -float(min(footprint_z(c, seq)))))
              width.append(float(np.degrees(np.ptp(seq[:, 1:7], axis=0)).min()))
              checked += 1
      assert checked == sum(int(r["success"]) for r in rows)
      assert len(ids) == checked * (2 if label == "pairs" else 1)
      split_ids[label, split] = ids
      info = dict(
        scenes=len(rows),
        completed=checked,
        trajectories=len(ids),
        pre_release_frames_checked=(label == "single"),
        files=nm,
        states=dict(Counter(x["state"] for x in rows)),
        penetration_tag="max nominal bottom projection below table at 50 Hz"
        if label == "single"
        else "peak contact penetration at physics rate",
        penetration_mm=np.percentile(greatest, [50, 95, 99, 100]).tolist(),
        smallest_axis_range_deg=min(width) if width else None,
      )
      result[label + "_" + split] = info
      print(label, split, info, flush=True)
  for key, one in split_ids.items():
    for k, two in split_ids.items():
      if key != k:
        assert not one & two
  save(OUT / "validated_data.json", result)
  return split_ids


def weights(keys, *, verify=False):
  evidence = {}
  for tag, ns in (("r1", SEEDS), ("r2", SEEDS)):
    for seed in ns:
      for name in (
        ("act_fk",) if seed != 31 and tag == "r2" else ("act_fk", "act", "bc")
      ):
        loc = ACTORS / tag / f"{name}_{seed}"
        cfg = load(loc / "config.json")
        res = load(loc / "result.json")
        for split in ("fit", "valid"):
          target = keys["single", split]
          if tag == "r2":
            target = target | keys["pairs", split]
          assert set(cfg[split + "_keys"]) == target
        assert cfg["options"]["epochs"] == 80
        trace = read(loc / "training.csv")
        assert len(trace) == 80 and res["best"]["switch_error"] == 0
        assert (
          abs(min(float(r["score"]) for r in trace) - res["best"]["score"]) < 1.0e-6
        )
        assert res["onnx_max_abs"] < 0.0002
        assert res["deploy_sha"] == fingerprint(loc / "actor.onnx")
        assert res["parameters_sha"] == fingerprint(loc / "actor.npz")
        diffs = [n for n, h in cfg["sources"].items() if fingerprint(HERE / n) != h]
        if diffs:
          assert diffs == ["fit.py"]
          src = (HERE / "fit.py").read_bytes().replace(b"CACHE, HERE", b"HERE, CACHE")
          assert hashlib.sha256(src).hexdigest() == cfg["sources"]["fit.py"]
        evidence[tag + "/" + loc.name] = dict(
          steps=cfg["steps"],
          epochs=len(trace),
          best=res["best"]["epoch"],
          onnx=res["deploy_sha"],
          max_delta=res["onnx_max_abs"],
          source_import_order_only=bool(diffs),
        )
  if verify:
    assert load(OUT / "validated_models.json") == evidence
  else:
    save(OUT / "validated_models.json", evidence)


def check_eval(folder, counts=None):
  count = check_files(folder, load(folder / "manifest.json"), counts)
  spec = load(folder / "protocol.json")
  checkpoints = spec.get("weights", spec.get("models", {}))
  if isinstance(checkpoints, dict):
    for key, v in checkpoints.items():
      assert fingerprint(OUT / key) == v
  if "checkpoint" in spec:
    assert fingerprint(verified_actor("act_fk", 31, "r2")) == spec["checkpoint"]
  if "optics" in spec:
    assert fingerprint(OUT / "optics" / "segment.onnx") == spec["optics"]
    assert fingerprint(verified_actor("act_fk", 31, "r1")) == spec["act"]
  if "rank" in spec:
    assert fingerprint(OUT / "grasp" / "rank.onnx") == spec["rank"]
    for tag, h in spec["checkpoints"].items():
      assert fingerprint(verified_actor("act_fk", 31, tag)) == h
  if "code" in spec or "sources" in spec:
    for key, v in spec.get("code", spec.get("sources")).items():
      py = key if key.endswith(".py") else key + ".py"
      check_source(HERE / py, v, counts)
  if "rank" in spec:
    rows = read(folder / "single.csv") + read(folder / "pair.csv")
  else:
    rows = read(folder / "results.csv")
  assert len(rows) == spec.get("runs", spec.get("rollouts", spec.get("trials")))
  ids = set()
  observed = {}
  good = 0
  for r in rows:
    seed = int(r["seed"])
    method = r["method"]
    key = (seed, method, r["init"], r.get("camera", r.get("route_expected")))
    assert key not in ids
    ids.add(key)
    if seed in observed:
      assert r["feed"] == observed[seed]
    observed[seed] = r["feed"]
    if not int(r["success"]):
      continue
    good += 1
    dual = r["task"] == "pair"
    need = 2 if dual else 1
    assert r["state"] == "ok"
    if "verification_threshold" in spec and method not in (
      "mono_no_check",
      "mono_color",
    ):
      assert (
        int(r["checked"]) == 2
        and min(float(r[k]) for k in ("check0", "check1"))
        >= spec["verification_threshold"]
      )
    if "coverage" in spec:
      assert int(r["goal_ok"]) and float(r["final_overlap"]) >= spec["coverage"]
    assert all(
      int(r[k]) == need for k in ("picked", "lifted", "read", "landed", "vented")
    )
    assert int(r["n"]) == 8 * need
    assert int(r["learned_steps"]) in (0, 8 * need)
    if int(r["physical_calls"]):
      assert int(r["learned_steps"]) == 8 * need
      if (
        not dual
        and method != "wrist"
        and method not in spec.get("replace", {})
        and not spec.get("slope_adapter")
      ):
        assert float(r["q_correction"]) == 0.0
    assert not any(int(r[k]) for k in ("warnings", "saturation", "collisions"))
    assert float(r["placement_mm"]) <= 6.0 and float(r["angle_deg"]) <= 5.0
    assert float(r["min_limit"]) > 0.0
    if dual:
      assert int(r["first"]) == int(r["read_0"]) == 1 - int(r["read_1"])
      assert float(r["first_shift_mm"]) <= 1.0
    else:
      assert int(r["route_expected"]) == int(r["route"])
  return dict(
    files=count,
    rows=len(rows),
    n_seeds=len(observed),
    successes=good,
    highest_contact_penetration_mm=max(
      float(r["penetration_mm"]) for r in rows if int(r["success"])
    ),
  )


def audit_eval(counts=None):
  checked = {}
  for base, names in (
    (SINGLE, ("main", "repeat", "counter")),
    (DUAL, ("dual", "shelf", "robust", "transfer")),
  ):
    for name in names:
      checked[name] = check_eval(base / name, counts)
      print(name, checked[name], flush=True)
  checked["sensor"] = check_eval(SENSORS, counts)
  for kind, group in (
    ("rank", "grasp/rollout"),
    ("axis", "ablation"),
    ("scale", "scale"),
    ("incline", "incline/rollout"),
    ("incline_vision", "incline/exposure"),
    ("near", "clearance"),
    ("tight", "tight"),
    ("templates", "templates"),
    ("sketch", "sketch"),
    ("mono", "mono"),
    ("tracking", "tracking"),
  ):
    checked[kind] = check_eval(OUT / group, counts)
    print(kind, checked[kind], flush=True)
  incline = OUT / "incline"
  cases = {}
  for label in ("fit", "valid"):
    manifest = load(incline / "data" / (label + ".json"))
    assert manifest["file"] == fingerprint(incline / "data" / (label + ".npz"))
    assert manifest["config"]["inputs"] == fingerprint(DATA / label / "manifest.json")
    with np.load(incline / "data" / (label + ".npz"), allow_pickle=False) as f:
      q = f["q"]
      assert q.shape == (manifest["valid"], 6) and f["y"].shape == q.shape
      assert np.isfinite(f["y"]).all()
      cases[label] = set(f["source"].tolist())
  assert not cases["fit"] & cases["valid"]
  for seed in SEEDS:
    p = incline / "models" / str(seed)
    res = load(p / "result.json")
    assert res["state"] == fingerprint(p / "slope.npz") and res["onnx"] == fingerprint(
      p / "slope.onnx"
    )
    assert res["delta"] < 1.0e-5 and res["checks"] == 96
    assert (
      min(float(r["score"]) for r in read(p / "learning.csv")) == res["best"]["score"]
    )
  folder = OUT / "templates"
  switches = read(folder / "switches.csv")
  assert len(switches) * 2 == load(folder / "protocol.json")["extra"]
  original = {
    x["seed"]: x for x in read(folder / "results.csv") if x["method"] == "outline"
  }
  assert all(
    r["goal"] != r["alt"]
    and r["source"] == original[r["seed"]]["source_feed"]
    and r["goal"] == original[r["seed"]]["goal_feed"]
    for r in switches
  )
  for m in ("prefix", "both", "reroute", "no_action"):
    assert sum(int(r[m]) for r in switches) == load(folder / "switches.json")[m]
  checked["swap_missing"] = dict(rows=len(switches) * 2, n_seeds=len(switches))
  order = OUT / "order"
  info = load(order / "protocol.json")
  assert info["weights"] == fingerprint(verified_actor("act_fk", 31, "r2"))
  rows = read(order / "results.csv")
  scenes = {x["seed"] for x in info["scenes"]}
  assert len(rows) == 2 * len(scenes)
  wins = 0
  for sid in scenes:
    a, b = [r for r in rows if int(r["seed"]) == sid]
    assert a["frame"] == b["frame"] and {a["first"], b["first"]} == {"0", "1"}
    wins += int(
      a["prefix"] != b["prefix"]
      and all(
        r["first"] == r["read_first"]
        and r["first"] != r["read_second"]
        and int(r["success"])
        for r in (a, b)
      )
    )
  assert wins == load(order / "metrics.json")["correct_pairs"]
  checked["order"] = dict(rows=len(rows), n_seeds=len(scenes), both=wins)
  if counts is None:
    save(OUT / "validated_studies.json", checked)
  else:
    assert load(OUT / "validated_studies.json") == checked


def release():
  """Recompute the public edition without overwriting any reference results."""
  from . import CACHE, study
  from .portable import verify_samples

  if not __debug__:
    raise RuntimeError("Run checks without Python optimization flags")
  counts = Counter()
  keys = {}
  for label, folder in (("single", DATA), ("pairs", PAIRS)):
    for split in ("fit", "valid"):
      root = folder / split
      manifest = load(root / "manifest.json")["digests"]
      check_files(root, manifest, counts)
      ids = set()
      for k in manifest:
        if k.startswith("samples/") and k.endswith(".npz"):
          with np.load(root / k, allow_pickle=False) as d:
            ids.update(d["seed"].tolist())
      keys[label, split] = ids

  samples = verify_samples()
  assert all(
    not a.intersection(b) for k, a in keys.items() for j, b in keys.items() if j != k
  )
  weights(keys, verify=True)
  audit_eval(counts)
  dest = CACHE / "release-check"
  study.main(destination=dest)
  book = load(dest / "metrics.json")
  if book != load(OUT / "metrics.json") or read(dest / "summary.csv") != read(
    OUT / "summary.csv"
  ):
    raise ValueError("Recomputed statistics differ from the published tables")
  print(
    "Release verified", dict(counts), samples, sum(book["attempts"].values()), "runs"
  )


def main():
  p = argparse.ArgumentParser()
  p.add_argument(
    "--scope", choices=("data", "results", "all", "release"), default="all"
  )
  a = p.parse_args()
  if a.scope == "release":
    return release()
  if a.scope != "results":
    keys = training()
    if a.scope == "all":
      weights(keys)
  if a.scope != "data":
    audit_eval()


if __name__ == "__main__":
  main()
