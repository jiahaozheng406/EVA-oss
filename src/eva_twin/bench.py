"""Matched physical trials. The planner sees only the feed camera RGB."""

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import mujoco as mj
import numpy as np
from scipy.stats import binomtest

from . import OUT
from . import part as P
from .arm import rz
from .motion import Cell, Seal
from .scene import build
from .target import Observation, corrupt, observe, plan

METHODS = ("fixed", "rim", "patch", "blend", "locked", "balanced")
GROUPS = ("standard", "offset", "stress")
TEST_START = 742600
PILOT_START = 20000
ANGLES = (-140.0, -84.0, -28.0, 28.0, 84.0, 140.0)
BASE = OUT / "handling"


def case(seed):
  rng = np.random.default_rng(seed)
  k = seed % 3
  xy = P.PICK + rng.uniform([-0.014, -0.018], [0.014, 0.018])
  yaw = rng.uniform(-np.pi, np.pi)
  norm = rng.uniform(*[(0.0, 0.005), (0.011, 0.0145), (0.012, 0.0175)][k])
  angle = rng.uniform(-np.pi, np.pi)
  off = norm * np.array([np.cos(angle), np.sin(angle)])
  while np.linalg.norm(abs(off) + P.PLATE / 2) > 0.0797:
    off *= 0.985
  eye = P.PICK + rng.uniform(-1, 1, 2) * (0.0006 if k != 2 else 0.0016)
  pressure = rng.uniform(*[(14, 22), (12, 18), (6, 10)][k])
  mass = rng.uniform(*[(0.130, 0.170), (0.130, 0.170), (0.145, 0.199)][k])
  return xy, yaw, off, eye, pressure, mass


def frame(cell, renderer, seed):
  xy, yaw, off, eye, pressure, mass = case(seed)
  # Keep the stopped-belt feed independent of which dynamic trial ran last.
  if cell.m.body_mass[cell.sample] != cell.reference_mass:
    adjust_mass(cell, cell.reference_mass)
  cell.reset(xy, yaw, Seal(pressure), off)
  cell.m.cam_pos[cell.m.camera("feed").id, :2] = eye
  mj.mj_forward(cell.m, cell.d)
  renderer.update_scene(cell.d, camera="feed")
  rgb = corrupt(renderer.render(), np.random.default_rng(seed + 1999), seed % 3 == 2)
  return rgb, observe(rgb)


def adjust_mass(b, mass):
  m = b.m
  # Always scale the immutable reference, so varying process-pool assignment
  # cannot accumulate rounding differences in equality/contact forces.
  m.body_inertia[b.sample] = b.reference_inertia * (mass / b.reference_mass)
  m.body_mass[b.sample] = mass


def run(cell, seed, obs, method, angles=ANGLES):
  xy, yaw, off, eye, pressure, mass = case(seed)
  adjust_mass(cell, mass)
  cell.reset(xy, yaw, Seal(pressure), off)
  cam_rc = None if obs is None else float(np.linalg.norm(obs.center - xy) * 1000)
  cam_pc = (
    None
    if obs is None
    else float(np.linalg.norm(obs.pad - xy - rz(yaw)[:2, :2] @ off) * 1000)
  )
  if method == "fixed":
    obs = Observation(P.PICK, P.PICK, 0.0, 0.0)
  cmd = plan(obs, method)
  reason = "no_detection"
  if cmd is not None:
    try:
      reason = "seal"
      if cell.acquire(cmd.xy, cmd.angle):
        reason = "scan"
        if all(cell.index(np.deg2rad(v)) for v in angles):
          reason = "placement"
          if cell.place(P.DROP + cmd.offset, cmd.angle):
            reason = "tolerance"
    except ValueError as exc:
      if "Unreachable" not in str(exc):
        raise
      reason = "workspace"
  if cell.broken:
    # Keep integrating the dropped object. No attempt to reattach.
    cell.command = cell.d.qpos[:6].copy()
    cell.hold(0.52, "fault")
    reason = "overload"
  elif reason == "seal":
    cell.hold(0.05, "rejected")
  metrics = cell.metrics()
  if metrics["contacts"]:
    reason = "contact"
  nview = sum(e["kind"] == "expose" for e in cell.events)
  success = metrics["success"] and nview == len(angles) and reason == "tolerance"
  if success:
    reason = "ok"
  return dict(
    seed=seed,
    group=GROUPS[seed % 3],
    method=method,
    success=int(success),
    status=reason,
    views=nview,
    suction_kpa=pressure,
    mass_g=mass * 1000,
    offset_mm=np.linalg.norm(off) * 1000,
    vision_rim_mm=cam_rc,
    vision_pad_mm=cam_pc,
    commanded_yaw_deg=None if cmd is None else np.rad2deg(cmd.angle),
    clearance_mm=None
    if cell.seal_clearance is None
    else min(cell.seal_clearance) * 1000,
    load_max_n=max(metrics["peak_load_n"]),
    air_max_n=max(metrics["free_peak_n"]),
    imbalance_n=metrics["imbalance_n"],
    rating_n=metrics["seal_rating_n"],
    limit_deg=metrics["limit_margin_deg"],
    peak_tracking_deg=metrics["peak_error_deg"],
    carry_error_mm=metrics["slip_mm"],
    saturated_steps=metrics["saturated"],
    placement_mm=metrics["placement_mm"],
    tilt_deg=metrics["tilt_deg"],
    seconds=metrics["seconds"],
    contacts=len(metrics["contacts"]),
    warnings=metrics["warnings"],
  )


def interval(k, n):
  it = binomtest(k, n).proportion_ci(0.95, method="wilson")
  return [float(it.low), float(it.high)]


def paired(x, y):
  a, b = np.asarray(x), np.asarray(y)
  gain, loss = int(sum(a > b)), int(sum(a < b))
  return dict(
    n=len(a),
    gains=gain,
    losses=loss,
    delta_pp=float(100 * np.mean(a - b)),
    mcnemar_exact_two_sided=binomtest(gain, gain + loss).pvalue if gain + loss else 1.0,
  )


def aggregate(rows):
  summary = {}
  for group in ["all", *GROUPS]:
    data = [r for r in rows if group == "all" or r["group"] == group]
    if not data:
      continue
    by_method = {
      k: sorted([r for r in data if r["method"] == k], key=lambda r: r["seed"])
      for k in METHODS
    }
    ref = by_method["balanced"]
    keys = [r["seed"] for r in ref]
    assert len(set(keys)) == len(keys)
    res = {}
    for k, part in by_method.items():
      assert keys == [r["seed"] for r in part]
      wins = sum(r["success"] for r in part)
      ok = [r for r in part if r["success"]]
      stats = dict(
        n=len(part),
        wins=wins,
        wilson95=interval(wins, len(part)),
        status={
          s: sum(r["status"] == s for r in part)
          for s in sorted({r["status"] for r in part})
        },
        balanced_vs_method=paired(
          [r["success"] for r in ref], [r["success"] for r in part]
        ),
      )
      for metric in (
        "placement_mm",
        "air_max_n",
        "imbalance_n",
        "seconds",
        "clearance_mm",
        "peak_tracking_deg",
        "carry_error_mm",
      ):
        if ok:
          stats["success_" + metric + "_median_p95"] = np.quantile(
            [r[metric] for r in ok], [0.5, 0.95]
          ).tolist()
      common = [(a, b) for a, b in zip(ref, part) if a["success"] and b["success"]]
      if common:
        stats["joint_success_n"] = len(common)
        for metric in ("air_max_n", "seconds", "placement_mm"):
          diffs = [a[metric] - b[metric] for a, b in common]
          stats["paired_balanced_minus_" + metric] = float(np.mean(diffs))
      res[k] = stats
    summary[group] = res
  return summary


_CELL = None


def worker(job):
  global _CELL
  if _CELL is None:
    cv2.setNumThreads(1)
    _CELL = Cell()
  return run(_CELL, *job)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--count", type=int, default=144)
  p.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
  p.add_argument("--pilot", action="store_true")
  args = p.parse_args()
  if not 1 <= args.count <= 2000 or not 1 <= args.workers <= 16:
    p.error("Count 1..2000, workers 1..16")
  first = PILOT_START if args.pilot else TEST_START
  out = BASE if not args.pilot else OUT.parents[1] / ".cache" / "eva_cad" / "pilot"
  out.mkdir(parents=True, exist_ok=True)
  cv2.setNumThreads(1)
  jobs = []
  cell = Cell(build())
  raw = []
  with mj.Renderer(cell.m, 288, 384) as renderer:
    for seed in range(first, first + args.count):
      rgb, obs = frame(cell, renderer, seed)
      if seed < first + 3:
        if not cv2.imwrite(str(out / f"input_{seed}.png"), rgb[:, :, ::-1]):
          raise OSError("Unable to save RGB")
      raw.append(
        dict(
          seed=seed,
          center=None if obs is None else obs.center.tolist(),
          pad=None if obs is None else obs.pad.tolist(),
          axis=None if obs is None else obs.axis,
          shape_error=None if obs is None else obs.shape_error,
        )
      )
      jobs.extend((seed, obs, k) for k in METHODS)
  (out / "observations.json").write_text(
    json.dumps(raw, indent=2) + "\n", encoding="utf8"
  )
  print(
    len(raw), "images", sum(r["center"] is not None for r in raw), "valid", flush=True
  )
  rows = []
  with (
    ProcessPoolExecutor(max_workers=args.workers) as pool,
    (out / "trials.csv").open("w", encoding="utf8", newline="") as f,
  ):
    for i, row in enumerate(pool.map(worker, jobs)):
      if not i:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
      writer.writerow(row)
      rows.append(row)
      if (i + 1) % 36 == 0:
        f.flush()
        print(f"{i + 1}/{len(jobs)}", flush=True)
  result = aggregate(rows)
  (out / "summary.json").write_text(
    json.dumps(result, indent=2) + "\n", encoding="utf8"
  )
  for group, res in result.items():
    print(group, {k: v["wins"] for k, v in res.items()})


if __name__ == "__main__":
  main()
