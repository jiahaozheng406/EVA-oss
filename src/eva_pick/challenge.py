"""Feasible, marker-free two-item tests, plus a paired transfer check on single objects."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

from . import HERE, OUT
from .bench import ORDINARY, POINTS, groups, paths
from .bench import ROOT as SINGLE
from .dataset import fingerprint, load, raw_save, read, save, table
from .deploy import model_file, policy
from .episode import Bench, digest
from .layout import feasible
from .pair import PairBench
from .pair_data import blocks
from .pair_scene import DUOS
from .shelf import BINS, pantry_blocks

ROOT = OUT / "challenge"
DUAL = ("plain", "mix", "glare", "offset")
INIT = (31, 47, 73)
CHALLENGE = (
  "legacy",
  "geometry",
  "rule_active",
  "bc_active",
  "active",
  "mix_bc",
  "mix_act",
  "mix_open",
  "mix",
)
TRANSFER = ("mix", "mix_bc", "wrist")
TRIALS = ("dual", "transfer", "robust", "shelf")


def jobs(mode):
  if mode == "shelf":
    return pantry_blocks("shelf") + pantry_blocks("shelf_motion")
  if mode == "dual":
    return [j for domain in DUAL for j in blocks(domain)]
  if mode == "transfer":
    return [j for domain in ORDINARY for j in groups(domain)]
  if mode == "robust":
    return [(s, k, g[:1]) for domain in DUAL for s, k, g in blocks(domain)]
  raise ValueError(mode)


def models(mode):
  if mode == "shelf":
    return [
      (m, 31) for m in ("legacy", "rule_active", "bc_active", "active", "mix", "mix_bc")
    ]
  if mode == "dual":
    return [(m, 31) for m in CHALLENGE]
  if mode == "transfer":
    return [(m, 31) for m in TRANSFER]
  if mode == "robust":
    return [("mix", n) for n in INIT[1:]]
  raise ValueError(mode)


def prep(mode):
  out = ROOT / mode
  todo = jobs(mode)
  scen = [dict(split=s, key=k, **t.data()) for s, k, g in todo for t in g]
  if mode != "transfer":
    assert all(feasible(t) for s, k, g in todo for t in g)
    assert not {r["seed"] for r in scen} & {
      t.seed for p in ("fit", "valid") for _, _, g in blocks(p) for t in g
    }
  assert len({r["seed"] for r in scen}) == len(scen)
  deps = [
    "challenge",
    "deploy",
    "shelf",
    "pair",
    "pair_scene",
    "bare",
    "layout",
    "pair_data",
    "world",
    "episode",
    "vision",
    "control",
    "policy",
    "features",
    "registration",
    "plant",
  ]
  cfg = dict(
    study=mode,
    models=[[m, n] for m, n in models(mode)],
    scenes=len(scen),
    rollouts=len(scen) * len(models(mode)),
    code={k: fingerprint(HERE / (k + ".py")) for k in deps},
    weights={
      p.relative_to(OUT).as_posix(): fingerprint(p)
      for m, n in models(mode)
      for p in [model_file(m, n)]
      if p
    },
    success="Two actual transfers in a continuous simulation, requested color order, bottom color confirmation, both items on receiving tray at end. Same stability thresholds as single. Axial angle modulo 180 deg within 5 deg, circular tin unscored. First delivered item's second displacement <=1 mm. Single transfer uses original criteria.",
    pairs=[list(g) for g in (BINS if mode == "shelf" else DUOS)],
    hypothesis="Does adding joint training on unmarked dual-item demonstrations improve transfer to dual tasks and preserve single-task performance?",
  )
  dst = out / "protocol.json"
  if dst.exists():
    if load(dst) != cfg:
      raise ValueError("Protocol changed")
  else:
    save(out / "scenes.json", scen)
    save(dst, cfg)
  return todo, cfg


def target(mode, domain, k):
  d = ROOT / mode / domain
  return d / "records" / (k + ".csv"), d / "data" / (k + ".npz")


def run(mode, job):
  cv2.setNumThreads(1)
  domain, k, g = job
  index, arr = target(mode, domain, k)
  if index.exists() and arr.exists():
    prev = read(index)
    if [(int(e["seed"]), e["method"], int(e["init"])) for e in prev] != [
      (t.seed, m, n) for t in g for m, n in models(mode)
    ]:
      raise ValueError(index)
    return domain, len(prev)
  rows = []
  data = {}
  twin = mode != "transfer"
  if not twin:
    file, _ = paths("main", domain, k)
    with np.load(file, allow_pickle=False) as f:
      feeds = [(f[f"rgb_{i}"], f[f"z_{i}"]) for i in range(len(g))]
  with PairBench() if twin else Bench() as bench:
    for i, c in enumerate(g):
      feed = bench.photograph(c) if twin else feeds[i]
      if twin:
        data[f"rgb_{i}"], data[f"z_{i}"] = feed
      for m, n in models(mode):
        d = bench.run(c, policy(m, n, verify=False), feed, record=True)
        r = d["info"]
        b = bench.b
        if r["feed"] != digest(*feed):
          raise ValueError("Sensor mutation")
        for v in POINTS:
          data[f"{i}_{m}_{n}_{v}"] = np.asarray(d[v], "f4")
        key = f"{i}_{m}_{n}"
        data[key + "_d"] = np.stack(
          [np.concatenate(([x[0] * b.dt], x[2], x[5], x[6])) for x in b.records]
        ).astype("f4")
        for a, p in enumerate(d["packets"] if twin else [d]):
          for name in ("read", "rgb"):
            if p.get(name) is not None and (
              name != "rgb" or a > 0 or p.get("initial") is not None
            ):
              data[f"{key}_{name}_{a}"] = cv2.imencode(
                ".png", p[name][:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]
              )[1]
          if a > 0 or p.get("initial") is not None:
            data[f"{key}_depth_{a}"] = p["depth"]
        rows.append(
          dict(
            split=domain,
            shard=k,
            idx=i,
            init=n,
            actions_hash=digest(data[key + "_actions"]),
            first4=digest(data[key + "_actions"][:4]),
            **r,
          )
        )
  raw_save(arr, data)
  table(index, rows)
  return domain, len(rows)


def finish(mode):
  dst = ROOT / mode
  rows = []
  dig = {}
  for s, k, _ in jobs(mode):
    idx, arr = target(mode, s, k)
    rows.extend(read(idx))
    for p in (idx, arr):
      dig[p.relative_to(dst).as_posix()] = fingerprint(p)
  if mode == "robust" or (
    mode == "transfer" and (SINGLE / "main" / "results.csv").exists()
  ):
    other = read(
      (SINGLE / "main" if mode == "transfer" else ROOT / "dual") / "results.csv"
    )
    ref = {int(r["seed"]): r["feed"] for r in other}
    if not all(r["feed"] == ref[int(r["seed"])] for r in rows):
      raise ValueError("Unpaired observations")
  table(dst / "results.csv", rows)
  for path in ("scenes.json", "protocol.json", "results.csv"):
    dig[path] = fingerprint(dst / path)
  save(dst / "manifest.json", dig)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--study", choices=TRIALS, default="dual")
  p.add_argument("--workers", type=int, choices=range(1, 7), default=3)
  a = p.parse_args()
  todo, cfg = prep(a.study)
  start = time.monotonic()
  print(a.study, len(todo), cfg["rollouts"], flush=True)
  total = 0
  with ProcessPoolExecutor(max_workers=a.workers) as pool:
    for i, r in enumerate(
      as_completed([pool.submit(run, a.study, j) for j in todo]), 1
    ):
      s, n = r.result()
      total += n
      print(
        s,
        i,
        len(todo),
        total,
        cfg["rollouts"],
        round(time.monotonic() - start, 1),
        flush=True,
      )
  finish(a.study)
  print("finished", a.study, total, flush=True)


if __name__ == "__main__":
  main()
