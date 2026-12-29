"""Frozen observation interventions, diagnostic predictions only, not rollout scores.

Replay the logged, on-policy measurements at the same controller stage.
Change one packet field at a time. This measures input dependence of the
neural controller, separate from the trajectory-level comparisons.
"""

import cv2
import numpy as np

from . import OUT
from .bench import groups, paths
from .control import tip
from .dataset import save, table
from .features import cues, pixels, runtime
from .policy import checked
from .vision import choose, observe, tiles

LABELS = (
  "unchanged",
  "swap_pixels",
  "swap_geometry",
  "swap_encoder",
  "swap_visual_packet",
)
PHASES = (1, 3, 5)


def acquire():
  packets = []
  for split in ("known", "new_shape"):
    for s, k, items in groups(split):
      path, _ = paths("main", s, k)
      with np.load(path, allow_pickle=False) as f:
        for j, c in enumerate(items):
          key = f"{j}_act_fk_31_"
          a = f[key + "actions"]
          if len(a) != 8:
            continue
          o = observe(f[f"rgb_{j}"], f[f"z_{j}"])
          frame = tiles(o, choose(o))
          bottom = cv2.imdecode(f[key + "reader"], cv2.IMREAD_COLOR)[:, :, ::-1]
          bottom = cv2.resize(bottom, (64, 64), interpolation=cv2.INTER_AREA)
          panels = [pixels(frame, np.zeros_like(bottom)), pixels(frame, bottom)]
          packet = dict(
            seed=c.seed,
            kind=c.kind,
            actions=a,
            vision=np.stack(panels),
            geometry=cues(f[key + "fields"]),
            joints=f[key + "encoder"],
          )
          packets.append(packet)
  return packets


def replay(net, source, other, mode):
  chunks = []
  fused = []
  for t in range(6):
    if t % 4 == 0:
      chunks = []
    x = other if mode in ("swap_pixels", "swap_visual_packet") else source
    g = other if mode in ("swap_geometry", "swap_visual_packet") else source
    q = other if mode == "swap_encoder" else source
    obs = dict(
      vision=x["vision"][None, t // 4],
      geometry=g["geometry"][None, t],
      joints=q["joints"][None, t],
      phase=np.array([t], "i8"),
    )
    pred = net.run(["actions"], obs)[0][0]
    chunks.append((t, pred))
    group = [p[t - i] for i, p in chunks]
    fused.append(
      np.average(group, axis=0, weights=np.exp(-0.01 * np.arange(len(group))))
    )
  return np.stack(fused)


def delta(q, b):
  a = tip(q[:6])
  u = tip(b[:6])
  return float(np.linalg.norm(a[:3, 3] - u[:3, 3]) * 1000), float(
    np.rad2deg(
      np.arccos(np.clip(((a[:3, :3] * u[:3, :3]).sum() - 1.0) * 0.5, -1.0, 1.0))
    )
  )


def main():
  cv2.setNumThreads(1)
  queue = acquire()
  net = runtime(str(checked("act_fk", 31)))
  assert len(queue) == 330
  idx = np.random.default_rng(70201).permutation(len(queue))
  partner = np.zeros_like(idx)
  partner[idx] = np.roll(idx, 1)
  rows = []
  axis = []
  difference = []
  for i, x in enumerate(queue):
    y = queue[partner[i]]
    assert x["seed"] != y["seed"]
    reference = replay(net, x, y, LABELS[0])
    difference.append(float(abs(reference - x["actions"][:6]).max()))
    for mode in LABELS[1:]:
      z = replay(net, x, y, mode)
      for t in PHASES:
        mm, deg = delta(reference[t], z[t])
        rows.append(
          dict(
            seed=x["seed"],
            alternate=y["seed"],
            stage=t,
            condition=mode,
            change_mm=mm,
            change_deg=deg,
          )
        )
    for j in range(6):
      for t in PHASES:
        q = reference[t].copy()
        q[j] = y["actions"][t, j]
        mm, deg = delta(q, reference[t])
        axis.append(
          dict(
            seed=x["seed"],
            alternate=y["seed"],
            stage=t,
            axis=j + 1,
            change_mm=mm,
            change_deg=deg,
          )
        )
  stats = {}
  for t in PHASES:
    for cond in LABELS[1:]:
      samples = [r for r in rows if r["stage"] == t and r["condition"] == cond]
      stats[f"{t}_{cond}"] = {
        k: np.percentile([p[k] for p in samples], [50, 95]).tolist()
        for k in ("change_mm", "change_deg")
      }
  stats.update(
    records=len(queue),
    max_output_delta=max(difference),
    pair_seed=70201,
    labels="p50,p95; t=1 pickup,t=3 inspection pose,t=5 placement; change from original predicted TCP, not achieved placement errors",
  )
  if max(difference) > 2.0e-5:
    raise ValueError(f"Actor replay mismatch {max(difference)}")
  table(OUT / "intervention" / "observations.csv", rows)
  table(OUT / "intervention" / "axes.csv", axis)
  save(OUT / "intervention" / "metrics.json", stats)
  print("actions", stats["records"], max(difference), flush=True)
  for q in LABELS[1:]:
    print(q, stats["1_" + q], flush=True)


if __name__ == "__main__":
  main()
