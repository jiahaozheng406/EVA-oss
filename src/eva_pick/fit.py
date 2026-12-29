"""Train on completed physics demonstrations. Fit normalizers only on fit.

Checkpoint selection uses validation-only TCP/rotation errors, with no
closed-loop evaluation samples or simulator labels in the policy input.
"""

import argparse
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch

from eva_twin.arm import LINKS
from eva_twin.part import TOOL

from . import CACHE, HERE
from .dataset import DATA, fingerprint, gather, save, table
from .features import ACTORS, cues, pixels, runtime
from .model import construct, scales, training_loss


def tcp(q, need_jac=False):
  """Vectorized original-URDF kinematics; used for metrics and loss only."""
  R = np.eye(3)
  pos = np.zeros(3)
  A = []
  origins = []
  for n, link in enumerate(LINKS[1:]):
    a = q[..., n]
    c = np.cos(a)
    s = np.sin(a)
    m = np.zeros((*a.shape, 3, 3))
    m[..., 0, 0] = m[..., 1, 1] = c
    m[..., 1, 0] = s
    m[..., 0, 1] = -s
    m[..., 2, 2] = 1.0
    pos = pos + R @ link.mount[:3, 3]
    R = R @ link.mount[:3, :3] @ m
    if need_jac:
      A.append(R[..., 2])
      origins.append(np.broadcast_to(pos, R[..., 2].shape))
  p = pos + R[..., 2] * TOOL
  if not need_jac:
    return p, R
  A = np.stack(A, axis=-2)
  dP = np.cross(A, p[..., None, :] - np.stack(origins, axis=-2))
  return np.concatenate([dP, A], -1).swapaxes(-1, -2).astype("f4")


def panels(data, device):
  # Only one copy per visual update. No access to future images on the pickup leg.
  ims = data["image"]
  code = data["reader"]
  out = torch.empty((len(ims), 2, 9, 32, 32), dtype=torch.float32, device=device)
  for i in range(0, len(ims), 96):
    part = slice(i, i + 96)
    for j in range(2):
      tile = pixels(ims[part], code[part] if j else np.zeros_like(code[part]))
      out[part, j] = torch.as_tensor(tile, device=device)
  return out


class Samples:
  def __init__(self, data, device, mean, spread, horizon, phys=False):
    self.count = len(data["seed"])
    self.seed = data["seed"]
    self.a = data["actions"]
    self.cam = panels(data, device)
    self.feature = torch.as_tensor(cues(data["fields"]), device=device)
    self.enc = torch.as_tensor(data["encoder"], device=device)
    self.horizon = horizon
    labels = data["actions"].copy()
    labels[:, :, :6] = (labels[:, :, :6] - mean) / spread
    self.labels = torch.as_tensor(labels, device=device)
    self.j = (
      torch.as_tensor(tcp(self.a[:, :, :6], True), device=device) if phys else None
    )
    self.offset = torch.arange(horizon, device=device)

  def batch(self, ids):
    obj = ids // 8
    t = ids % 8
    inputs = (self.cam[obj, t // 4], self.feature[obj, t], self.enc[obj, t], t)
    u = t[:, None] + self.offset
    mask = u // 4 == t[:, None] // 4
    u = u.clamp(max=7)
    goal = self.labels[obj[:, None], u]
    # Do not expose even masked tokens from across the read barrier.
    goal = goal.masked_fill(~mask[:, :, None], 0)
    j = self.j[obj[:, None], u] if self.j is not None else None
    return inputs, goal, mask, j


def fuse(y, horizon):
  # Eager actions [N,8,H,7], averaged by age without crossing the code boundary.
  seq = []
  for t in range(8):
    start = max(t - t % 4, t + 1 - horizon)
    options = [y[:, k, t - k] for k in range(start, t + 1)]
    seq.append(
      np.average(options, axis=0, weights=np.exp(-0.01 * np.arange(len(options))))
    )
  return np.stack(seq, axis=1)


@torch.no_grad()
def validate(net, data):
  net.eval()
  parts = []
  for ids in torch.arange(data.count * 8, device=data.enc.device).split(320):
    x, _, _, _ = data.batch(ids)
    parts.append(net(*x).cpu().numpy())
  y = np.concatenate(parts).reshape(data.count, 8, net.horizon, 7)
  full = fuse(y, net.horizon)
  dp, dR = tcp(full[:, :, :6])
  pp, pR = tcp(data.a[:, :, :6])
  mm = 1000 * np.linalg.norm(dp - pp, axis=-1)
  deg = np.rad2deg(np.arccos(np.clip(((dR * pR).sum((-2, -1)) - 1) * 0.5, -1, 1)))
  changed = (full[:, :, 6] > 0.5) != (data.a[:, :, 6] > 0.5)
  qerr = np.rad2deg(abs(full[:, :, :6] - data.a[:, :, :6]))
  contact = mm[:, [1, 5]]
  axis = deg[:, [1, 5]]
  # Fixed selection objective on disjoint demonstrations only.
  score = (
    contact.mean()
    + 0.4 * axis.mean()
    + 0.23 * np.percentile(contact, 95)
    + 0.16 * mm.mean()
    + 60 * changed.mean()
  )
  return dict(
    score=float(score),
    mean_mm=float(mm.mean()),
    mean_deg=float(deg.mean()),
    mean_joint_deg=float(qerr.mean()),
    contact_mm=float(contact.mean()),
    contact_p95_mm=float(np.percentile(contact, 95)),
    contact_deg=float(axis.mean()),
    switch_error=int(changed.sum()),
    joint_mae_deg=qerr.mean((0, 1)).tolist(),
  )


def store_model(net, f):
  with Path(f).open("wb") as handle:
    np.savez_compressed(
      handle, **{k: t.detach().cpu().numpy() for k, t in net.state_dict().items()}
    )


def trained(name, path, device="cpu"):
  with np.load(path, allow_pickle=False) as f:
    net = construct(name, f["mean"], f["spread"])
    net.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
  return net.to(device).eval()


@torch.no_grad()
def export(net, valid, path):
  # Keep ONNX deployment independent of PyTorch, CUDA and device drivers.
  net.eval()
  ids = torch.linspace(
    0, valid.count * 8 - 1, steps=min(96, valid.count * 8), device=valid.enc.device
  ).long()
  packet = valid.batch(ids)[0]
  sample = tuple(x[:1] for x in packet)
  names = ["vision", "geometry", "joints", "phase"]
  torch.onnx.export(
    net,
    sample,
    str(path),
    opset_version=17,
    dynamo=False,
    input_names=names,
    output_names=["actions"],
  )
  ort = runtime(str(path))
  pred = net(*packet).cpu().numpy()
  found = []
  for j in range(len(ids)):
    feed = {k: v[j : j + 1].cpu().numpy() for k, v in zip(names, packet)}
    found.append(ort.run(None, feed)[0][0])
  delta = float(np.max(np.abs(pred - np.stack(found))))
  if delta > 4e-5:
    raise ValueError(("ONNX export mismatch", delta))
  return delta


def configure(device):
  torch.set_num_threads(3)
  torch.set_num_interop_threads(1)
  if device == "cuda":
    if not torch.cuda.is_available():
      raise ValueError("No GPU")
    torch.cuda.set_per_process_memory_fraction(0.18)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def seedall(s):
  random.seed(s)
  np.random.seed(s)
  torch.manual_seed(s)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(s)


def fit(args, name, seed, fitset, validation):
  seedall(seed)
  path = (CACHE if args.smoke else ACTORS) / args.tag / (name + "_" + str(seed))
  path.mkdir(parents=True, exist_ok=False)
  device = args.device
  print("Training", name, seed, path.name, "PID", os.getpid(), flush=True)
  start = time.monotonic()
  mean, spread = scales(fitset["actions"])
  net = construct(name, mean, spread).to(device)
  train = Samples(fitset, device, mean, spread, net.horizon, phys=name == "act_fk")
  val = Samples(validation, device, mean, spread, net.horizon)
  cfg = dict(
    name=name,
    seed=seed,
    device=device,
    torch=torch.__version__,
    num_parameters=sum(p.numel() for p in net.parameters()),
    platform=platform.system(),
    python=platform.python_version(),
    gpu=torch.cuda.get_device_name() if device == "cuda" else None,
    first_inputs="RGB and feasible mask, proposed lips, depth-derived position, heading and encoder; no label read before transfer",
    second_inputs="Same plus actual underside frame and visually routed target",
    outputs="Sparse absolute J1-J6 in URDF radians and probability of vacuum on. Shared low-level contact probe.",
    demos=train.count,
    validation=val.count,
    steps=train.count * 8,
    horizon=net.horizon,
    options=vars(args),
    fit_keys=sorted(map(int, train.seed)),
    valid_keys=sorted(map(int, val.seed)),
    sources={k: fingerprint(HERE / k) for k in ("fit.py", "features.py", "model.py")},
  )
  save(path / "config.json", cfg)
  if set(train.seed) & set(val.seed):
    raise ValueError("Episode leak")
  policy = path / "actor.npz"
  opt = torch.optim.AdamW(
    net.parameters(),
    lr=args.lr,
    weight_decay=0.00015,
    **({"fused": True} if device == "cuda" else {}),
  )
  history = []
  best = None
  n = train.count * 8
  steps = ((n + args.batch - 1) // args.batch) * args.epochs
  schedule = torch.optim.lr_scheduler.OneCycleLR(
    opt,
    max_lr=args.lr,
    total_steps=steps,
    pct_start=0.07,
    div_factor=8,
    final_div_factor=14,
  )
  for e in range(1, args.epochs + 1):
    net.train()
    stats = torch.zeros(5, device=device)
    for ids in torch.randperm(n, device=device).split(args.batch):
      x, goal, valid, j = train.batch(ids)
      opt.zero_grad(set_to_none=True)
      loss, detail = training_loss(net, x, goal, valid, j)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
      opt.step()
      schedule.step()
      stats += torch.cat([loss.detach().reshape(1), detail]) * len(ids)
    metrics = validate(net, val)
    if not np.isfinite(metrics["score"]):
      raise ArithmeticError("Invalid validation")
    values = (stats / n).cpu().tolist()
    row = dict(
      epoch=e,
      wall_s=round(time.monotonic() - start, 2),
      lr=schedule.get_last_lr()[0],
      **dict(zip(("loss", "joint_l1", "valve_bce", "kl", "fk"), values)),
      **{k: v for k, v in metrics.items() if k != "joint_mae_deg"},
    )
    history.append(row)
    if best is None or row["score"] < best["score"]:
      best = dict(epoch=e, **metrics)
      store_model(net, policy)
    table(path / "training.csv", history)
    if e in (1, 2) or e % 5 == 0 or e == args.epochs:
      print(
        name,
        seed,
        e,
        "of",
        args.epochs,
        "time",
        row["wall_s"],
        "loss/mm/p95/deg",
        *[
          round(row[k], 4)
          for k in ("loss", "contact_mm", "contact_p95_mm", "contact_deg")
        ],
        "valve_err",
        row["switch_error"],
        "best",
        best["epoch"],
        flush=True,
      )
  net = trained(name, policy, device)
  check = validate(net, val)
  np.testing.assert_allclose(check["score"], best["score"], atol=1.0e-5)
  diff = export(net, val, path / "actor.onnx")
  result = dict(
    best=best,
    training_s=time.monotonic() - start,
    onnx_max_abs=diff,
    onnx_checks=96 if len(val.seed) >= 12 else len(val.seed) * 8,
    deploy_sha=fingerprint(path / "actor.onnx"),
    parameters_sha=fingerprint(policy),
    peak_memory_mb=torch.cuda.max_memory_allocated() / 1.0e6
    if device == "cuda"
    else None,
  )
  save(path / "result.json", result)
  print("exported", name, seed, result, flush=True)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument(
    "--models",
    nargs="+",
    choices=["bc", "act", "act_fk"],
    default=["bc", "act", "act_fk"],
  )
  p.add_argument("--seeds", type=int, nargs="+", default=[31])
  p.add_argument("--epochs", type=int, default=72)
  p.add_argument("--batch", type=int, default=192)
  p.add_argument("--lr", type=float, default=0.0016)
  p.add_argument("--tag", default="r1")
  p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
  p.add_argument("--smoke", action="store_true")
  args = p.parse_args()
  if (
    not args.tag.isalnum() or not 1 <= args.epochs <= 400 or not 8 <= args.batch <= 1024
  ):
    p.error("Invalid profile")
  configure(args.device)
  print("Training process", os.getpid(), args.device, flush=True)
  if args.smoke:
    if not args.tag.startswith("pilot"):
      p.error("Use a pilot tag")
    # Early software check on a disjoint subset of the fit partition.
    files = sorted((DATA / "fit" / "samples").glob("*.npz"))[:6]
    if len(files) < 6:
      raise ValueError("Missing pilot inputs")
    pools = []
    for file in files:
      with np.load(file, allow_pickle=False) as f:
        pools.append(dict(f))
    tr = {k: np.concatenate([d[k] for d in pools[:5]]) for k in pools[0]}
    va = pools[5]
  else:
    tr = gather("fit")
    va = gather("valid")
  for s in args.seeds:
    for n in args.models:
      fit(args, n, s, tr, va)


if __name__ == "__main__":
  main()
