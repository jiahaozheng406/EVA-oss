"""Synthesize kinematic training labels from recorded ACT demonstrations and fit a tilt adapter.

These pairs are pose augmentations, not new complete demonstrations.
Independent held-out MuJoCo rollouts start only after validation selection.
"""

import argparse
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn

from eva_twin.arm import LIMITS

from . import HERE
from .dataset import DATA, fingerprint, load, raw_save, save, table
from .features import runtime
from .fit import store_model, tcp
from .incline_model import ROOT, basis, change, encode


def error(y, ref):
  r = Rotation.from_matrix(y @ ref.transpose(0, 2, 1))
  return r.as_rotvec()


def labels(q, n, delta):
  pos, rot = tcp(q)
  xyz = pos + delta
  desired = basis(n) @ rot
  y = q.copy()
  for _ in range(6):
    x, R = tcp(y)
    v = np.concatenate([xyz - x, error(desired, R)], -1)
    J = tcp(y, True).astype("f8")
    dx = np.linalg.solve(J, v[..., None])[..., 0]
    y += dx / np.maximum(1.0, np.abs(dx).max(1, keepdims=True) / 0.19)
  x, R = tcp(y)
  ok = (np.linalg.norm(x - xyz, axis=1) < 1e-6) & (
    np.linalg.norm(error(desired, R), axis=1) < 1e-5
  )
  ok &= np.all(y > LIMITS[:, 0] + 0.01, axis=1) & np.all(
    y < LIMITS[:, 1] - 0.01, axis=1
  )
  return y, ok


def poses(split, mult):
  path = ROOT / "data" / (split + ".npz")
  cfg = path.with_suffix(".json")
  folder = DATA / split
  src = load(folder / "manifest.json")["digests"]
  meta = dict(
    inputs=fingerprint(folder / "manifest.json"),
    repeats=mult,
    geometry=fingerprint(HERE / "incline_model.py"),
    code=fingerprint(HERE / "incline_fit.py"),
  )
  if path.exists() and cfg.exists():
    evidence = load(cfg)
    assert evidence["config"] == meta and fingerprint(path) == evidence["file"]
    with np.load(path, allow_pickle=False) as f:
      return dict(f)
  base = []
  seeds = []
  for f in sorted((folder / "samples").glob("*.npz")):
    assert fingerprint(f) == src[f.relative_to(folder).as_posix()]
    with np.load(f, allow_pickle=False) as d:
      base.append(d["actions"][:, :2, :6])
      seeds.append(d["seed"])
  base = np.concatenate(base)
  q = np.repeat(base.reshape(-1, 6), mult, axis=0).astype(float)
  ref = np.repeat(np.concatenate(seeds), 2 * mult)
  near = np.tile(np.repeat([0, 1], mult), len(base)).astype(bool)
  rng = np.random.default_rng(39171 if split == "fit" else 60120)
  a = rng.uniform(-np.pi, np.pi, len(q))
  tilt = np.deg2rad(rng.uniform(0.0, 10.5, len(q)))
  n = np.stack([np.sin(tilt) * np.cos(a), np.sin(tilt) * np.sin(a), np.cos(tilt)], -1)
  dz = rng.uniform(-0.001, 0.029, len(q))
  delta = change(n, dz, near)
  target, ok = labels(q, n, delta)
  data = dict(
    source=ref[ok], q=q[ok], n=n[ok], delta=delta[ok], y=target[ok], near=near[ok]
  )
  raw_save(path, data)
  save(
    cfg,
    dict(
      config=meta,
      demos=len(base),
      requested=len(q),
      valid=int(ok.sum()),
      rejected=int((~ok).sum()),
      file=fingerprint(path),
    ),
  )
  print(split, len(q), int(ok.sum()), flush=True)
  return data


class Adapter(nn.Module):
  def __init__(self):
    super().__init__()
    self.map = nn.Sequential(
      nn.Linear(9, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 30)
    )
    self.register_buffer("scale", torch.tensor([0.11, 0.13, 0.15, 0.23, 0.20, 0.13]))

  def forward(self, x):
    # Linear in the displacement at the origin. The local map varies with
    # the ACT proposal, the RGB-D normal and translation. Exact identity at zero.
    J = self.map(x).reshape(-1, 6, 5)
    return (J * x[:, None, 4:]).sum(2) * self.scale


def inputs(d):
  return encode(d["q"], d["n"], d["delta"])


@torch.no_grad()
def score(model, x, data):
  model.eval()
  a = model(x).cpu().numpy()
  p1, r1 = tcp(data["q"] + a)
  p0, r0 = tcp(data["y"])
  mm = np.linalg.norm(p0 - p1, axis=1) * 1000.0
  deg = np.rad2deg(np.linalg.norm(error(r0, r1), axis=1))
  return dict(
    score=float(
      mm.mean()
      + deg.mean()
      + 0.25 * np.quantile(mm, 0.95)
      + 0.3 * np.quantile(deg, 0.95)
    ),
    millimeters=float(mm.mean()),
    mm95=float(np.quantile(mm, 0.95)),
    degrees=float(deg.mean()),
    deg95=float(np.quantile(deg, 0.95)),
  )


def fit(f, v, seed, epochs, device):
  p = ROOT / "models" / str(seed)
  if (p / "result.json").is_file():
    r = load(p / "result.json")
    if r["epochs"] != epochs or r["onnx"] != fingerprint(p / "slope.onnx"):
      raise ValueError("Existing run differs")
    print("Verified", seed, r["best"])
    return
  p.mkdir(parents=True, exist_ok=True)
  start = time.monotonic()
  torch.manual_seed(seed)
  net = Adapter().to(device)
  x = torch.as_tensor(inputs(f), device=device)
  y = torch.as_tensor((f["y"] - f["q"]).astype("f4"), device=device)
  jac = torch.as_tensor(tcp(f["y"], True), device=device)
  vx = torch.as_tensor(inputs(v), device=device)
  opt = torch.optim.AdamW(
    net.parameters(),
    lr=0.0025,
    weight_decay=0.0001,
    **({"fused": True} if device == "cuda" else {}),
  )
  batch = 512
  steps = (len(x) + batch - 1) // batch
  lr = torch.optim.lr_scheduler.OneCycleLR(
    opt,
    max_lr=0.0025,
    total_steps=steps * epochs,
    pct_start=0.07,
    div_factor=12.0,
    final_div_factor=20.0,
  )
  best = None
  hist = []
  for epoch in range(1, epochs + 1):
    net.train()
    err = torch.zeros((), device=device)
    for ids in torch.randperm(len(x), device=device).split(batch):
      opt.zero_grad(set_to_none=True)
      residual = net(x[ids]) - y[ids]
      displacement = (jac[ids] @ residual[:, :, None]).squeeze(-1)
      e = (
        (residual / net.scale).square().mean()
        + (displacement[:, :3] / 0.055).square().mean()
        + 1.5 * (displacement[:, 3:] / 0.18).square().mean()
      )
      e = (e + 1.0e-9).sqrt()
      e.backward()
      opt.step()
      lr.step()
      err += e.detach() * len(ids)
    sc = score(net, vx, v)
    if not np.isfinite(sc["score"]):
      raise ValueError("Nonfinite validation")
    row = dict(
      epoch=epoch, train=float(err) / len(x), seconds=time.monotonic() - start, **sc
    )
    if best is None or row["score"] < best["score"]:
      best = row
      store_model(net, p / "slope.npz")
    hist.append(row)
    if epoch % 10 == 0 or epoch == 1 or epoch == epochs:
      print(
        seed,
        epoch,
        "mean/p95 mm/deg",
        *[round(sc[k], 4) for k in ("millimeters", "mm95", "degrees", "deg95")],
        round(row["seconds"], 1),
        flush=True,
      )
      table(p / "learning.csv", hist)
  with np.load(p / "slope.npz", allow_pickle=False) as saved:
    net.load_state_dict({k: torch.tensor(a) for k, a in saved.items()})
  net.eval()
  verify = score(net, vx, v)
  assert abs(best["score"] - verify["score"]) < 1.0e-6
  torch.onnx.export(
    net,
    (vx[:1],),
    str(p / "slope.onnx"),
    input_names=["input"],
    output_names=["correction"],
    opset_version=17,
    dynamo=False,
  )
  onnx = runtime(str(p / "slope.onnx"))
  x0 = vx[:96].detach().cpu().numpy()
  with torch.no_grad():
    out = net(vx[:96]).cpu().numpy()
  result = np.stack([onnx.run(None, {"input": t[None]})[0][0] for t in x0])
  diff = float(np.max(abs(result - out)))
  assert diff < 1.0e-5
  save(
    p / "result.json",
    dict(
      seed=seed,
      epochs=epochs,
      best=best,
      n=len(f["q"]),
      valid=len(v["q"]),
      device=device,
      torch=torch.__version__,
      parameters=sum(q.numel() for q in net.parameters()),
      checks=len(out),
      delta=diff,
      onnx=fingerprint(p / "slope.onnx"),
      state=fingerprint(p / "slope.npz"),
      data={k: fingerprint(ROOT / "data" / (k + ".npz")) for k in ("fit", "valid")},
    ),
  )
  print("best", seed, best, flush=True)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
  p.add_argument(
    "--seeds", nargs="+", type=int, choices=(31, 47, 73), default=[31, 47, 73]
  )
  p.add_argument("--epochs", type=int, default=140)
  a = p.parse_args()
  torch.set_num_threads(1)
  f = poses("fit", 8)
  v = poses("valid", 5)
  assert not set(f["source"]) & set(v["source"])
  for seed in a.seeds:
    fit(f, v, seed, a.epochs, a.device)


if __name__ == "__main__":
  main()
