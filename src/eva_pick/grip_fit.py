"""Image-to-grasp ranking. Learn a dense surface score and a coupled tripod decision."""

import argparse
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import HERE
from .dataset import fingerprint, save, table
from .features import runtime
from .grip import FIXED, GRID, NET_DIR, PITCH
from .grip_data import items


class Ranker(nn.Module):
  def __init__(self):
    super().__init__()
    # Multiple support radii around the nominal lip, computed on the image, not
    # from object type or hidden geometry. No supervision image enters forward.
    v, u = np.mgrid[-10:11, -10:11]
    r = np.hypot(u, v) * PITCH
    kernels = np.stack(
      [
        np.clip((d - r) / PITCH + 0.5, 0.0, 1.0)
        for d in (6.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0)
      ]
    )
    kernels = kernels / kernels.sum((1, 2), keepdims=True)
    self.register_buffer("basis", torch.tensor(kernels[:, None], dtype=torch.float32))
    self.register_buffer("grid", torch.from_numpy(GRID))
    self.register_buffer("cost", torch.from_numpy(FIXED))
    self.dense = nn.Sequential(
      nn.Conv2d(13, 16, 1),
      nn.SiLU(),
      nn.Conv2d(16, 8, 1),
      nn.SiLU(),
      nn.Conv2d(8, 1, 1),
    )
    self.rank = nn.Sequential(
      nn.Linear(5, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
    )

  def forward(self, patch):
    valid = patch[:, 3:4] * (1 - patch[:, 4:5])
    support = F.conv2d(valid, self.basis, padding=10)
    cue = ((1 - support) * 32.0).clamp(min=0.0, max=3.0)
    seal = torch.sigmoid(self.dense(torch.cat([cue, patch], 1)))
    sampling = self.grid.unsqueeze(0).expand(len(patch), -1, -1, -1)
    values = F.grid_sample(
      seal, sampling, mode="bilinear", padding_mode="zeros", align_corners=True
    )[:, 0]
    features = torch.cat(
      [
        values.amin(2, keepdim=True),
        values.mean(2, keepdim=True),
        self.cost.unsqueeze(0).expand(len(patch), -1, -1),
      ],
      2,
    )
    return self.rank(features).squeeze(-1) * 12.0, seal


class Tensors:
  def __init__(self, split, device):
    d = items(split)
    self.inputs = torch.tensor(d["top"], device=device).permute(0, 3, 1, 2)
    self.gap = torch.tensor(d["gap"], device=device)
    self.choice = torch.tensor(d["choice"], device=device, dtype=torch.int64)
    self.valid = torch.tensor(d["safe"], device=device)
    self.ids = d["seed"].tolist()

  def batch(self, ids):
    return (
      self.inputs[ids].float() / 255,
      (self.gap[ids].float() + 4.0) / 10.0,
      self.choice[ids],
      self.valid[ids],
    )


@torch.no_grad()
def assess(net, ds, device):
  net.eval()
  correct = candidates = 0.0
  margin = ce = 0.0
  for ids in torch.arange(len(ds.ids), device=device).split(48):
    x, z, gt, ok = ds.batch(ids)
    score, heat = net(x)
    best = score.masked_fill(~ok, -1.0e4).argmax(1)
    correct += (best == gt).sum().item()
    candidates += ok.gather(1, score.argmax(1, keepdim=True)).sum().item()
    margin += float(abs(heat[:, 0] - z).mean()) * len(ids)
    ce += float(F.cross_entropy(score, gt)) * len(ids)
  n = len(ds.ids)
  return dict(
    exact=correct / n, raw_feasible=candidates / n, aux_mae=margin / n, loss=ce / n
  )


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
  p.add_argument("--epochs", type=int, default=38)
  args = p.parse_args()
  start = time.perf_counter()
  if (NET_DIR / "rank.onnx").exists():
    raise FileExistsError("Already trained")
  device = args.device
  torch.set_num_threads(2)
  torch.set_num_interop_threads(1)
  torch.manual_seed(371)
  if device == "cuda":
    torch.cuda.set_per_process_memory_fraction(0.18)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
  tr = Tensors("fit", device)
  va = Tensors("valid", device)
  assert not set(tr.ids) & set(va.ids)
  net = Ranker().to(device, memory_format=torch.channels_last)
  opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=1.0e-4)
  decay = torch.optim.lr_scheduler.CosineAnnealingLR(
    opt, T_max=args.epochs, eta_min=0.00035
  )
  n = len(tr.ids)
  results = []
  best = None
  ckpt = NET_DIR / "rank.npz"
  print(n, len(va.ids), device, flush=True)
  for e in range(1, args.epochs + 1):
    net.train()
    total = torch.zeros((), device=device)
    for ids in torch.randperm(n, device=device).split(48):
      x, y, gt, eligible = tr.batch(ids)
      score, heat = net(x)
      ce = F.cross_entropy(score, gt) + 0.45 * F.cross_entropy(
        score.masked_fill(~eligible, -1.0e4), gt
      )
      mask = (y > 0.0) & (y < 1.0)
      aux = (abs(heat[:, 0] - y) * (1.0 + 3.0 * mask)).mean()
      loss = ce + 7.5 * aux
      opt.zero_grad(set_to_none=True)
      loss.backward()
      nn.utils.clip_grad_norm_(net.parameters(), 3.0)
      opt.step()
      total += loss.detach() * len(ids)
    decay.step()
    row = dict(
      epoch=e,
      train=float(total) / n,
      seconds=time.perf_counter() - start,
      **assess(net, va, device),
    )
    if not np.isfinite(row["loss"]):
      raise ValueError("Training diverged")
    if best is None or row["loss"] < best["loss"]:
      best = row
      np.savez_compressed(
        ckpt, **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
      )
    results.append(row)
    table(NET_DIR / "learning.csv", results)
    if e <= 2 or e % 4 == 0:
      print(e, row, flush=True)
  with np.load(ckpt, allow_pickle=False) as f:
    net.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
  net = net.cpu().eval()
  path = NET_DIR / "rank.onnx"
  x = va.inputs[:1].cpu().float().contiguous() / 255
  torch.onnx.export(
    net,
    x,
    path,
    input_names=["patch"],
    output_names=["priority", "seal"],
    opset_version=17,
  )
  errors = []
  for i in range(0, len(va.ids), 15):
    x = va.inputs[i : i + 1].cpu().float().contiguous() / 255
    golden = net(x)
    result = runtime(str(path)).run(None, {"patch": x.numpy()})
    errors.append(
      max(float(abs(z.detach().numpy() - u).max()) for z, u in zip(golden, result))
    )
    ok = va.valid[i].cpu().numpy()
    top = np.where(ok, result[0][0], -np.inf).argmax()
    if top != np.where(ok, golden[0][0].detach().numpy(), -np.inf).argmax():
      raise ValueError("Unexpected ONNX rank change")
  meta = dict(
    seed=371,
    device=device,
    epochs=args.epochs,
    fit=n,
    valid=len(va.ids),
    best=best,
    onnx=fingerprint(path),
    weights=fingerprint(ckpt),
    parameters=sum(v.numel() for v in net.parameters()),
    checks=len(errors),
    max_delta=max(errors),
    training=fingerprint(HERE / "grip_fit.py"),
    purpose="Per-pixel learned support and per-candidate neural scores. Geometric validity is a veto, not a score. No object descriptor, camera pose, destination or teacher placement as input.",
  )
  save(NET_DIR / "result.json", meta)
  print("finished", best, max(errors), flush=True)


if __name__ == "__main__":
  main()
