"""Train a local RGB + top-plane mask classifier with exposure augmentation."""

import argparse
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import HERE
from .dataset import fingerprint, load, save, table
from .features import runtime
from .photometry import NET, ROOT


class Segmenter(nn.Module):
  def __init__(self):
    super().__init__()
    self.n = nn.Sequential(
      nn.Conv2d(4, 16, 1),
      nn.SiLU(),
      nn.Conv2d(16, 24, 3, padding=1),
      nn.SiLU(),
      nn.Conv2d(24, 16, 3, padding=1),
      nn.SiLU(),
      nn.Conv2d(16, 4, 1),
    )

  def forward(self, appearance):
    return self.n(appearance)


def read_tiles(split, device):
  path = ROOT / (split + ".npz")
  if fingerprint(path) != load(ROOT / "tiles.json")["samples"][split]["sha"]:
    raise ValueError(path)
  with np.load(path, allow_pickle=False) as f:
    x = (
      torch.from_numpy(f["x"]).to(device, dtype=torch.float32).permute(0, 3, 1, 2)
      / 255.0
    )
    y = torch.from_numpy(f["y"]).to(device, dtype=torch.int64)
    return x, y, set(f["seed"])


def lights(x, g):
  n = len(x)

  def r(min_, max_, cols=1):
    return min_ + (max_ - min_) * torch.rand(
      n, cols, 1, 1, device=x.device, generator=g
    )

  rgb = x[:, :3]
  y = torch.arange(32, device=x.device) - 16.0
  u = y[None, None, :, None]
  v = y[None, None, None, :]
  gain = r(0.47, 1.16) * r(0.83, 1.18, 3)
  spec = r(0, 0.38) * torch.exp(
    -0.5 * ((u + v * r(-1.4, 1.4) + r(-35.0, 35.0)) / r(7, 26)) ** 2
  )
  noise = torch.randn(rgb.shape, device=x.device, generator=g) * r(0.0, 0.034)
  measured = rgb * gain + spec + noise + r(-0.03, 0.025)
  return torch.cat([measured.clamp(0.0, 1.0), x[:, 3:]], dim=1)


@torch.no_grad()
def metrics(net, x, y):
  count = torch.zeros(4, 4, dtype=torch.int64, device=x.device)
  for inputs, labels in zip(x.split(96), y.split(96)):
    idx = labels != 255
    preds = net(inputs).argmax(1)
    count += torch.bincount(labels[idx] * 4 + preds[idx], minlength=16).reshape(4, 4)
  k = count.float()
  per = (k.diag() / (k.sum(1) + k.sum(0) - k.diag()).clamp(min=1)).cpu().numpy()
  return dict(
    miou=float(per.mean()),
    **{key: float(v) for key, v in zip(("surface", "black", "white", "stripe"), per)},
  )


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--epochs", type=int, default=30)
  p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
  a = p.parse_args()
  if NET.exists():
    raise FileExistsError("Use a separate run directory")
  t = time.perf_counter()
  torch.set_num_threads(2)
  torch.set_num_interop_threads(1)
  torch.manual_seed(319)
  tr, ty, tid = read_tiles("fit", a.device)
  val, vy, vid = read_tiles("valid", a.device)
  assert not tid & vid
  validation = lights(val, torch.Generator(device=a.device).manual_seed(9910))
  g = torch.Generator(device=a.device).manual_seed(843)
  net = Segmenter().to(device=a.device, memory_format=torch.channels_last)
  opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.0002)
  weights = torch.tensor([1.0, 4.0, 4.0, 2.0], device=a.device)
  decay = torch.optim.lr_scheduler.CosineAnnealingLR(
    opt, T_max=a.epochs, eta_min=0.0006
  )
  best = None
  filename = ROOT / "segment.npz"
  curve = []
  for e in range(1, a.epochs + 1):
    net.train()
    total = 0.0
    for ids in torch.randperm(len(ty), device=a.device, generator=g).split(96):
      batch = lights(tr[ids], g)
      opt.zero_grad(set_to_none=True)
      ypred = net(batch)
      loss = F.cross_entropy(ypred, ty[ids], ignore_index=255, weight=weights)
      loss.backward()
      opt.step()
      total += float(loss.detach()) * len(ids)
    decay.step()
    net.eval()
    row = dict(
      epoch=e,
      loss=total / len(ty),
      seconds=time.perf_counter() - t,
      **metrics(net, validation, vy),
    )
    curve.append(row)
    table(ROOT / "learning.csv", curve)
    if best is None or row["miou"] > best["miou"]:
      best = row
      np.savez_compressed(
        filename, **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
      )
    if e == 1 or e % 3 == 0:
      print(e, round(row["miou"], 6), round(row["seconds"], 2), flush=True)
  with np.load(filename, allow_pickle=False) as f:
    net.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
  net.cpu().eval()
  x0 = validation[:4].cpu().contiguous()
  torch.onnx.export(
    net,
    x0,
    NET,
    input_names=["appearance"],
    output_names=["scores"],
    opset_version=17,
    dynamic_axes={
      "appearance": {0: "batch", 2: "h", 3: "w"},
      "scores": {0: "batch", 2: "h", 3: "w"},
    },
  )
  golden = net(x0).detach().numpy()
  actual = runtime(str(NET)).run(["scores"], {"appearance": x0.numpy()})[0]
  np.testing.assert_allclose(golden, actual, atol=0.0002, rtol=0.0001)
  save(
    ROOT / "result.json",
    dict(
      best=best,
      epochs=a.epochs,
      fit=len(tid),
      valid=len(vid),
      parameters=sum(v.numel() for v in net.parameters()),
      seed=319,
      device=a.device,
      deploy_sha=fingerprint(NET),
      max_error=float(np.max(abs(golden - actual))),
      source=fingerprint(HERE / "optics_fit.py"),
    ),
  )
  print("finished", best, flush=True)


if __name__ == "__main__":
  main()
