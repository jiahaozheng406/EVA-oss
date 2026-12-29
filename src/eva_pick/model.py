"""Compact action-chunking transformer for EVA (PyTorch, trained locally).

Adapted to sparse joint keyframes. The conditional VAE posterior encodes an
observed state and a padded demonstration chunk only at training. Deployed
inference uses z=0, the query network and an ordered, simultaneous action
decoder. No external checkpoints or pretrained vision components.
"""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .features import HORIZON, STAGES

D = 64
HEADS = 4
LATENT = 8


class Attention(nn.Module):
  def __init__(self):
    super().__init__()
    self.q = nn.Linear(D, D)
    self.k = nn.Linear(D, D)
    self.v = nn.Linear(D, D)
    self.out = nn.Linear(D, D)

  def forward(self, x, m, valid=None):
    def group(z):
      return z.reshape(z.shape[0], z.shape[1], HEADS, D // HEADS).transpose(1, 2)

    q, k, v = group(self.q(x)), group(self.k(m)), group(self.v(m))
    sim = q @ k.transpose(-1, -2) / math.sqrt(D // HEADS)
    if valid is not None:
      sim = sim.masked_fill(~valid[:, None, None, :], -1.0e4)
    y = (sim.softmax(-1) @ v).transpose(1, 2).flatten(2)
    return self.out(y)


class Block(nn.Module):
  def __init__(self, cross=False):
    super().__init__()
    self.norm = nn.LayerNorm(D)
    self.attn = Attention()
    self.crosser = Attention() if cross else None
    if cross:
      self.norm2 = nn.LayerNorm(D)
    self.ff = nn.Sequential(
      nn.LayerNorm(D), nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, D)
    )

  def forward(self, x, context=None, valid=None):
    h = self.norm(x)
    x = x + self.attn(h, h, valid)
    if self.crosser is not None:
      x = x + self.crosser(self.norm2(x), context)
    return x + self.ff(x)


def learn(n):
  return nn.Parameter(0.07 * torch.randn(1, n, D))


def camera():
  return nn.Sequential(
    nn.Conv2d(9, 16, 4, 2, 1),
    nn.SiLU(),
    nn.Conv2d(16, 24, 4, 2, 1),
    nn.SiLU(),
    nn.Conv2d(24, 32, 4, 2, 1),
    nn.SiLU(),
    nn.Conv2d(32, D, 4, 2, 1),
    nn.SiLU(),
  )


class Base(nn.Module):
  def __init__(self, mean, spread, dim=19):
    super().__init__()
    self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
    self.register_buffer("spread", torch.as_tensor(spread, dtype=torch.float32))
    self.register_buffer(
      "rotation",
      torch.as_tensor([0.65, 0.0, -2.7, -2.32, 0.0, -0.4], dtype=torch.float32),
    )
    self.encoder = nn.Linear(6, D)
    self.state = nn.Sequential(nn.Linear(dim, D), nn.SiLU(), nn.Linear(D, D))
    self.phase = nn.Embedding(STAGES, D)
    self.cam = camera()

  def condition(self, vision, geometry, joints, phase):
    image = self.cam(vision).flatten(2).transpose(1, 2)
    return (
      image,
      self.state(geometry),
      self.encoder(joints - self.rotation),
      self.phase(phase),
    )

  def unscale(self, y, future):
    abs_q = self.mean[future] + self.spread[future] * y[:, :, :6]
    return torch.cat([abs_q, y[:, :, 6:7].sigmoid()], -1)

  def forward(self, vision, geometry, joints, phase):
    y, future, _, _ = self.predict(vision, geometry, joints, phase)
    return self.unscale(y, future)


class BC(Base):
  horizon = 1

  def __init__(self, mean, spread):
    super().__init__(mean, spread)
    self.hidden = nn.Sequential(
      nn.Linear(D * 4 + 19, 192),
      nn.SiLU(),
      nn.Linear(192, 192),
      nn.SiLU(),
      nn.Linear(192, 160),
      nn.SiLU(),
      nn.Linear(160, 7),
    )

  def predict(self, vision, geometry, joints, phase, demo=None, valid=None):
    image, s, q, t = self.condition(vision, geometry, joints, phase)
    out = self.hidden(torch.cat([image.mean(1), s, q, t, geometry], -1))
    return out[:, None], phase[:, None], out.new_zeros(()), None


class ACT(Base):
  horizon = HORIZON

  def __init__(self, mean, spread):
    super().__init__(mean, spread)
    self.cls = learn(1)
    self.future = nn.Linear(7, D)
    self.pos_vae = learn(2 + HORIZON)
    self.infer_z = Block()
    self.posterior = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, LATENT * 2))
    self.decode_z = nn.Linear(LATENT, D)
    self.pos = learn(8)
    self.fuse = Block()
    self.readout = nn.LayerNorm(D)
    self.queries = learn(HORIZON)
    self.request = nn.Embedding(STAGES, D)
    self.dec1 = Block(True)
    self.dec2 = Block(True)
    self.action = nn.Sequential(nn.Linear(D + 19, 96), nn.SiLU(), nn.Linear(96, 7))
    self.register_buffer("offset", torch.arange(HORIZON))

  def predict(self, vision, geometry, joints, phase, demo=None, valid=None):
    image, state, q, t = self.condition(vision, geometry, joints, phase)
    batch = q.shape[0]
    kl = state.new_zeros(())
    if demo is not None:
      present = torch.cat([valid.new_ones((batch, 2)), valid], 1)
      x = torch.cat(
        [self.cls.expand(batch, -1, -1), (q + t)[:, None], self.future(demo)], 1
      )
      post = self.infer_z(x + self.pos_vae, valid=present)[:, 0]
      mu, lv = self.posterior(post).chunk(2, -1)
      lv = lv.clamp(-8, 6)
      z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
      kl = 0.5 * (lv.exp() + mu.square() - 1 - lv).sum(1).mean()
    else:
      z = state.new_zeros((batch, LATENT))
    tokens = torch.cat(
      [image, state[:, None], q[:, None], t[:, None], self.decode_z(z)[:, None]], 1
    )
    memory = self.readout(self.fuse(tokens + self.pos))
    future = (phase[:, None] + self.offset).clamp(max=STAGES - 1)
    req = self.queries + self.request(future) + 0.5 * state[:, None]
    h = self.dec2(self.dec1(req, memory), memory)
    f = geometry[:, None].expand(-1, HORIZON, -1)
    return self.action(torch.cat([h, f], -1)), future, kl, memory


def scales(actions):
  x = actions[:, :, :6]
  # Keep scales finite for nearly fixed channels (e.g. vertical pose J5).
  return x.mean(0, dtype="f8").astype("f4"), np.maximum(
    x.std(0, dtype="f8"), 0.0035
  ).astype("f4")


def construct(name, mean, spread):
  return {"bc": BC, "act": ACT, "act_fk": ACT}[name](mean, spread)


def training_loss(net, inputs, demonstrations, mask, jac=None, beta=0.045):
  y, future, kl, _ = net.predict(*inputs, demonstrations, mask)
  raw = y[:, :, :6] - demonstrations[:, :, :6]
  per = raw.abs().mean(-1)
  valve = F.binary_cross_entropy_with_logits(
    y[:, :, 6], demonstrations[:, :, 6], reduction="none"
  )
  weight = mask.float()
  phys = per.new_zeros(())
  if jac is not None:
    # A local metric around each demonstrated joint pose. The Jacobian comes
    # from the same arm, not from the object. Not used at inference.
    dq = raw * net.spread[future]
    cart = (jac @ dq.unsqueeze(-1)).squeeze(-1)
    cost = cart[:, :, :3].abs().sum(-1) / 0.05 + cart[:, :, 3:].abs().sum(-1) / 0.45
    phys = (weight * cost).sum() / weight.sum()
  joint = (per * weight).sum() / weight.sum()
  gate = (valve * weight).sum() / weight.sum()
  return joint + 0.12 * gate + beta * kl + 0.22 * phys, torch.stack(
    [joint, gate, kl, phys]
  ).detach()
