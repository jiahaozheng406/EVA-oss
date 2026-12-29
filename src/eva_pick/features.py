"""Public policy inputs, identical for BC, ACT and their live deployment.

No IK, simulated poses, scene seed, mass, material label, route ID, path
library or future pixels are available to these functions.
"""

from functools import lru_cache

import numpy as np

from . import OUT

ACTORS = OUT / "models"
STAGES = 8
HORIZON = 4


def cues(fields):
  f = np.asarray(fields, dtype="f4")
  # Y sign indicates the side of the workbench. The second visual packet
  # becomes available only after the camera observes the bottom marker.
  post = f[..., 8] != 0
  x, y, theta = np.moveaxis(np.where(post[..., None], f[..., 8:11], f[..., :3]), -1, 0)
  x = x * 0.001
  y = y * 0.001
  z = (f[..., 3] - 80.0) / 24.0
  s = (np.hypot(x, y) - 0.27) / 0.035
  phi = (np.arctan2(abs(y), -x) - 0.67) / 0.12
  return np.stack(
    [
      # Pose and simple geometric features of the measured pickup region.
      (x + 0.22) / 0.038,
      (abs(y) - 0.17) / 0.035,
      s,
      phi,
      z,
      theta / 55.0,
      f[..., 7],
      s * s,
      s * z,
      z * z,
      s**3,
      s * s * z,
      z * z * s,
      z**3,
      f[..., 4] / 10.0,
      f[..., 5] / 10.0,
      f[..., 6] / 59.0,
      np.clip(f[..., 14:17].min(-1) / 6.0, 0.0, 2.0),
      post.astype(float),
    ],
    axis=-1,
  ).astype("f4")


def pixels(top, bottom):
  if top.shape[-3:] != (64, 64, 6) or bottom.shape[-3:] != (64, 64, 3):
    raise ValueError("Camera frame dimensions")
  # Exact 2x2 area pooling (avoid library-specific resizing in the policy).
  x = np.concatenate((top, bottom), axis=-1)
  x = x.reshape(*x.shape[:-3], 32, 2, 32, 2, 9).mean(axis=(-4, -2), dtype="f4")
  return np.ascontiguousarray(np.moveaxis(x, -1, -3) / 255.0, dtype="f4")


def observe_packet(ctx, enc, t):
  if not 0 <= t < 8 or (t < 4) != (ctx.route < 0):
    raise ValueError("Inconsistent policy stage")
  return dict(
    vision=pixels(ctx.image, ctx.code_image)[None],
    geometry=cues(ctx.fields())[None],
    joints=np.array(enc, dtype="f4")[None],
    phase=np.array([t], dtype="i8"),
  )


@lru_cache(maxsize=8)
def runtime(path):
  import onnxruntime as ort

  o = ort.SessionOptions()
  o.intra_op_num_threads = 1
  o.inter_op_num_threads = 1
  return ort.InferenceSession(
    str(path), sess_options=o, providers=["CPUExecutionProvider"]
  )


def decode(models, packet):
  # Average raw model outputs before the temporal ensemble. The prediction is
  # an absolute joint command and a valve probability for each future keyframe.
  return np.mean([runtime(p).run(["actions"], packet)[0][0] for p in models], axis=0)


class Learned:
  def __init__(self, name, models, *, strategy="temporal", filter_fn=None):
    if strategy not in ("temporal", "first", "block"):
      raise ValueError(strategy)
    self.name = name
    self.models = tuple(map(str, models))
    if not self.models:
      raise ValueError("No weights")
    self.strategy = strategy
    self.filter_fn = filter_fn
    self.history = []
    self.predictions = []

  def next(self, ctx, t, encoder):
    if t == 0:
      self.predictions = []
    if t % 4 == 0:
      self.history = []
    if not self.history or self.strategy != "block":
      packet = observe_packet(ctx, encoder, t)
      chunk = decode(self.models, packet)
      self.history.append((t, chunk))
      self.predictions.append((t, chunk.copy()))
    pending = [pred[t - start] for start, pred in self.history if t - start < len(pred)]
    if not pending:
      raise ValueError("No actions left")
    if self.strategy == "temporal":
      a = np.average(pending, axis=0, weights=np.exp(-0.01 * np.arange(len(pending))))
    else:
      a = pending[-1]
    raw = a[:6].astype(float)
    if not np.isfinite(a).all():
      raise ValueError("Nonfinite model output")
    q = self.filter_fn(raw, ctx, t, encoder) if self.filter_fn else raw
    return q, float(a[6]), raw
