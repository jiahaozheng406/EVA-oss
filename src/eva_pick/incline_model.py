"""Small goal-conditioned joint adapter over the frozen six-axis ACT. CPU deployment."""

from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from . import OUT
from .control import CLEARANCE, CONTACT
from .dataset import fingerprint, load
from .features import runtime

ROOT = OUT / "incline"
PLANE_HEIGHT = 0.049
APPROACH = 0.160


def basis(normal):
  """Minimal rotation from +Z onto each observed normal. No yaw component."""
  normal = np.asarray(normal)
  u = np.zeros_like(normal, dtype=float)
  u[..., 0] = -normal[..., 1]
  u[..., 1] = normal[..., 0]
  s = np.linalg.norm(u, axis=-1)
  theta = np.arctan2(s, normal[..., 2])
  return Rotation.from_rotvec(u * (theta / np.maximum(s, 1e-12))[..., None]).as_matrix()


def change(normal, delta_z, near):
  # Translation between the nominal flat waypoint and desired waypoint.
  # delta_z is measured wrt a virtual flat object of the measured thickness.
  n = np.asarray(normal)
  axis = np.array([0.0, 0.0, 1.0])
  return np.where(
    np.asarray(near)[..., None],
    (n - axis) * CONTACT + np.asarray(delta_z)[..., None] * axis,
    (APPROACH - CLEARANCE) * axis,
  )


def encode(q, n, delta):
  centered = (q[..., :4] - [-0.28, 0.11, -2.72, -2.25]) / [0.17, 0.18, 0.18, 0.21]
  return np.concatenate(
    (centered, n[..., :2] / 0.18, delta / [0.00085, 0.00085, 0.020]), -1
  ).astype("f4")


@lru_cache(maxsize=4)
def session(seed=31):
  if seed not in (31, 47, 73):
    raise ValueError("Unknown adapter")
  path = ROOT / "models" / str(seed)
  model = path / "slope.onnx"
  if fingerprint(model) != load(path / "result.json")["onnx"]:
    raise ValueError("Wrong slope model")
  return runtime(str(model))


def predict(q, normal, dz, contact, seed=31):
  delta = change(normal, dz, contact)
  x = encode(q, normal, delta)
  output = session(seed).run(["correction"], {"input": x[None]})[0][0]
  if not np.all(np.isfinite(output)):
    raise ArithmeticError("Nonfinite slope prediction")
  return q + output
