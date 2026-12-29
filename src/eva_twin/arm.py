"""Rigid transforms for the six original SolidWorks joints, in metres and radians."""

from dataclasses import dataclass
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from . import CAD, NAMES


def vec(element, key):
  return np.fromstring(element.attrib[key], sep=" ")


def pose(r=None, p=None):
  t = np.eye(4)
  if r is not None:
    t[:3, :3] = r
  if p is not None:
    t[:3, 3] = p
  return t


def rz(angle):
  c, s = np.cos(angle), np.sin(angle)
  return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rx(angle):
  c, s = np.cos(angle), np.sin(angle)
  return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def transform(el):
  return pose(Rotation.from_euler("xyz", vec(el, "rpy")).as_matrix(), vec(el, "xyz"))


@dataclass(frozen=True)
class Link:
  name: str
  mount: np.ndarray
  mass: float
  com: np.ndarray
  inertia: np.ndarray
  limits: np.ndarray


def parse():
  root = ET.parse(CAD / "robot.urdf")
  links = []
  for i, name in enumerate(NAMES):
    link = root.find(f"link[@name='{name}']")
    assert np.allclose(transform(link.find("visual/origin")), np.eye(4))
    assert (
      link.find("visual/geometry/mesh").get("filename").endswith("/" + name + ".STL")
    )
    inert = link.find("inertial")
    origin = transform(inert.find("origin"))
    assert np.allclose(origin[:3, :3], np.eye(3))
    iz = inert.find("inertia")
    inertia = np.array(
      [[float(iz.get("i" + "".join(sorted((a, b))))) for b in "xyz"] for a in "xyz"]
    )
    eig = np.linalg.eigvalsh(inertia)
    if eig[0] <= 0 or eig[2] > eig[0] + eig[1]:
      raise ValueError(f"Invalid inertial tensor for {name}")
    mount, limits = np.eye(4), np.zeros(2)
    if i:
      joint = root.find(f"joint[@name='joint{i}']")
      assert joint.get("type") == "revolute"
      assert joint.find("parent").get("link") == NAMES[i - 1]
      assert joint.find("child").get("link") == name
      assert np.allclose(vec(joint.find("axis"), "xyz"), [0, 0, 1])
      mount = transform(joint.find("origin"))
      limits = np.array([float(joint.find("limit").get(a)) for a in ("lower", "upper")])
    links.append(
      Link(
        name,
        mount,
        float(inert.find("mass").get("value")),
        origin[:3, 3],
        inertia,
        limits,
      )
    )
  return tuple(links)


LINKS = parse()
LIMITS = np.array([a.limits for a in LINKS[1:]])
# Change of coordinate convention only. Never transmitted as a hardware command.
OFFSETS = np.deg2rad([0.0, 90.0, 90.0, 0.0, 90.0, 180.0])
DH = {
  "ppt": (0.178, -0.200, -0.188, 0.070, 0.068, 0.037),
  "web": (0.181, -0.203, -0.188, 0.073, 0.06825, 0.045),
  "controller": (0.180, -0.204, -0.1865, 0.07325, 0.112, 0.07310),
}
DOWN = np.diag([1.0, -1.0, -1.0])


def dh(q, dims=DH["web"]):
  d1, a2, a3, d4, d5, d6 = dims
  t = np.eye(4)
  for theta, d, a, k in zip(
    q, (d1, 0, 0, d4, d5, d6), (0, a2, a3, 0, 0, 0), (1, 0, 0, 1, -1, 0)
  ):
    rot = rz(theta)
    t = t @ pose(rot @ rx(k * np.pi / 2), rot @ [a, 0, d])
  return t


def chain(q):
  if np.shape(q) != (6,) or not np.isfinite(q).all():
    raise ValueError("Expected six finite URDF joint coordinates")
  frames = [np.eye(4)]
  for link, angle in zip(LINKS[1:], q):
    frames.append(frames[-1] @ link.mount @ pose(rz(angle)))
  return np.array(frames)


def solve(goal, q0, *, tool_z=0.0, margin=0.01, iterations=64, forward=chain):
  """Local IK in URDF coordinates. Reject unreachable or near-limit solutions."""
  goal = np.asarray(goal, dtype=float)
  q = np.asarray(q0, dtype=float).copy()
  if (
    q.shape != (6,)
    or goal.shape != (4, 4)
    or not np.isfinite(goal).all()
    or not np.isfinite(q).all()
    or not np.allclose(goal[3], [0, 0, 0, 1])
    or not np.allclose(goal[:3, :3].T @ goal[:3, :3], np.eye(3), atol=1e-7)
    or np.linalg.det(goal[:3, :3]) < 0.999999
  ):
    raise ValueError("Invalid target transform or start angles")
  lo, hi = LIMITS[:, 0] + margin, LIMITS[:, 1] - margin
  if np.any(q < lo) or np.any(q > hi):
    return None
  for _ in range(iterations):
    frames = forward(q)[1:]
    z, p = frames[:, :3, 2], frames[:, :3, 3]
    end = p[-1] + z[-1] * tool_z
    dp = goal[:3, 3] - end
    dr = Rotation.from_matrix(goal[:3, :3] @ frames[-1, :3, :3].T).as_rotvec()
    if dp @ dp < 1e-12 and dr @ dr < 1e-11:
      return q
    j = np.vstack((np.cross(z, end - p).T, z.T * 0.14))
    damping = (
      0.0001 + 0.01 * max(0.0, 1 - np.linalg.svd(j, compute_uv=False)[-1] / 0.025) ** 2
    )
    step = np.linalg.solve(j.T @ j + np.eye(6) * damping**2, j.T @ np.r_[dp, 0.14 * dr])
    q = np.clip(q + step / max(1, abs(step).max() / 0.22), lo, hi)
  return None
