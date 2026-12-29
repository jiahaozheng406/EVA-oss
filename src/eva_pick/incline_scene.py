"""One rigid inclined tray, fixed at reset. RGB-D normals are estimated separately."""

from dataclasses import dataclass
from xml.etree.ElementTree import SubElement, tostring

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from eva_twin.arm import rz
from eva_twin.motion import Cell
from eva_twin.scene import meshes

from .incline_model import PLANE_HEIGHT, basis
from .layout import hull
from .objects import ID, NOVEL, Scene, scene
from .plant import Plant
from .world import CX, CY, spec

CENTER = np.array([CX, -CY, PLANE_HEIGHT])
HALF_THICKNESS = 0.004


@dataclass(frozen=True)
class Sloped(Scene):
  slope: float = 0.0
  azimuth: float = 0.0

  def surface(self):
    theta, a = np.deg2rad([self.slope, self.azimuth])
    n = np.array([np.sin(theta) * np.cos(a), np.sin(theta) * np.sin(a), np.cos(theta)])
    return basis(n)


def case(seed, kind, slope, azimuth=None, scale=1.0, noise="normal"):
  if (
    kind not in ID + NOVEL or not 0 <= slope <= 10.5 or noise not in ("normal", "light")
  ):
    raise ValueError("Invalid ramp case")
  c = scene(seed, kind, scale, noise)
  rng = np.random.default_rng(835007 + seed)
  angle = rng.uniform(-180.0, 180.0)
  if azimuth is not None:
    angle = azimuth
  if not -180 <= angle <= 180:
    raise ValueError("Invalid azimuth")
  # The source (x,y) is a local position on the ramp. The receiver stays horizontal.
  dims = c.item
  for _ in range(80):
    x, y = rng.uniform([-241.0, -187.0], [-202.0, -153.0])
    yaw = rng.uniform(-36.0, 36.0)
    ext = np.abs(hull(dims, yaw) + np.array([x + 220.0, y + 170.0])).max(axis=0)
    if ext[0] < 156.0 and ext[1] < 107.0:
      break
  else:
    raise ValueError("No support")
  return Sloped(
    **{**c.data(), "x": float(x), "y": float(y), "yaw": float(yaw)},
    slope=float(slope),
    azimuth=float(angle),
  )


def quat(R):
  return np.roll(Rotation.from_matrix(R).as_quat(), 1)


def assembly(item):
  root = spec(item)
  world = root.find("worldbody")
  plate = world.find("geom[@name='conveyor']")
  world.remove(plate)
  plate.set("size", f".167 .109 {HALF_THICKNESS}")
  plate.set("pos", f"0 0 {-HALF_THICKNESS}")
  holder = SubElement(world, "body", name="ramp", mocap="true", pos="-.22 -.17 .049")
  holder.append(plate)
  root.find("asset").remove(root.find("asset/mesh[@name='fitting']"))
  assets = {k: v for k, v in meshes().items() if k != "fitting.msh"}
  return mj.MjModel.from_xml_string(tostring(root, encoding="unicode"), assets=assets)


class SlopePlant(Plant):
  def __init__(self, c, record=False):
    self.c = c
    Cell.__init__(self, model=assembly(c.item), record=record)

  def hold(self, seconds, phase):
    # Plant.reset calls hold("observe") before the first physics step.
    # No pose, support or object is repositioned after this point.
    if phase == "observe":
      d = self.d
      if self.steps or d.time != 0:
        raise RuntimeError("Reset-only fixture")
      c = self.c
      R = c.surface()
      d.mocap_pos[0] = CENTER
      d.mocap_quat[0] = quat(R)
      local = np.r_[c.x * 0.001 - CX, c.y * 0.001 + CY, c.item.height * 0.001 + 0.00004]
      d.qpos[6:9] = CENTER + R @ local
      d.qpos[9:13] = quat(R @ rz(np.deg2rad(c.yaw)))
      mj.mj_forward(self.m, d)
      self.records = []
      self.capture()
    return super().hold(seconds, phase)
