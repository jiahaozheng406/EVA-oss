"""Build one EVA workcell, with no robot drivers or device connections."""

from functools import lru_cache
from xml.etree.ElementTree import SubElement as add
from xml.etree.ElementTree import fromstring, tostring

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from . import assets
from . import part as P
from .arm import LINKS

DT = 0.002
EFFORT = np.array([12.0, 13.0, 10.0, 4.0, 3.0, 2.0])
HEADER = """
<mujoco model="EVA SolidWorks pipe inspection">
  <compiler angle="radian" autolimits="true" inertiafromgeom="false"/>
  <option timestep=".002" integrator="implicitfast" iterations="40" tolerance="1e-10"
          gravity="0 0 -9.81" cone="elliptic" impratio="4"/>
  <visual>
    <global offwidth="1440" offheight="960"/>
    <quality offsamples="4" shadowsize="2048"/>
    <map znear=".003" zfar="8" shadowscale="1.6"/>
    <headlight ambient=".34 .35 .38" diffuse=".29 .29 .29" specular=".12 .12 .12"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1=".04 .08 .13" rgb2=".20 .27 .34"
             width="256" height="512"/>
    <material name="base" rgba=".67 .72 .76 1" specular=".38" shininess=".55"/>
    <material name="shell" rgba=".90 .92 .94 1" specular=".28" shininess=".42"/>
    <material name="teal" rgba=".19 .68 .73 1" specular=".32" shininess=".55"/>
    <material name="champagne" rgba=".85 .63 .36 1" specular=".45" shininess=".55"/>
    <material name="mint" rgba=".52 .76 .52 1" specular=".34" shininess=".55"/>
    <material name="blue" rgba=".075 .20 .68 1" specular=".28" shininess=".29"/>
    <material name="metal" rgba=".68 .74 .79 1" specular=".8" shininess=".65"/>
    <material name="steel" rgba=".31 .38 .43 1" specular=".7" shininess=".65"/>
    <material name="dark" rgba=".09 .13 .17 1" specular=".12"/>
    <material name="belt" rgba=".105 .13 .17 1" specular=".06"/>
    <material name="desk" rgba=".74 .65 .51 1" specular=".08"/>
    <material name="glass" rgba=".05 .22 .30 1" specular=".7" shininess=".72"/>
    <material name="seal" rgba=".85 .89 .87 1" specular=".18"/>
  </asset>
  <default>
    <geom friction=".77 .004 .0002" solref=".006 1" solimp=".93 .995 .001"/>
    <default class="visual"><geom contype="0" conaffinity="0" group="2"/></default>
    <default class="collision"><geom group="3" rgba="0 0 0 0"/></default>
  </default>
  <worldbody>
    <light pos="-.5 -.5 1.4" dir=".27 .25 -1" directional="true" diffuse=".57 .54 .49"
           specular=".38 .38 .37"/>
    <light pos=".1 .45 .85" dir="-.3 -.6 -1" diffuse=".31 .33 .37"
           specular=".20 .21 .22" castshadow="false"/>
  </worldbody>
  <contact/>
  <actuator/>
  <equality/>
</mujoco>
"""


def nums(x):
  return " ".join(f"{u:.14g}" for u in x)


def quat(r):
  return nums(np.roll(Rotation.from_matrix(r).as_quat(), 1))


def camera(parent, name, eye, center, up=(0, 0, 1), fovy=40):
  back = np.array(eye) - center
  back /= np.linalg.norm(back)
  right = np.cross(up, back)
  right /= np.linalg.norm(right)
  add(
    parent,
    "camera",
    name=name,
    pos=nums(eye),
    xyaxes=nums(np.r_[right, np.cross(back, right)]),
    fovy=str(fovy),
  )


def geom(parent, shape, pos, size, material=None, name=None, kind="visual", **attrs):
  if kind:
    attrs["class"] = kind
  if material:
    attrs["material"] = material
  if name:
    attrs["name"] = name
  return add(parent, "geom", type=shape, pos=nums(pos), size=nums(size), **attrs)


def equipment(world):
  # Experimental station. The belt is stopped while the part is handled.
  geom(world, "box", [-0.158, 0, -0.019], [0.461, 0.402, 0.019], "desk", "desk", None)
  geom(world, "box", [-0.158, 0, -0.046], [0.463, 0.404, 0.008], "dark")
  geom(
    world,
    "box",
    [*P.PICK[:1], -0.242, 0.018],
    [0.106, 0.166, 0.018],
    "belt",
    "conveyor",
    None,
  )
  for sign in (-1, 1):
    x = P.PICK[0] + sign * 0.111
    geom(
      world,
      "box",
      [x, -0.242, 0.015],
      [0.005, 0.166, 0.015],
      "steel",
      "rail" + str(sign),
      None,
    )
    for y in (-0.392, -0.092):
      geom(
        world,
        "cylinder",
        [x + 0.006 * sign, y, 0.015],
        [0.011, 0.007],
        "metal",
        euler="0 1.5707963 0",
      )
  for radius, z, half, mat in [
    (0.106, 0.007, 0.007, "dark"),
    (0.093, 0.017, 0.003, "teal"),
    (0.101, 0.028, 0.008, "steel"),
    (0.087, 0.0357, 0.00034, "seal"),
  ]:
    geom(world, "cylinder", [*P.DROP, z], [radius, half], mat)
  geom(
    world,
    "cylinder",
    [*P.DROP, 0.018],
    [0.101, 0.018],
    name="receiver",
    kind="collision",
  )
  x, y, z = P.SIDE_CAM
  geom(
    world, "box", [x - 0.035, y, 0.009], [0.04, 0.046, 0.009], "steel", "stand", None
  )
  geom(
    world, "box", [x - 0.043, y, 0.081], [0.013, 0.013, 0.066], "shell", "mast", None
  )
  geom(
    world, "box", [x - 0.039, y, z], [0.022, 0.029, 0.026], "dark", "side_housing", None
  )
  for rel, rad, half, mat in [
    (-0.012, 0.018, 0.008, "steel"),
    (-0.004, 0.014, 0.004, "dark"),
    (-0.001, 0.010, 0.001, "glass"),
  ]:
    geom(world, "cylinder", [x + rel, y, z], [rad, half], mat, euler="0 1.570796327 0")
  x, y, z = P.BORE_CAM
  geom(world, "box", [x, y, 0.006], [0.027, 0.03, 0.006], "dark", "bore_housing", None)
  geom(world, "cylinder", [x, y, 0.015], [0.013, 0.004], "steel")
  geom(world, "cylinder", [x, y, 0.0187], [0.0095, 0.0004], "glass")
  camera(world, "bench", [-0.70, -0.96, 0.66], np.array([-0.163, 0, 0.179]), fovy=33)
  camera(world, "profile", [-0.045, -1.04, 0.47], np.array([-0.175, 0, 0.202]), fovy=32)
  camera(world, "feed", [*P.PICK, 0.634], np.r_[P.PICK, 0.0], up=(0, 1, 0), fovy=30)
  camera(world, "side", P.SIDE_CAM, np.array([*P.STAGE, 0.16]), fovy=37)
  camera(world, "bore", P.BORE_CAM, np.array([*P.STAGE, 0.171]), up=(0, 1, 0), fovy=82)


def vacuum(wrist, equality):
  # Only the flange is part of the original Link6. Pneumatics reconstructed
  # from the photograph have separate assumed mass, COM and inertial tensor.
  body = add(wrist, "body", name="tool")
  add(
    body, "inertial", mass=".096", pos="0 0 .077", diaginertia=".000048 .000048 .000061"
  )
  geom(
    body,
    "cylinder",
    [0, 0, 0.058],
    [0.015, 0.00339],
    "steel",
    name="adapter",
    kind=None,
  )
  geom(body, "cylinder", [0, 0, 0.0635], [0.035, 0.003], "shell", "bridge", None)
  geom(body, "cylinder", [0, 0, 0.069], [0.014, 0.003], "teal")
  add(body, "site", name="tcp", pos=nums([0, 0, P.TOOL]), size=".001", rgba="0 0 0 0")
  for i, (x, y, z) in enumerate(P.CUPS):
    geom(body, "cylinder", [x, y, 0.075], [0.0038, 0.021], "steel")
    geom(body, "cylinder", [x, y, 0.056], [0.005, 0.004], "metal")
    geom(body, "cylinder", [x, y, 0.0695], [0.006, 0.003], "steel")
    for j in range(7):
      geom(body, "cylinder", [x, y, 0.075 + j * 0.00265], [0.0052, 0.00068], "metal")
    for z0, rad, h in [
      (0.095, 0.006, 0.0025),
      (0.099, 0.0046, 0.002),
      (0.102, 0.007, 0.0016),
      (0.105, 0.005, 0.0016),
      (0.1075, 0.0074, 0.00125),
      (0.110, 0.0085, 0.0015),
      (0.1115, P.CUP, 0.0005),
    ]:
      geom(body, "cylinder", [x, y, z0], [rad, h], "seal")
    geom(
      body,
      "sphere",
      [x, y, z - P.CUP],
      [P.CUP],
      name=f"cup{i}",
      kind="collision",
      solref=".009 1",
      solimp=".77 .95 .0015",
    )
    geom(
      body,
      "cylinder",
      [x, y, 0.082],
      [0.0052, 0.015],
      name=f"stem{i}",
      kind="collision",
    )
    add(body, "site", name=f"lip{i}", pos=nums([x, y, z]), size=".001", rgba="0 0 0 0")
    add(
      equality,
      "connect",
      name=f"suction{i}",
      body1="tool",
      body2="sample",
      active="false",
      anchor=nums([x, y, z]),
      solref=".006 1",
      solimp=".98 .995 .0003",
    )


def workpiece(world, mass):
  obj = add(world, "body", name="sample", pos=nums([*P.PICK, P.Z0]))
  add(obj, "freejoint", name="object")
  # Approximate printed shell + back wall + reflective insert by three lumps.
  frac = np.array([0.64, 0.24, 0.12])
  r2 = (P.R**2 + P.RI**2) / 2
  z = np.array([P.H / 2 + P.SKIN, P.SKIN + P.BACK / 2, P.SKIN / 2])
  com = z @ frac
  ix = (
    mass
    * (np.array([r2 / 2 + P.H**2 / 12, P.R**2 / 4, P.PLATE**2 / 12]) + (z - com) ** 2)
    @ frac
  )
  iz = mass * np.array([r2, P.R**2 / 2, P.PLATE**2 / 6]) @ frac
  add(
    obj,
    "inertial",
    mass=str(mass),
    pos=nums([0, 0, -com]),
    diaginertia=nums([ix, ix, iz]),
  )
  add(
    obj,
    "geom",
    name="skin",
    type="mesh",
    mesh="fitting",
    material="blue",
    **{"class": "visual"},
  )
  # A thin visual / contact insert welded to the back. Its in-plane shift
  # is a manufacturing stress variable, and the inertia stays nominal.
  insert = add(obj, "body", name="insert")
  geom(
    insert,
    "box",
    [0, 0, -P.SKIN / 2],
    [P.PLATE / 2, P.PLATE / 2, P.SKIN / 2],
    "metal",
    "plate",
    None,
  )
  geom(
    obj,
    "cylinder",
    [0, 0, -P.SKIN - P.BACK / 2],
    [P.R, P.BACK / 2],
    name="back",
    kind="collision",
  )
  # A ring of wall proxies preserves the open bore and a finite support patch.
  for j in range(24):
    a = j * 2 * np.pi / 24
    r = (P.R + P.RI) * 0.5
    geom(
      obj,
      "box",
      [r * np.cos(a), r * np.sin(a), -P.SKIN - P.H / 2],
      [(P.R - P.RI) / 2, r * np.tan(np.pi / 24), P.H / 2],
      name=f"wall{j}",
      kind="collision",
      euler=nums([0, 0, a]),
      condim="4",
    )


@lru_cache(maxsize=1)
def meshes():
  parts = assets.load()
  parts["fitting"] = P.fitting()
  return {k + ".msh": assets.msh(*mesh) for k, mesh in parts.items()}


def description(mass=P.MASS, palette="white"):
  if not np.isfinite(mass) or not 0.04 <= mass <= 0.8:
    raise ValueError("Out of range mock-up mass")
  xml = fromstring(HEADER)
  xml.find("option").set("timestep", str(DT))
  for file in meshes():
    add(
      xml.find("asset"),
      "mesh",
      name=file[:-4],
      file=file,
      inertia="shell",
      smoothnormal="false",
      maxhullvert="112",
    )
  world = xml.find("worldbody")
  equipment(world)
  parent = world
  for j, link in enumerate(LINKS):
    body = add(
      parent,
      "body",
      name=link.name,
      pos=nums(link.mount[:3, 3]),
      quat=quat(link.mount[:3, :3]),
    )
    i = link.inertia
    add(
      body,
      "inertial",
      mass=str(link.mass),
      pos=nums(link.com),
      fullinertia=nums(i[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]),
    )
    if j:
      name = f"joint{j}"
      add(
        body,
        "joint",
        type="hinge",
        name=name,
        axis="0 0 1",
        range=nums(link.limits),
        damping=".035",
        armature=str([0.006, 0.007, 0.005, 0.003, 0.002, 0.0015][j - 1]),
      )
      limit = EFFORT[j - 1]
      add(
        xml.find("actuator"),
        "motor",
        name=f"motor{j}",
        joint=name,
        ctrlrange=nums([-limit, limit]),
      )
    mat = ("base", "base", "teal", "champagne", "champagne", "mint", "steel")[j]
    if palette == "white" and j in (1, 2, 3, 4, 5):
      mat = "shell"
    add(
      body, "geom", name=link.name + "_cad", type="mesh", mesh=link.name, material=mat
    )
    parent = body
  vacuum(parent, xml.find("equality"))
  workpiece(world, mass)
  # Fixed base is welded to world, so MuJoCo does not automatically filter
  # its shared revolute joint. Filter only this adjacent mounting pair.
  add(xml.find("contact"), "exclude", body1="base_link", body2="Link1")
  return xml


def build(mass=P.MASS, palette="white"):
  xml = description(mass, palette)
  return mj.MjModel.from_xml_string(tostring(xml, encoding="unicode"), assets=meshes())
