"""Use the EVA CAD arm, torque limits and tool unchanged. All geometry in metres."""

from xml.etree.ElementTree import SubElement as tag
from xml.etree.ElementTree import tostring

import mujoco as mj
import numpy as np

from eva_twin import part as P
from eva_twin.scene import camera, description, geom, meshes, nums

from .objects import CODES, PAINT

EDGE = 384
FOV = 32.0
SURVEY = np.array(
  [[x, y, 0.001] for x in (-0.344, -0.222, -0.098) for y in (-0.298, -0.042)]
)
EYE = 0.6
CX = -0.22
CY = 0.17
TABLE = 0.036
STATION = (-0.223, 0.0, 0.194)
MARKERS = ((0.14, 0.16, 0.18), (0.98, 0.98, 0.98))
ORANGE = (0.96, 0.54, 0.06)


def primitive(parent, kind, name, xy, z, dims, color, contact=False, group=2, **attrs):
  raw = dict(rgba=nums([*color, 1]), group=str(group), **attrs)
  if not contact:
    raw.update(contype="0", conaffinity="0")
  return tag(
    parent, "geom", name=name, type=kind, pos=nums([*xy, z]), size=nums(dims), **raw
  )


def shape(b, name, piece, z, h, rgb, contact=False):
  t, x, y, a, u = piece
  size = [a, u, h] if t == "box" else [a, h]
  xy = np.array((x, y)) * 0.001
  if t == "disk" and contact:
    # Keep a circular lip contact up top, but support the flat base on an
    # inscribed square. Cylinder/plane point contacts jitter under gravity.
    primitive(b, "cylinder", name, xy, z * 0.001, (a * 0.001, h * 0.001), rgb, False)
    geom(
      b,
      "cylinder",
      [*xy, (z + 1) * 0.001],
      [a * 0.001, (h - 1) * 0.001],
      name=name + "_cap",
      kind="collision",
    )
    geom(
      b,
      "box",
      [*xy, (z - h + 1) * 0.001],
      [a * 0.00069, a * 0.00069, 0.001],
      name=name + "_base",
      kind="collision",
    )
  else:
    return primitive(
      b,
      "box" if t == "box" else "cylinder",
      name,
      xy,
      z * 0.001,
      np.array(size) * 0.001,
      rgb,
      contact,
    )


def point_support(parent, name, piece, h):
  """Flat top, 2 mm relief underneath, finite inscribed sole contacts.

  Avoid degenerate box-on-box contacts on the bench. Neither the mass nor
  the top surface seen by the actuator is changed. Never project the object's
  position back onto the mat during simulation.
  """
  t, x, y, a, b = piece
  xy = 0.001 * np.array([x, y])
  shape(parent, name, piece, -h / 2, h / 2, PAINT[0], False)
  u = h * 0.0005 - 0.001
  if t == "box":
    points = [(x + k * (a - 2.7), y + j * (b - 2.7)) for k in (-1, 1) for j in (-1, 1)]
    geom(
      parent,
      "box",
      [*xy, -u],
      [a * 0.001, b * 0.001, u],
      name=name + "_contact",
      kind="collision",
    )
  else:
    points = [
      (x + (a - 2.7) * np.cos(d), y + (a - 2.7) * np.sin(d))
      for d in np.arange(6) * np.pi / 3
    ]
    geom(
      parent,
      "cylinder",
      [*xy, -u],
      [a * 0.001, u],
      name=name + "_contact",
      kind="collision",
    )
  for i, (px, py) in enumerate(points):
    geom(
      parent,
      "sphere",
      [px * 0.001, py * 0.001, (-h + 2.5) * 0.001],
      [0.0025],
      name=name + f"_foot{i}",
      kind="collision",
      condim="4",
    )


def spec(item, support="points"):
  if support not in ("points", "plain"):
    raise ValueError(support)
  xml = description()
  xml.set("model", "EVA tabletop manipulation")
  world = xml.find("worldbody")
  for e in list(world):
    if (
      (e.tag == "geom" and e.get("name") != "desk")
      or (e.tag == "body" and e.get("name") == "sample")
      or e.tag == "camera"
    ):
      world.remove(e)
  xml.find("visual/quality").set("offsamples", "0")
  xml.find("visual/global").attrib.update(offwidth="560", offheight="560")
  xml.find("visual/quality").set("shadowsize", "1024")
  for i, (x, y, h) in enumerate(SURVEY):
    primitive(
      world,
      "cylinder",
      "survey" + str(i),
      (x, y),
      h / 2,
      (0.005, h / 2),
      (0.93, 0.08, 0.10),
    )
  for j, sign in enumerate((-1, 1)):
    y = sign * CY
    name = ("conveyor", "receiver")[j]
    primitive(
      world,
      "box",
      name,
      (-0.24, y),
      TABLE / 2,
      (0.167, 0.109, TABLE / 2),
      ((0.21, 0.26, 0.30), (0.30, 0.42, 0.40))[j],
      True,
    )
    camera(
      world, ("pick", "place")[j], [CX, y, EYE], np.array([CX, y, 0]), (0, 1, 0), FOV
    )
    # Two fixed, slanted virtual readers. Use the indicated one only.
    cam = [STATION[0], sign * 0.034, 0.014]
    camera(world, "reader" + str(j), cam, np.array(STATION), (0, 1, 0), 80)
    primitive(
      world,
      "box",
      "scanner" + str(j),
      cam[:2],
      0.006,
      (0.022, 0.020, 0.006),
      (0.16, 0.18, 0.23),
      True,
    )
    primitive(
      world,
      "cylinder",
      "lens" + str(j),
      cam[:2],
      0.0126,
      (0.014, 0.0006),
      (0.07, 0.24, 0.31),
    )
  camera(world, "overview", [-0.69, -0.84, 0.62], np.array([-0.178, 0, 0.14]), fovy=36)
  # The arm starts between the two work surfaces.
  b = tag(
    world, "body", name="sample", pos=nums([*P.PICK, TABLE + item.height * 0.001])
  )
  tag(b, "freejoint", name="object")
  tag(
    b,
    "inertial",
    mass=str(P.MASS),
    pos=nums([0.0, 0.0, -item.height * 0.0005]),
    fullinertia=nums(np.array(item.inertia) * P.MASS * 1e-6),
  )
  for i, comp in enumerate(item.pieces):
    if support == "points":
      point_support(b, "plate" if i == 0 else f"solid{i}", comp, item.height)
      continue
    shape(
      b,
      "plate" if i == 0 else f"solid{i}",
      comp,
      -item.height / 2,
      item.height / 2,
      PAINT[0],
      True,
    )
  for i, comp in enumerate(item.forbidden):
    shape(b, f"avoid{i}", comp, 0.055, 0.05, ORANGE)
  # Fiducial ink has no collision thickness. Two dots encode heading, not grasp point.
  for j, mark in enumerate(item.marks):
    primitive(
      b,
      "cylinder",
      "ink" + str(j),
      np.array(mark) * 0.001,
      0.00013,
      (0.0044, 0.00002),
      MARKERS[j],
    )
  # Reflective routing label on the bottom, centred on the line of fiducials.
  u, v = np.asarray(item.marks).mean(0)
  center = np.array([u, v]) * 0.001
  primitive(
    b,
    "box",
    "black_border",
    center,
    -item.height * 0.001 - 0.000045,
    (0.018, 0.006, 0.000041),
    (0.05, 0.06, 0.08),
  )
  tag(
    xml.find("asset"),
    "material",
    name="label",
    emission=".67",
    rgba=nums([*CODES[0], 1]),
    specular="0",
  )
  geom(
    b,
    "box",
    [*center, -item.height * 0.001 - 0.00012],
    [0.015, 0.0045, 0.00005],
    "label",
    "route",
  )
  return xml


def build(item, support="points"):
  assets = {k: v for k, v in meshes().items() if k != "fitting.msh"}
  xml = spec(item, support)
  xml.find("asset").remove(xml.find("asset/mesh[@name='fitting']"))
  return mj.MjModel.from_xml_string(tostring(xml, encoding="unicode"), assets=assets)


def appearance(m, c):
  for j in range(len(SURVEY)):
    m.geom("survey" + str(j)).rgba[3] = float(
      c.noise in ("drift", "slide", "combined", "normal_tags")
    )

  for i in range(len(c.item.pieces)):
    m.geom("plate" if i == 0 else f"solid{i}").rgba[:3] = PAINT[c.paint]
  m.mat("label").rgba[:3] = CODES[c.code]


def snap(b, r, view, depth=False, *, noise=True, shot=0):
  """Perspective RGB-D input. Neither geom IDs nor simulator masks are exposed."""
  if view == "pick" and b.c.noise in ("drift", "combined"):
    # Physical camera mount perturbation only. No image or object teleport.
    from eva_twin.arm import rz

    key = b.m.camera(view).id
    position = b.d.cam_xpos[key].copy()
    rotation = b.d.cam_xmat[key].copy()
    rng = np.random.default_rng(41697 + b.c.seed)
    angle = rng.uniform(-np.pi, np.pi)
    radius = rng.uniform(0.003, 0.008)
    b.d.cam_xpos[key, :2] += radius * np.array([np.cos(angle), np.sin(angle)])
    b.d.cam_xmat[key] = (
      rz(np.deg2rad(rng.uniform(-7.0, 7.0))) @ rotation.reshape(3, 3)
    ).ravel()
  try:
    r.update_scene(b.d, camera=view)
    raw = r.render()
    if depth:
      r.enable_depth_rendering()
      r.update_scene(b.d, camera=view)
      z = r.render().copy()
  finally:
    if depth:
      r.disable_depth_rendering()
    if view == "pick" and b.c.noise in ("drift", "combined"):
      b.d.cam_xpos[key] = position
      b.d.cam_xmat[key] = rotation

  if noise:
    rng = np.random.default_rng(
      9407301
      + b.c.seed
      + int(shot) * 537811
      + ("pick", "place", "reader0", "reader1", "overview").index(view) * 9973
    )
    harsh = b.c.noise == "light"
    scale = rng.uniform(0.64, 0.94) if harsh else rng.uniform(0.89, 1.06)
    channel = rng.uniform(0.90, 1.12, 3) if harsh else rng.uniform(0.98, 1.02, 3)
    base = raw.astype("f4") * scale * channel
    if harsh:
      v, u = np.indices(base.shape[:2])
      line = (
        (v - EDGE * 0.5)
        + (u - EDGE * 0.5) * rng.uniform(-0.85, 0.85)
        + rng.uniform(-80, 80)
      )
      base += np.exp(-0.5 * (line / 14) ** 2)[:, :, None] * rng.uniform(40, 75)
    raw = np.clip(
      np.rint(base + rng.normal(0, 4.2 if harsh else 1.8, base.shape)), 0, 255
    ).astype("u1")
  if not depth:
    return raw
  if noise:
    z += rng.normal(0, 0.00048 if harsh else 0.00022, z.shape).astype("f4")
  return raw, np.rint(z * 1e4).clip(0, 65535).astype("u2")
