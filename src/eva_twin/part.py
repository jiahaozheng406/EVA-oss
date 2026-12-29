"""A closed-back demonstration fitting. Profile ratios from slide 6, scale assumed."""

import numpy as np

D = 0.160
R = D / 2
H = D * 0.50
RI = D * 0.454
RIM = D * 0.075
# Ignore the bright transition and the last 2.72 mm of the straight wall in the optical band.
RIM_MASK = D * 0.092
PORT = D * 0.020
PORTS = (0.042 * D, 0.391 * D)  # axial distances from the closed face
PLATE = 0.092
SKIN = 0.001
BACK = 0.0015
MASS = 0.150
# Workpiece origin at the centre of the plate's contact surface, +Z up.
PICK = np.array([-0.230, -0.174])
STAGE = np.array([-0.230, 0.0])
DROP = np.array([-0.230, 0.174])
DECK = 0.036
Z0 = DECK + H + SKIN
CUP = 0.0085
SPREAD = 0.028
TOOL = 0.112
CUPS = np.array(
  [[SPREAD * np.cos(t), SPREAD * np.sin(t), TOOL] for t in np.arange(3) * 2 * np.pi / 3]
)
SIDE_CAM = np.array([-0.505, 0.0, 0.160])
BORE_CAM = np.array([-0.171, 0.0, 0.019])


def fitting():
  """Closed oriented triangular shell with two diametrically opposed pairs of ports.

  Shared vertices on the exterior, flared rim, inner wall, back, and port bores
  permit ray tests against the open cavity. Collision proxies remain separate.
  """
  verts, faces, lookup = [], [], {}
  segments = 160

  # z is the positive distance down from the flat surface, angles CCW from +X.
  def vertex(a, z, r):
    v = (r * np.cos(a), r * np.sin(a), -z - SKIN)
    key = tuple(np.round(v, 10))
    if key not in lookup:
      lookup[key] = len(verts)
      verts.append(v)
    return lookup[key]

  def strip(left, right, reverse=False):
    for j in range(len(left) - 1):
      for tri in [
        (left[j], right[j], right[j + 1]),
        (left[j], right[j + 1], left[j + 1]),
      ]:
        if len(set(tri)) == 3:
          faces.append(tri[::-1] if reverse else tri)

  def ring(r, z):
    return [vertex(a, z, r) for a in np.linspace(0, 2 * np.pi, segments + 1)]

  # Start at the centre of the solid back, then follow the profile clockwise.
  profile = [(0, 0), (R, 0), (R, H - RIM)]
  for t in np.linspace(0, np.pi / 2, 16)[1:]:
    profile.append((R - (R - RI - 0.0007) * (1 - np.cos(t)), H - RIM + RIM * np.sin(t)))
  profile += [(RI, H), (RI, H - RIM), (RI, BACK), (0, BACK)]
  for (r0, z0), (r1, z1) in zip(profile, profile[1:]):
    if r0 == r1 and max(z0, z1) == H - RIM:
      continue
    strip(ring(r0, z0), ring(r1, z1))

  half = 2
  da = 2 * np.pi / segments
  # The upper bore grazes the thin back. Keep the lip closed.
  windows = [(z - 0.0051, z + 0.0051) for z in PORTS]
  assert BACK < windows[0][0] < windows[0][1] < windows[1][0] < windows[1][1] < H - RIM
  for r, start, reverse in [(R, 0, False), (RI, BACK, True)]:
    bounds = [start, *[s for w in windows for s in w], H - RIM]
    bounds[1] = max(bounds[1], start + 0.0001)
    for k, (low, high) in enumerate(zip(bounds, bounds[1:])):
      spans = (
        [(0, segments)]
        if k % 2 == 0
        else [(half, segments // 2 - half), (segments // 2 + half, segments - half)]
      )
      for first, last in spans:
        angles = np.arange(first, last + 1) * da
        depths = np.linspace(low, high, 9 if k % 2 else 2)
        for u, v in zip(depths, depths[1:]):
          strip(
            [vertex(a, u, r) for a in angles],
            [vertex(a, v, r) for a in angles],
            reverse,
          )
  for center in [0, np.pi]:
    for level, (z0, z1) in zip(PORTS, windows):
      inner = []
      for r, start, reverse in [(R, 0, False), (RI, BACK, True)]:
        low = max(z0, start + 0.0001)
        # A rectangular patch in (azimuth,depth) annularly remeshed
        # to an approximately circular bore. Upper hole must clear back.
        edge = [(j * da, low) for j in range(-half, half + 1)]
        edge += [(half * da, z) for z in np.linspace(low, z1, 9)[1:-1]]
        edge += [(j * da, z1) for j in range(half, -half - 1, -1)]
        edge += [(-half * da, z) for z in np.linspace(z1, low, 9)[1:-1]]
        hole = []
        for a, z in edge:
          t = np.arctan2(z - level, a * R)
          hole.append(
            vertex(
              center + np.arcsin(PORT * np.cos(t) / r), level + PORT * np.sin(t), r
            )
          )
        outer = [vertex(a + center, z, r) for a, z in edge]
        strip(outer + outer[:1], hole + hole[:1], reverse)
        inner.append(hole + hole[:1])
      strip(*inner)
  return np.asarray(verts, dtype="<f4"), np.asarray(faces, dtype="<i4")
