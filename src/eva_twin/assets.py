"""Rebuild the simulation meshes from this checkout's original, single-node GLBs."""

import hashlib
import json
import struct
import xml.etree.ElementTree as ET

import numpy as np

from . import CAD, HERE, NAMES, OUT

PACK = HERE / "assets" / "assembly.npz"


def glb(path):
  raw = path.read_bytes()
  magic, version, total, n, tag = struct.unpack_from("<4sIII4s", raw)
  assert (magic, version, total, tag) == (b"glTF", 2, len(raw), b"JSON")
  doc = json.loads(raw[20 : 20 + n])
  assert raw[24 + n : 28 + n] == b"BIN\x00"
  assert len(doc["nodes"]) == 1 and set(doc["nodes"][0]) <= {"name", "mesh"}
  (prim,) = doc["meshes"][0]["primitives"]
  assert prim.get("mode", 4) == 4

  def read(index):
    a = doc["accessors"][index]
    bv = doc["bufferViews"][a["bufferView"]]
    assert "byteStride" not in bv and bv["buffer"] == 0
    offset = 28 + n + bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    dtype = {5126: "<f4", 5123: "<u2", 5125: "<u4"}[a["componentType"]]
    return np.frombuffer(
      raw,
      dtype=dtype,
      offset=offset,
      count=a["count"] * {"SCALAR": 1, "VEC3": 3}[a["type"]],
    )

  points = read(prim["attributes"]["POSITION"]).reshape(-1, 3)
  faces = read(prim["indices"]).reshape(-1, 3)
  # Blender's glTF +Y up to the original URDF +Z up, determinant +1.
  return points[:, [0, 2, 1]] * np.array([1.0, -1.0, 1.0]), faces.astype(np.int32)


def msh(vertices, faces):
  return (
    struct.pack("<4i", len(vertices), 0, 0, len(faces))
    + vertices.astype("<f4", copy=False).tobytes()
    + faces.astype("<i4", copy=False).tobytes()
  )


def load():
  with np.load(PACK, allow_pickle=False) as a:
    return {k: (a[k + "_v"], a[k + "_f"]) for k in NAMES}


def sample_distances(a, b, rng, n=30000):
  import open3d as o3d

  # Uniform in triangle area including internal surfaces, not just CAD vertices.
  p = np.asarray(a.vertices)[np.asarray(a.triangles)]
  u = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
  sel = p[rng.choice(len(u), n, p=u / u.sum())]
  r, t = rng.random((2, n, 1))
  s = r**0.5
  x = (1 - s) * sel[:, 0] + s * ((1 - t) * sel[:, 1] + t * sel[:, 2])
  scene = o3d.t.geometry.RaycastingScene()
  scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(b))
  mm = scene.compute_distance(o3d.core.Tensor(x.astype("f4"))).numpy() * 1000
  return dict(
    zip(
      ("median_mm", "p95_mm", "p99_mm", "sample_max_mm"),
      np.quantile(mm, [0.5, 0.95, 0.99, 1]).round(6).tolist(),
    )
  )


def build():
  import open3d as o3d

  tree = ET.parse(CAD / "robot.urdf")
  names = tuple(link.get("name") for link in tree.findall("link"))
  assert names == NAMES
  rng = np.random.default_rng(1829)
  bundle = {}
  metrics = dict(
    urdf_sha256=hashlib.sha256((CAD / "robot.urdf").read_bytes()).hexdigest(),
    transform="x,-z,y [m]",
    samples_each_way=30000,
    seed=1829,
    open3d=o3d.__version__,
    links={},
  )
  for name, budget in zip(NAMES, (29500, 24500, 16500, 23500, 23500, 10800, 1800)):
    path = CAD / "meshes" / (name + ".glb")
    v, f = glb(path)
    raw = o3d.geometry.TriangleMesh(
      o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f)
    )
    raw.remove_duplicated_vertices().remove_degenerate_triangles()
    raw.remove_duplicated_triangles().remove_unreferenced_vertices()
    slim = raw.simplify_quadric_decimation(budget, boundary_weight=5.0)
    slim.remove_duplicated_vertices().remove_degenerate_triangles()
    slim.remove_duplicated_triangles().remove_unreferenced_vertices()
    sv, sf = np.asarray(slim.vertices).astype("<f4"), np.asarray(slim.triangles)
    # Remove exactly collapsed triangles after quantization to float32.
    a, b, c = np.moveaxis(sv[sf], 1, 0)
    sf = sf[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-13]
    bundle[name + "_v"], bundle[name + "_f"] = sv, sf.copy()
    res = metrics["links"][name] = dict(
      glb_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
      source_triangles=len(f),
      triangles=len(sf),
      vertices=len(sv),
      bounds_mm=(np.array([v.min(0), v.max(0)]) * 1000).round(4).tolist(),
      bounds_error_mm=float(
        np.max(abs(np.concatenate([sv.min(0) - v.min(0), sv.max(0) - v.max(0)]))) * 1000
      ),
      original_to_reduced=sample_distances(raw, slim, rng),
      reduced_to_original=sample_distances(slim, raw, rng),
    )
    print(name, len(f), len(sf), res["original_to_reduced"], flush=True)
  PACK.parent.mkdir(exist_ok=True)
  OUT.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(PACK, **bundle)
  metrics["pack_sha256"] = hashlib.sha256(PACK.read_bytes()).hexdigest()
  (OUT / "mesh_fidelity.json").write_text(
    json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
  )


if __name__ == "__main__":
  build()
