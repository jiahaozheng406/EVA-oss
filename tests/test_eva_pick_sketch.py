"""New drawings, correspondence signs, fixed-camera masks and policy decisions."""

import os

import numpy as np
import pytest

# ruff: noqa: E402
pytest.importorskip("mujoco")
pytest.importorskip("scipy")
cv2 = pytest.importorskip("cv2")
from eva_pick import OUT
from eva_pick.capture import Lab, task
from eva_pick.control import tip
from eva_pick.layout import feasible
from eva_pick.live import Archive
from eva_pick.monochrome import MonoBench, regions, tray, verify
from eva_pick.sketch import DrawingBench, align, refine, register_pair, signature
from eva_pick.sketch_scene import PRESETS, arrange, example, grid, solid

graphics = pytest.mark.skipif(
  os.getenv("EVA_SIM_RENDER_TESTS") != "1", reason="Needs MuJoCo offscreen rendering"
)


def needs_models():
  pytest.importorskip("onnxruntime")
  if not (OUT / "grasp/rank.onnx").is_file():
    pytest.skip("No local learned weights")


@pytest.mark.parametrize("drawing", list(PRESETS.values()))
def test_rigid_grid_geometry(drawing):
  a = grid(drawing)
  unit = 11.5
  obj = solid(drawing, unit, 34.5, "sketch0")
  assert obj.area == pytest.approx(sum(4 * x[3] * x[4] for x in obj.pieces))
  inertia = obj.inertia
  assert inertia[0] * inertia[1] > inertia[3] ** 2
  center = np.argwhere(a > 0)[:, ::-1].mean(0)
  y, x = np.mgrid[:9, :9]
  coordinates = (np.stack((x, y), axis=-1) - center) * [unit, -unit]
  np.testing.assert_array_equal(obj.waterline(coordinates), a > 0)
  np.testing.assert_array_equal(obj.usable(coordinates), a == 1)
  assert (
    max(abs(sum([4 * p[3] * p[4] * np.asarray(p[1:3]) for p in obj.pieces]))) < 1e-7
  )


@pytest.mark.parametrize(
  "bad", ["0" * 81, "1" * 80, "1" * 35 + "0" * 12 + "1" * 34, "2" * 80 + "x", None, 42]
)
def test_no_disconnected_sketch(bad):
  with pytest.raises(ValueError):
    grid(bad)


@pytest.mark.parametrize(
  "change",
  [
    {"turns": [12, float("nan")]},
    {"units": [100, 12]},
    {"heights": [24, 32]},
    {"mono": "yes"},
    {"occlusion": "one"},
    {"mono": True, "method": "mono", "occlusion": "unknown"},
    {"first": True},
    {"turns": [0, 112]},
    {"method": "active"},
    {"noise": "drift"},
    {"source": [0, 0, 0]},
    {"drawings": [{}, []]},
  ],
)
def test_reject_sketch_shape_errors(change):
  req = dict(example(), method="dial")
  with pytest.raises(ValueError):
    task({**req, **change})


@pytest.mark.parametrize("angle", [-109, -90, -13, 22, 74, 98, 110])
def test_normalized_circular_registration(angle):
  drawing = grid(PRESETS["积木车"])
  base = np.zeros((220, 220), np.float32)
  base[56:164, 56:164] = cv2.resize(
    drawing, (108, 108), interpolation=cv2.INTER_NEAREST
  )
  origin = np.array([109.5, 109.5])
  shift = np.array([8.0, -15.0])
  inv = cv2.getRotationMatrix2D(tuple(origin), angle, 1.12)
  inv[:, 2] += shift
  image = cv2.warpAffine(base, inv, base.shape)
  result, score = align(
    signature(base, origin, 1.0), signature(image, origin + shift, 1 / 1.12)
  )
  assert abs(result - angle) < 0.35 and score > 0.95


def test_pose_layout_and_meter_to_millimeter_scaling():
  c = arrange(**example())
  assert feasible(c)
  m = tray(**example())
  assert np.allclose(c.slots, m.slots)
  assert c.order == m.order
  assert len({q.paint for q in m.items}) == 1
  assert all(x.item == y.item for x, y in zip(c.items, m.items))
  for piece, request in zip(m.items, (90, -72)):
    assert piece.heading - piece.yaw == pytest.approx(request)


def test_one_bounded_pose_update():
  from eva_pick.plant import HOME

  reference = tip(HOME)
  q = HOME + np.array([0.012, 0.024, -0.01, 0.007, 0.016, -0.013])

  class Goal:
    def spec(self, t):
      return reference

  updated = refine(q, Goal(), 1, None)
  assert max(abs(updated - q)) <= np.deg2rad(2.5)
  assert np.linalg.norm(tip(updated) - reference) < 0.25 * np.linalg.norm(
    tip(q) - reference
  )
  np.testing.assert_array_equal(refine(q, Goal(), 7, None), q)


def test_under_camera_does_not_use_hue():
  a = np.zeros((192, 192), bool)
  a[45:150, 46:148] = True
  depth = np.zeros((384, 384), dtype="u2")
  depth[::2, ::2] = np.where(a, 1451, 0)
  ideal = np.full((192, 192), 0.145)
  assert verify(a, ideal, depth)[0] == 1
  depth[:, 192:] = 0
  rate, mask = verify(a, ideal, depth)
  assert 0.47 < rate < 0.53 and not mask[:, 96:].any()


def test_streaming_replay_index(tmp_path):
  import base64
  import gzip

  p = tmp_path / "test.html"
  data = gzip.compress(b'{"test":1}', mtime=0)
  p.write_bytes(
    b"<head>\n"
    + Archive.head
    + b'case_1">'
    + base64.b64encode(data)
    + Archive.tail
    + b"body"
  )
  a = Archive(p)
  assert a.shell == b"<head>\nbody" and a.get("case_1") == data
  assert a.get("not_recorded") is None and a.get("../case_1") is None


@graphics
def test_novel_shape_observation_and_full_joint_inference(monkeypatch):
  needs_models()
  from eva_pick import control

  def no_solver(*args, **kwargs):
    raise AssertionError("ACT must not call the geometry teacher at runtime")

  monkeypatch.setattr(control, "expert", no_solver)
  monkeypatch.setattr(control, "solve", no_solver)
  c = arrange(**example())
  with DrawingBench() as lab:
    f = lab.observe(c)
    mapping = register_pair(*f[0], f[1])
    np.testing.assert_allclose(mapping["delta"], [90, -72], atol=0.4)
    assert all(not lab.b.m.geom(i).name.startswith("ink") for i in range(lab.b.m.ngeom))
    d = lab.run(c, "dial_trim", f, True)
    assert d["info"]["n"] == d["info"]["physical_calls"] == 16
    assert d["info"]["success"] and d["info"]["final_overlap"] > 0.9
    assert np.all(np.ptp(d["raw"], axis=0) > np.deg2rad(1))
    assert np.rad2deg(abs(np.asarray(d["actions"])[:, :6] - d["raw"]).max()) < 2.50001
    assert len(d["calls"]) == 16 and d["calls"][1][1].shape == (4, 7)


@graphics
def test_same_color_sensor_recheck_and_no_second_drop():
  needs_models()
  c = tray(**example())
  with MonoBench() as lab:
    feed = lab.observe(c)
    rgb, z = feed[0]
    assert len(regions(rgb, z)) == 2
    # Identical depth-only regions even after removing color contrast.
    a = regions(rgb, z)
    b = regions(np.zeros_like(rgb), z)
    for x, y in zip(a, b):
      np.testing.assert_array_equal(x.surface, y.surface)
      np.testing.assert_allclose(x.center, y.center)
    old = lab.run(c, "mono_color", feed)
    assert not old["info"]["n"] and old["info"]["state"] == "ambiguous"
    alt = lab.run(c, "mono", feed, True, occlusion="one")
    stopped = lab.run(c, "mono", feed, True, occlusion="both")
    np.testing.assert_array_equal(alt["actions"][:4], stopped["actions"])
    assert old["info"]["feed"] == alt["info"]["feed"] == stopped["info"]["feed"]
    assert alt["info"]["success"] and alt["info"]["extra_views"] == 1
    assert alt["info"]["initial_check"] < 0.65 and alt["info"]["check0"] > 0.90
    assert stopped["info"]["state"] == "bottom_shape" and stopped["info"]["n"] == 4
    assert lab.b.holding and stopped["info"]["vented"] == 0


@graphics
def test_inconclusive_identical_goal_stops_before_motion():
  needs_models()
  lab = Lab()
  try:
    req = example(
      9415010, "猫耳", "猫耳", (35, -55), (12, 12), mono=True, method="mono"
    )
    run = lab.run(req)
    assert run["info"]["state"] == "unmatched" and run["info"]["n"] == 0
    assert not run["predictions"]
  finally:
    lab.close()
