"""Physical and information-flow checks for the visual goal, ramp and contact experiments."""

import os
from dataclasses import replace

import numpy as np
import pytest

# ruff: noqa: E402
pytest.importorskip("cv2")
pytest.importorskip("mujoco")
pytest.importorskip("scipy")

from eva_pick import OUT, control, episode
from eva_pick.atlas import code, specimen
from eva_pick.axis_trials import Intervention
from eva_pick.capture import Lab, task
from eva_pick.clearance import segment
from eva_pick.control import tip
from eva_pick.incline import InclineBench
from eva_pick.incline_model import basis, change, predict
from eva_pick.incline_scene import case
from eva_pick.incline_vision import estimate
from eva_pick.layout import feasible
from eva_pick.learned_grip import run as neural_episode
from eva_pick.near import gap_fn
from eva_pick.policy import checked
from eva_pick.stencil import StencilBench, kit, match
from eva_pick.tight import spacing
from eva_pick.vision import Reject
from eva_twin.motion import MAX_ACCEL, MAX_SPEED

graphics = pytest.mark.skipif(
  os.getenv("EVA_SIM_RENDER_TESTS") != "1", reason="needs MuJoCo rendering"
)


def onboard(extra=None):
  pytest.importorskip("onnxruntime")
  if extra is not None and not (OUT / extra).exists():
    pytest.skip("Optional branch not trained")
  try:
    for tag in ("r1", "r2"):
      checked("act_fk", 31, tag)
  except FileNotFoundError:
    pytest.skip("EVA local actor files required")


def test_same_area_each_swap_changes_only_goals():
  for i in range(8):
    a = kit(6310000 + i * 5000, i)
    b = kit(a.seed, i, flip=True)
    assert feasible(a) and feasible(b)
    assert abs(a.items[0].item.area - a.items[1].item.area) < 1.0e-6
    assert a.order == b.order and a.pitch == b.pitch
    for j in range(2):
      x, y = a.items[j], b.items[j]
      assert (x.dx, x.dy) == (b.items[1 - j].dx, b.items[1 - j].dy)
      assert x == replace(y, dx=x.dx, dy=x.dy)


def test_camera_inputs_are_not_truth_poses():
  p = specimen(code("tee", 0, 2))
  q = specimen(code("tee", 4, 2))
  assert p.scale != q.scale and replace(p, scale=q.scale) == q
  assert p.item.pieces != q.item.pieces
  c = spacing(5720005, 2, 0.65)
  a, b = c.items
  assert gap_fn(a, b)(np.array([b.x - a.x, b.y - a.y])) == pytest.approx(
    0.65, abs=0.002
  )


@pytest.mark.parametrize(
  "extra",
  [
    dict(kit=-1, method="outline"),
    dict(kit=1, method="outline", flip="yes"),
    dict(kit=0, pair=1, method="outline"),
    dict(kit=1, method="mix"),
    dict(pair=8, method="fine", noise="combined", gap=2.0),
    dict(pair=8, method="fine", gap=3.4),
    dict(pair=5, method="fine", gap=2.0),
    dict(kind="el", slope=190, method="slope"),
    dict(kind="el", slope=9, method="mix"),
    dict(kind="tin", azimuth=70, method="active"),
    dict(fixture=True, method="active"),
    dict(kit=1, method="outline", goal=[-225.0, 150.0, 0.0]),
  ],
)
def test_no_unsupported_hybrid_inputs(extra):
  with pytest.raises(ValueError):
    task(dict(seed=21, **extra))


def test_straight_lift_velocity_acceleration_and_drift():
  from eva_twin.motion import SEED

  q = SEED.copy()
  a = tip(q)[:3, 3]
  joints, v, acc = segment(q, a[2] + 0.032, 0.002)
  assert np.all(abs(v) <= MAX_SPEED) and np.all(abs(acc) <= MAX_ACCEL)
  p = np.stack([tip(j)[:3, 3] for j in joints])
  assert np.max(np.linalg.norm(p[:, :2] - a[:2], axis=1)) < 0.00006
  assert abs(p[-1, 2] - a[2] - 0.032) < 0.00006
  with pytest.raises(Reject):
    segment(q, a[2] + 0.09, 0.002)


def test_basis_and_identity_correction():
  theta = np.deg2rad([0.0, 9.5, -7.2])
  n = np.stack([np.sin(theta), 0 * theta, np.cos(theta)], 1)
  R = basis(n)
  np.testing.assert_allclose(R[:, :, 2], n, atol=1.0e-12)
  np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1.0e-12)
  np.testing.assert_array_equal(change(n[0], 0.0, True), np.zeros(3))
  onboard("incline/models/31/slope.onnx")
  q = np.array([-0.24, 0.08, -2.7, -2.34, 0.0, 0.4])
  np.testing.assert_array_equal(predict(q, n[0], 0.0, True), q)


@graphics
def test_neural_selection_never_calls_geometric_rank_or_ik(monkeypatch):
  onboard("grasp/rank.onnx")
  calls = []

  def check(obs, method):
    calls.append(method)
    assert method == "center"
    return original(obs, method)

  def no_ik(*args, **kwargs):
    raise AssertionError("Should not synthesize postures via IK")

  original = episode.choose
  monkeypatch.setattr(episode, "choose", check)
  monkeypatch.setattr(control, "expert", no_ik)
  monkeypatch.setattr(control, "solve", no_ik)
  with episode.Bench() as b:
    r = neural_episode(b, specimen(code("tee", 0, 0)), "grasp_act", record=True)
    assert calls == ["center"] and r["info"]["success"]
    assert r["info"]["offset_y"] == 12 and r["info"]["learned_steps"] == 8
    assert r["scoremap"]["heat"].shape == (96, 96)


@graphics
def test_visual_target_replacement_and_early_stop():
  onboard()
  c = kit(6310000, 0)
  with StencilBench() as b:
    src, target = b.observe(c)
    flipped = kit(c.seed, 0, flip=True)
    src2, other = b.observe(flipped)
    assert all(np.array_equal(x, y) for x, y in zip(src, src2))
    assert not np.array_equal(target, other)
    a = b.run(c, "outline", (src, target))
    alt = b.run(flipped, "outline", (src, other))
    # Substitute the other image without changing evaluation geometry.
    wrong = b.run(c, "outline", (src, other))
    assert (
      a["info"]["success"] and alt["info"]["success"] and not wrong["info"]["success"]
    )
    np.testing.assert_array_equal(alt["actions"], wrong["actions"])
    np.testing.assert_array_equal(a["actions"][:4], alt["actions"][:4])
    assert not np.allclose(a["actions"][5], alt["actions"][5])
    bad = b.observe(c, missing=True)
    with pytest.raises(Reject):
      match(*bad[0], bad[1], "outline")
    r = b.run(c, "outline", bad)
    assert r["info"]["n"] == 0 and r["info"]["state"] == "template"


@graphics
def test_ramp_q5_is_vision_conditioned_no_absolute_ik(monkeypatch):
  onboard("incline/models/31/slope.onnx")
  from eva_pick import incline

  def forbid(*a, **kw):
    raise AssertionError("No absolute IK in a learned rollout")

  monkeypatch.setattr(incline, "solve", forbid)
  monkeypatch.setattr(incline, "expert", forbid)
  c = case(8410633, "book", 9.5, 97.0, 1.07)
  with InclineBench() as b:
    rgb, z = b.photograph(c)
    plane = estimate(rgb, z)
    assert np.dot(plane.normal, c.surface()[:, 2]) > 0.99999
    xyz = plane.world(plane.obs.center)
    assert np.linalg.norm(xyz - b.b.d.qpos[6:9] * 1.0e3) < 0.5
    r = b.run(c, "slope", (rgb, z), True)
    m = r["info"]
    assert m["success"] and m["learned_steps"] == 8 and m["adapter_calls"] == 3
    assert abs(m["j5_pick"]) > 8 and m["normal_alignment"] < 0.4
    np.testing.assert_allclose(np.array(r["actions"])[3:, :6], r["raw"][3:])
    assert np.all(b.b.d.eq_active == 0) and b.b.supported == {"receiver"}
    stop = b.run(c, "hold5", (rgb, z), True)
    assert not stop["info"]["success"] and abs(stop["info"]["j5_pick"]) < 0.01


@graphics
def test_replay_bench_swap_and_sensor_guard():
  onboard("incline/models/31/slope.onnx")
  if not (OUT / "optics/segment.onnx").exists():
    pytest.skip("No optics weights")
  lab = Lab()
  try:
    opts = dict(seed=4635006, pair=13, scale=1.0, noise="combined")
    a = lab.run(dict(method="clear", **opts))
    b = lab.run(dict(method="mix", **opts))
    assert a["info"]["success"] and b["info"]["state"] == "collision"
    assert a["info"]["feed"] == b["info"]["feed"]
    opts = dict(seed=8440340, kind="cross", slope=6.0, azimuth=-113.0, noise="light")
    r = lab.run(dict(method="slope_stack", **opts))
    assert r["info"]["success"] and r["info"]["vision_source"] == "region"
    assert r["packets"][0]["classified"] != r["packets"][0]["top"]
    assert r["packets"][0]["radius"] > 1.0
  finally:
    lab.close()


def test_loaded_channels_never_overwrite_unmasked_actions():
  onboard("ablation/nominal.npz")
  x = Intervention("omit4")
  control_input = type("Ctx", (), {"command": type("Cmd", (), {"sign": 1})()})()
  q = np.linspace(-1.0, 1.0, 6)
  x.core.next = lambda *_: (q, 0.0, q)
  y, gate, raw = x.next(control_input, 1, np.zeros(6))
  np.testing.assert_array_equal(raw, q)
  assert np.flatnonzero(y != raw).tolist() == [3] and gate == 0.0
