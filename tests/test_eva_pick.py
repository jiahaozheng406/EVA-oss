"""Physics, causal observation and exact deployment boundaries for EVA pick/place."""

import os
from dataclasses import replace

import numpy as np
import pytest

# ruff: noqa: E402
mj = pytest.importorskip("mujoco")
cv2 = pytest.importorskip("cv2")
pytest.importorskip("scipy")
from eva_pick import control
from eva_pick.bare import detect
from eva_pick.bench import ORDINARY, groups
from eva_pick.capture import task
from eva_pick.control import jacobian, tip
from eva_pick.dataset import DATA, blocks
from eva_pick.deploy import policy
from eva_pick.episode import Bench
from eva_pick.features import Learned, observe_packet
from eva_pick.layout import arrange, feasible
from eva_pick.objects import ID, NEG, NOVEL, object_of, scene
from eva_pick.pair import PairBench
from eva_pick.pair_scene import DUOS
from eva_pick.plant import HOME
from eva_pick.policy import checked
from eva_pick.vision import CONTACTS, NOMINAL, OFF, SHARE, Reject, choose, observe
from eva_pick.world import build
from eva_twin import part

graphics = pytest.mark.skipif(
  os.getenv("EVA_SIM_RENDER_TESTS") != "1",
  reason="needs an offscreen MuJoCo GL context",
)


def weights(name="act_fk", tag="r1"):
  pytest.importorskip("onnxruntime")
  try:
    return checked(name, 31, tag)
  except FileNotFoundError:
    pytest.skip("Local EVA checkpoints have not been built")


def test_partition_leakage():
  seen = set()
  for split in (
    "fit",
    "valid",
    "dev",
    *ORDINARY,
    "reject",
    "light",
    "payload",
    "drift",
    "slide",
    "combined",
    "counter",
  ):
    ids = [c.seed for _, _, cases in groups(split) for c in cases]
    assert len(ids) == len(set(ids)) * (3 if split == "counter" else 1)
    assert not set(ids) & seen
    seen.update(ids)
  assert set(ID).isdisjoint(NOVEL + NEG)
  assert all(c.kind not in NOVEL + NEG for _, _, cases in blocks("fit") for c in cases)


def test_mesh_actuators_and_footprint():
  m = build(object_of("frame"))
  assert (m.nu, m.nq, m.nv, m.neq) == (6, 13, 12, 3)
  assert m.opt.timestep == pytest.approx(0.002)
  assert NOMINAL == pytest.approx(part.CUP * 1000)
  np.testing.assert_allclose(CONTACTS.mean(1), OFF, atol=1e-8)
  np.testing.assert_allclose(SHARE.sum(1), 1.0, atol=1e-8)
  np.testing.assert_allclose((SHARE[:, :, None] * CONTACTS).sum(1), 0.0, atol=1e-7)
  assert not object_of("frame").usable([[0, 0]])[0]
  assert not object_of("parcel").usable([[0, 3]])[0]
  for kind in ID + NOVEL + NEG:
    v = object_of(kind, 0.92)
    assert v.area > 0 and min(v.inertia[:3]) > 0
    assert v.width > 0 and v.length > 0 and v.height > 0


@pytest.mark.parametrize("j", range(6))
def test_differential_kinematics(j):
  e = np.eye(6)[j] * 1e-6
  q = HOME + np.array([0.025, 0.012, -0.1, 0.01, 0.055, 0.12])
  ahead = tip(q + e)
  behind = tip(q - e)
  lin = (ahead[:3, 3] - behind[:3, 3]) / 2e-6
  dR = ((ahead[:3, :3] - behind[:3, :3]) / 2e-6) @ tip(q)[:3, :3].T
  ang = dR[(2, 0, 1), (1, 2, 0)]
  np.testing.assert_allclose(np.r_[lin, ang], jacobian(q)[:, j], atol=2e-8)


def test_confirmed_geometry_and_layout():
  for j in range(len(DUOS)):
    for s in (0.86, 0.92, 0.98):
      t = arrange(972310 + j, j, s)
      assert feasible(t)
      assert sorted(t.order) == [0, 1]
      a = replace(t, order=t.order[::-1])
      assert a.items == t.items
      assert a == arrange(t.seed, j, s, first=1 - t.order[0])
      for c in t.items:
        assert tuple(c.target) == t.slots[c.paint]


@pytest.mark.parametrize(
  "extra",
  [
    {"kind": "missing"},
    {"method": "../file"},
    {"seed": True},
    {"seed": 2e5},
    {"scale": float("nan")},
    {"scale": float("inf")},
    {"source": [0.0, 0.0, 0.0]},
    {"source": [-220.0, -175.0, False]},
    {"goal": [-249, 201, 0]},
    {"joint": [0.0] * 6},
    {"task": "sort", "goal": [-212, 180, 0]},
    {"pair": 1},
    {"kind": "tin", "task": "unknown"},
  ],
)
def test_input_contract(extra):
  with pytest.raises(ValueError):
    task(dict(dict(method="active", kind="book", seed=432), **extra))


def test_no_information_across_read_phase():
  sample = next((DATA / "fit" / "samples").glob("*.npz"), None)
  if not sample:
    pytest.skip("Local simulated training set not available")
  with np.load(sample, allow_pickle=False) as data:
    assert not np.any(data["fields"][:, :4, 8:14])
    assert np.all(data["fields"][:, 4:, 8] != 0.0)
    assert len(set(data["seed"])) == len(data["seed"])


@graphics
def test_contact_candidates_respect_silhouette():
  cv2.setNumThreads(1)
  with Bench() as b:
    im, z = b.photograph(scene(7910023, "parcel", 1.0))
    obs = observe(im, z)
    best = choose(obs)
    fixed = choose(obs, "legacy")
    assert min(best.margins) >= 0.55 and min(fixed.margins) < 0.0
    assert not np.allclose(best.cups, fixed.cups)
    ctx = control.Inputs.start(obs, best, control.Command(1, "sort", (0, 0, 0)))
    assert not np.any(observe_packet(ctx, HOME, 0)["vision"][:, 6:])
    with pytest.raises(ValueError):
      observe_packet(ctx, HOME, 5)
    for k in NEG:
      obs = observe(*b.photograph(scene(2020321, k, 1.0)))
      with pytest.raises(Reject, match="no_seal"):
        choose(obs)


@graphics
def test_inference_is_six_axis_without_ik(monkeypatch):
  weights()

  def stop(*a, **kw):
    raise AssertionError("Full geometry solver was called")

  monkeypatch.setattr(control, "expert", stop)
  monkeypatch.setattr(control, "solve", stop)
  monkeypatch.setattr(control.Inputs, "spec", stop)
  cv2.setNumThreads(1)
  with Bench() as sim:
    records = []
    for code in range(3):
      spec = replace(scene(2510400, "parcel", 1.0), code=code)
      p = policy("active")
      r = sim.run(spec, p, record=True)
      assert r["info"]["success"] and r["info"]["route"] == code
      assert r["info"]["physical_calls"] == 8 and r["info"]["q_correction"] == 0
      assert all(float(r["info"][f"j{k}_range"]) > 1.0 for k in range(1, 7))
      assert np.array(r["actions"]).shape == (8, 7)
      np.testing.assert_allclose(r["raw"], np.array(r["actions"])[:, :6], atol=1e-8)
      assert [k for k, v in p.predictions] == list(range(8))
      assert all(v.shape == (4, 7) for _, v in p.predictions)
      assert min(len(r["states"]), len(r["times"])) == 8
      assert not sim.b.holding and not sim.b.bad_contacts and not sim.b.broken
      records.append(r)
    assert len({v["info"]["feed"] for v in records}) == 1
    assert all(
      np.array_equal(v["actions"][:4], records[0]["actions"][:4]) for v in records
    )
    assert len({tuple(v["target"]) for v in records}) == 3
    assert all(
      not np.allclose(v["actions"][4], records[0]["actions"][4]) for v in records[1:]
    )


@graphics
def test_both_items_unmarked_one_time_axis():
  cv2.setNumThreads(1)
  t = arrange(3941100, 2, 0.92)
  with PairBench() as sim:
    first = sim.photograph(t)
    assert len(detect(*first)) == 2
    m = sim.b.m
    assert (m.nu, m.nq, m.neq) == (6, 20, 6)
    assert all(
      m.geom(i).name.removeprefix("second_")
      not in ("ink0", "ink1", "route", "black_border")
      for i in range(m.ngeom)
    )
    for color in (0, 1):
      c = replace(t, order=(color, 1 - color))
      r = sim.run(c, policy("rule_active"), first, record=True)
      assert r["info"]["success"], r["info"]
      assert len(r["actions"]) == 16 and r["info"]["read_0"] == color
      assert r["info"]["observed_1"] == 1
      assert not np.any(np.array(r["fields"])[[0, 1, 2, 3, 8, 9, 10, 11], 8:14])
      assert np.all(np.diff(r["times"]) > 0.0)
      assert np.all(np.diff([row[0] for row in sim.b.records]) > 0)
      assert sim.b.d.time > 12 and sim.b.d.eq_active.sum() == 0
      assert all(set(v) == {"receiver"} for v in sim.b.ground)


def test_block_restarts_only_at_new_measurement(monkeypatch):
  import eva_pick.features as f

  monkeypatch.setattr(f, "observe_packet", lambda ctx, enc, t: t)
  monkeypatch.setattr(f, "decode", lambda path, t: np.full((4, 7), t, dtype=float))
  a = Learned("stub", ["unused"], strategy="block")
  for t in range(8):
    assert np.all(a.next(None, t, HOME)[0] == (t // 4) * 4)
  assert len(a.predictions) == 2
  b = Learned("stub", ["unused"])
  for t in range(8):
    y = b.next(None, t, HOME)[0]
    if t in (0, 4):
      np.testing.assert_allclose(y, t)
    else:
      assert np.all((y > t // 4 * 4) & (y < t))
  assert len(b.predictions) == 8
