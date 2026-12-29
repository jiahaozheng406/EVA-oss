"""Properties of the release index, same-color interventions and joint limits."""

import base64
import gzip
import os

import numpy as np
import pytest

# ruff: noqa: E402
pytest.importorskip("mujoco")
pytest.importorskip("scipy")
pytest.importorskip("cv2")
from eva_pick import OUT
from eva_pick.capture import Lab, task
from eva_pick.control import tip
from eva_pick.dataset import load
from eva_pick.live import Archive
from eva_pick.monochrome import tray
from eva_pick.plant import HOME
from eva_pick.quota import by_axis
from eva_pick.sketch_scene import example
from eva_pick.tracking import TrackBench

render = pytest.mark.skipif(
  os.getenv("EVA_SIM_RENDER_TESTS") != "1" or not (OUT / "grasp/rank.onnx").is_file(),
  reason="offscreen physics test with learned weights",
)


@pytest.mark.parametrize(
  "args",
  [
    {"method": "track", "mono": True, "disturbance": "bad"},
    {"method": "track", "mono": True},
    {"method": "mono", "mono": True, "disturbance": "late"},
    {"method": "track", "disturbance": "early"},
    {"method": "axis_box", "mono": True, "occlusion": "one"},
    {"method": "axis_carry", "mono": True, "disturbance": "static"},
  ],
)
def test_invalid_task_combinations(args):
  with pytest.raises(ValueError):
    task(example(**args))


def test_split_archive_matches_file_and_ignores_foreign_keys(tmp_path):
  p = tmp_path / "index.html"
  p.write_bytes(b'<html data-takes lang="zh-CN"><head></head></html>')
  folder = tmp_path / "takes"
  folder.mkdir()
  blob = gzip.compress(b"{}", mtime=0)
  (folder / "test_a.js").write_bytes(
    Archive.prefix + base64.b64encode(blob) + b'";\r\n'
  )
  (folder / "ignored.txt").write_text("unused")
  a = Archive(p)
  assert len(a.keys) == 1 and a.get("test_a") == blob
  assert a.get("ignored") is None and a.get("../test_a") is None


def test_box_projection_keeps_angular_bound():
  class Goal:
    def spec(self, t):
      return tip(HOME)

  q = HOME + np.deg2rad([0.9, 1.2, -1.1, -0.4, 0.2, 8.0])
  upd = by_axis(q, Goal(), 1, None)
  assert np.max(abs(upd - q)) == pytest.approx(np.deg2rad(2.5))
  assert np.linalg.norm(tip(upd)[:3, 3] - tip(HOME)[:3, 3]) < np.linalg.norm(
    tip(q)[:3, 3] - tip(HOME)[:3, 3]
  )
  np.testing.assert_array_equal(by_axis(q, Goal(), 7, None), q)


@render
def test_motion_before_and_during_same_physical_prefix():
  pytest.importorskip("onnxruntime")
  c = tray(**example())
  with TrackBench() as lab:
    feed = lab.observe(c)

    def attempt(s, k):
      return lab.run(c, k, feed, True, disturbance=s)

    x = attempt("late", "track")
    y = attempt("late", "track_early")
    assert x["info"]["prefix_sha"] == y["info"]["prefix_sha"]
    assert x["info"]["refresh"] == 3 and y["info"]["refresh"] == 0
    assert x["info"]["success"] and y["info"]["state"] == "bottom_shape"
    assert x["info"]["late_mm"] > 5 and len(x["actions"]) == 16
    np.testing.assert_array_equal(x["monitor"]["command"], y["monitor"]["command"])
    assert attempt("early", "track")["info"]["refresh"] == 2
    assert attempt("static", "track")["info"]["refresh"] == 0


@render
def test_guarded_reorientation_compares_equal_inputs():
  pytest.importorskip("onnxruntime")
  data = load(OUT / "mono/scenes.json")
  q = next(r["request"] for r in data if r["request"]["seed"] == 9723001)
  lab = Lab()
  try:
    info = [
      lab.run({**q, "mono": True, "method": k})["info"]
      for k in ("mono", "axis_box", "axis_carry")
    ]
    assert len({r["feed"] for r in info}) == 1
    assert [r["state"] for r in info] == ["overload", "heading", "ok"]
    assert info[-1]["max_refine"] <= 2.50001 and info[-1]["carry_deg"] > 5
    assert info[-1]["angle_deg"] < 0.5 and info[-1]["placement_mm"] < 1
    assert info[-1]["rating_n"] == info[0]["rating_n"]
  finally:
    lab.close()
