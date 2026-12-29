"""The reduced distribution has a narrow, explicit verification boundary."""

import hashlib
from collections import Counter

import pytest

from eva_pick import HERE, audit, package
from eva_pick.dataset import fingerprint


def test_exact_metadata_versions_only(tmp_path):
  for name, (old, new, reason) in audit.EDITS.items():
    path = HERE / name
    expected = fingerprint(path)
    assert expected in {old, new}
    counts = Counter()
    audit.check_source(path, old, counts)
    assert counts[reason] == int(expected == new)
    altered = tmp_path / name
    altered.write_bytes(path.read_bytes() + b"\n# change\n")
    with pytest.raises(ValueError):
      audit.check_source(altered, old, counts)
    with pytest.raises(ValueError):
      audit.check_source(path, "0" * 64, counts)
  start = (HERE / "__init__.py").read_bytes().split(b"STATIC = ", 1)[0]
  original = start + b'PUBLIC = ROOT / "src" / "frontend" / "public" / "eva-pick"\n'
  assert hashlib.sha256(original).hexdigest() == audit.EDITS["__init__.py"][0]


def test_omissions_require_distribution_policy(tmp_path, monkeypatch):
  monkeypatch.setattr(package, "OUT", tmp_path)
  counts = Counter()
  folder = tmp_path / "sketch"
  record = folder / "records/example.csv"
  record.parent.mkdir(parents=True)
  record.write_bytes(b"seed,ok\n1,0\n")
  omitted = {"raw/not_shipped.npz": "0" * 64}
  manifest = {**omitted, "records/example.csv": fingerprint(record)}
  audit.check_files(folder, manifest, counts)
  assert counts == {"verified entries": 1, "raw archives outside this edition": 1}
  with pytest.raises(FileNotFoundError):
    audit.check_files(folder, manifest)
  for k in ("records/other.csv", "raw/small_00.npz"):
    with pytest.raises(FileNotFoundError):
      audit.check_files(folder, {k: "0" * 64}, counts)
  with pytest.raises(ValueError):
    audit.check_files(folder, {"../other.npz": "0" * 64}, counts)
  with pytest.raises(ValueError):
    audit.check_files(folder, {"records/example.csv": "0" * 64}, counts)
  file = folder / "raw/not_shipped.npz"
  file.parent.mkdir()
  file.write_bytes(b"changed")
  with pytest.raises(ValueError):
    audit.check_files(folder, omitted, counts)
