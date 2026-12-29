"""Create and verify a local, portable EVA simulation bundle. No hardware SDK."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from eva_twin import CAD, NAMES, ROOT

from . import HERE, OUT, PUBLIC
from .dataset import fingerprint, load
from .live import Archive

DEST = OUT.parent / "EVA-六轴视觉取放实验包.zip"
LAUNCH = "启动EVA六轴自主取放.cmd"
TAKES = ("small_00", "quarter_21", "ribbon_00")
TWIN = ("__init__", "arm", "assets", "bench", "motion", "part", "scene", "target")


def include(path):
  rel = path.relative_to(OUT)
  segment = rel.parts[0]
  if segment in {"duo", "logs"} or (
    segment == "models" and rel.parts[1] not in {"r1", "r2"}
  ):
    return False
  if path.suffix in (".json", ".csv", ".mp4", ".png"):
    return True
  if path.suffix not in (".onnx", ".npz"):
    return False
  if segment in {"dataset", "pairs"}:
    return rel.parts[1] in ("fit", "valid") and rel.parts[2] == "samples"
  if segment in {"models", "grasp", "optics"}:
    return not ({"rollout", "challenge"} & set(rel.parts))
  if segment == "incline":
    return rel.parts[1] in ("data", "models")
  if segment == "tracking":
    return rel.as_posix() == "tracking/raw/9800000.npz"
  if segment == "mono":
    return rel.as_posix() == "mono/raw/9720000.npz"
  if segment == "sketch":
    return rel.parts[1] == "raw" and path.stem in TAKES
  return rel.as_posix() == "ablation/nominal.npz"


def paths():
  files = [
    ROOT / LAUNCH,
    ROOT / "LICENSE",
    PUBLIC / "index.html",
    CAD / "robot.urdf",
    OUT.parent / "twin" / "mesh_fidelity.json",
  ]
  files += [CAD / "meshes" / (name + ".glb") for name in NAMES]
  files += [
    ROOT / "requirements" / (s + ".txt")
    for s in ("sim", "eva-pick", "eva-pick-training", "eva-pick-tools")
  ]
  files += [HERE.parent / "eva_twin" / (k + ".py") for k in TWIN]
  files += list((HERE.parent / "eva_twin" / "assets").glob("*.npz"))
  files += list(HERE.glob("*.py"))
  if (HERE / "README.md").is_file():
    files.append(HERE / "README.md")
  # The hosted edition keeps the same checked clips in separate JS files.
  if PUBLIC.name == "pick":
    files += list((PUBLIC / "takes").glob("*.js"))
    files += list((PUBLIC.parent / "media").glob("*.mp4"))
  files += [p for p in (HERE / "web").iterdir() if p.suffix in (".js", ".css", ".html")]
  files += list((ROOT / "tests").glob("test_eva_pick*.py"))
  files += [p for p in OUT.rglob("*") if p.is_file() and include(p)]
  for key in ("package.json", "package-lock.json"):
    files.append(ROOT / "src" / "frontend" / key)
  assert all(
    p.is_file() and p.resolve().is_relative_to(ROOT.resolve()) and not p.is_symlink()
    for p in files
  )
  return sorted(set(files))


def contents(files):
  return dict(
    use="Single EVA arm, MuJoCo simulation only. Keep this folder structure after extraction.",
    start={
      "offline": (PUBLIC / "index.html").relative_to(ROOT).as_posix(),
      "windows": LAUNCH,
      "python": "Python 3.10. Use an isolated .venv under the extracted root. No camera, controller, GPU, account or public service needed for simulation.",
      "inference": "requirements/eva-pick.txt",
      "training": "requirements/eva-pick-training.txt",
      "tests": "requirements/eva-pick-tools.txt",
      "environment": "Set PYTHONPATH to the src directory in this package. Use the local Python environment.",
    },
    commands={
      "simulate": "python -B -m eva_pick.live",
      "validate_package": "python -B -m eva_pick.package --local",
      "closed_loop": "python -B -m eva_pick.portable",
      "verify_recorded_policy": "python -B -m eva_pick.reproduce --one small_00",
      "train_mixed_example": "python -B -m eva_pick.refit --device cpu --models act_fk --seeds 31 --tag newrun --epochs 80 --batch 224",
      "train_single_example": "python -B -m eva_pick.fit --device cpu --models act_fk --seeds 31 --tag newsingle --epochs 80 --batch 224",
      "statistics": "python -B -m eva_pick.study",
      "web_build": "Use npm ci in src/frontend, then python -B -m eva_pick.export at project root. The pre-built local page needs no npm.",
    },
    raw_subsets=dict(sketch=list(TAKES), mono=["9720000"], tracking=["9800000"]),
    scope="Source code, CAD and controller assets, frozen weights, full policy training/validation sample tensors, all summary and per-episode tables, selected RGB-D/encoder archives, offline browser gallery and movies. Full raw cameras and physics logs, the original inspection project, local virtual environment, user retraining runs, caches and node_modules remain outside the portable bundle. Use the full workspace for eva_pick.audit --scope all.",
    sha256={f.relative_to(ROOT).as_posix(): fingerprint(f) for f in files},
  )


def verify_zip(path):
  with ZipFile(path) as z:
    doc = json.loads(z.read("CONTENTS.json"))
    names = z.namelist()
    assert len(set(names)) == len(names) == len(doc["sha256"]) + 1
    assert set(names) == set(doc["sha256"]) | {"CONTENTS.json"}
    assert z.testzip() is None
    for k, sha in doc["sha256"].items():
      assert not Path(k).is_absolute() and ".." not in Path(k).parts
      h = hashlib.sha256()
      with z.open(k, "r") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
          h.update(buf)
      if h.hexdigest() != sha:
        raise ValueError("File mismatch: " + k)
  print(len(names), "members checked", path.stat().st_size, "bytes", flush=True)


def local():
  doc = load(ROOT / "CONTENTS.json")
  for k, h in doc["sha256"].items():
    p = ROOT / k
    if not p.resolve().is_relative_to(ROOT.resolve()) or fingerprint(p) != h:
      raise ValueError("File mismatch: " + k)
  print(len(doc["sha256"]), "content hashes match", flush=True)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--local", action="store_true")
  p.add_argument("--verify", action="store_true")
  p.add_argument("--list", action="store_true")
  a = p.parse_args()
  if a.local:
    local()
    return
  if a.verify:
    verify_zip(DEST)
    return
  files = paths()
  if a.list:
    print(len(files), sum(f.stat().st_size for f in files), "bytes")
    return
  if DEST.exists():
    raise FileExistsError(DEST)
  final = load(OUT / "recordings.json")["summary"]
  replay = load(OUT / "sketch" / "replay.json")["summary"]
  ui = load(OUT / "browser.json")
  assert (
    len(ui["variants"]) == len(Archive(PUBLIC / "index.html").keys) == final["count"]
  )
  assert replay["episodes"] == load(OUT / "metrics.json")["attempts"]["sketch"]
  assert replay["max_raw"] < 2e-5 and replay["max_sent"] < 2e-5
  from .pages import MEDIA

  for key, media in MEDIA.items():
    assert OUT / media in files or PUBLIC.parent / "media" / (key + ".mp4") in files
  for group, ids in {
    "sketch": TAKES,
    "mono": ["9720000"],
    "tracking": ["9800000"],
  }.items():
    for stem in ids:
      assert OUT / group / "raw" / (stem + ".npz") in files
  meta = contents(files)
  target = DEST.with_suffix(".partial")
  with ZipFile(target, "x", compression=ZIP_DEFLATED, compresslevel=5) as z:
    z.writestr("CONTENTS.json", json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    for f in files:
      stored = f.suffix in (".mp4", ".png", ".npz")
      z.write(
        f,
        f.relative_to(ROOT).as_posix(),
        compress_type=ZIP_STORED if stored else ZIP_DEFLATED,
      )
  verify_zip(target)
  target.rename(DEST)
  print(DEST, flush=True)


if __name__ == "__main__":
  main()
