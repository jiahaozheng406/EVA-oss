"""Build the static demonstration from checked captures. No server or devices."""

import argparse
import gzip
import hashlib
import json
import re
import shutil
from pathlib import Path

from . import CACHE, OUT, PUBLIC
from .capture import b64
from .dataset import fingerprint, load
from .live import Archive

MEDIA = {
  "interactive": "EVA-自绘与同色抓取.mp4",
  "comparison": "EVA-六轴联动对照.mp4",
  "tasks": "EVA-六轴视觉取放.mp4",
}


def category(k, r):
  if k.startswith("size"):
    return "尺寸变化"
  if k.startswith("jolt"):
    return "移动目标"
  if k.startswith("slope"):
    return "斜面取放"
  if k.startswith(("shelf", "duo")):
    return "收纳与食品"
  if k.startswith(("sketch", "mono", "kit")):
    return "拼图归位"
  if k.startswith(("color",)):
    return "在手分拣"
  if r.get("gap") is not None or k in (
    "load_trip",
    "axes",
    "load_offset",
    "tight_failure",
    "gap_test",
    "clearance",
  ):
    return "控制对照"
  if r.get("noise", "normal") != "normal" or k.startswith(
    ("dual_fail", "hollow", "mini", "narrow")
  ):
    return "异常与拒抓"
  return "日常取放"


def write(path, raw):
  path.parent.mkdir(parents=True, exist_ok=True)
  if not path.exists() or path.read_bytes() != raw:
    path.write_bytes(raw)


def outjson(path, d):
  write(
    path,
    (
      json.dumps(d, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode("utf8"),
  )


def split(site, *, index=None, vectors=None):
  website = site / "pick"
  index = index or PUBLIC / "index.html"
  source = Archive(index)
  folder = vectors or (
    PUBLIC / "vectors" if source.parts is not None else CACHE / "vectors"
  )
  manifest = load(folder / "index.json")
  audit = load(OUT / "recordings.json")
  overview = load(OUT / "metrics.json")
  assert len(source.keys) == audit["summary"]["count"]
  assert len(manifest["takes"]) == audit["summary"]["with_model"]
  text = source.shell
  found = re.search(
    rb'<script type="application/json" id="payload">([^<]*)</script>', text
  )
  content = json.loads(found[1])
  menu = content["menu"]
  entries = []
  for case in menu:
    key = case["id"]
    takes = []
    for m in case["methods"]:
      label = key + "_" + m
      blob = source.get(label)
      assert (
        hashlib.sha256(blob).hexdigest() == audit["checks"][label]["verified_sha256"]
      )
      path = website / "takes" / (label + ".js")
      write(path, Archive.prefix + b64(blob).encode("ascii") + b'";\n')
      clip = json.loads(gzip.decompress(blob))
      r = clip["info"]
      assert r["method"] == m and clip["request"]["seed"] == case["request"]["seed"]
      takes.append(
        dict(
          method=m,
          state=r["state"],
          model=clip["model"],
          n=r["n"],
          ok=bool(r["success"]),
          s=round(clip["frames"][-1][0], 3),
          error=r["placement_mm"],
          angle=r["angle_deg"],
        )
      )
      if label in manifest["takes"]:
        v = folder / (label + ".bin")
        assert fingerprint(v) == manifest["takes"][label]["sha"]
        write(website / "vectors" / v.name, v.read_bytes())
    entries.append(
      dict(
        id=key,
        title=case["title"],
        category=category(key, case["request"]),
        seed=case["request"]["seed"],
        takes=takes,
      )
    )
  outjson(website / "vectors/index.json", manifest)
  for key, expected in manifest["models"].items():
    p = OUT / "models" / key / "actor.onnx"
    assert fingerprint(p) == expected
    write(website / "models" / (key.replace("/", "-") + ".onnx"), p.read_bytes())
  if not source.parts:
    text = text.replace(b"<html lang=", b"<html data-takes lang=", 1)
  write(website / "index.html", text)
  copy = Archive(website / "index.html")
  assert set(copy.keys) == set(source.keys)
  assert all(
    copy.get(key.decode("ascii")) == source.get(key.decode("ascii"))
    for key in source.keys
  )
  import base64

  db = json.loads(gzip.decompress(base64.b64decode(content["model"])))
  overview_data = dict(
    cases=entries,
    summary=audit["summary"],
    vectors=manifest["summary"],
    approaches=db["labels"],
    states=db["states"],
    groups={k: g["label"] for k, g in overview["groups"].items()},
    unique=overview["unique"],
    attempts=sum(overview["attempts"].values()),
  )
  # A small plain script lets the catalog open from a locally saved copy too.
  data = json.dumps(
    overview_data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
  )
  write(
    site / "catalog.js",
    ("window.evaCatalog=" + data.replace("<", "\\u003c") + ";\n").encode("utf8"),
  )
  for item in (
    "metrics.json",
    "summary.csv",
    "recordings.json",
    "validated_models.json",
    "validated_studies.json",
    "validated_data.json",
  ):
    write(site / "data" / item, (OUT / item).read_bytes())
  for key, name in MEDIA.items():
    clip = OUT / name
    if not clip.is_file():
      clip = PUBLIC.parent / "media" / (key + ".mp4")
    dest = site / "media" / (key + ".mp4")
    dest.parent.mkdir(exist_ok=True, parents=True)
    if not dest.exists() or fingerprint(dest) != fingerprint(clip):
      shutil.copyfile(clip, dest)
  print(
    "Scenes",
    len(menu),
    "recordings",
    len(copy.keys),
    "network inputs",
    len(manifest["takes"]),
    flush=True,
  )


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--output", type=Path, default=CACHE / "public-view" / "experiments")
  p.add_argument("--index", type=Path)
  a = p.parse_args()
  if not a.output.resolve().is_relative_to(Path.cwd().resolve()):
    raise ValueError("Destination must be a workspace subfolder")
  split(a.output, index=a.index)
