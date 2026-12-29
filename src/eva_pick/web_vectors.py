"""Recalculate public traces to capture the model inputs at each decision.

Only image tensors, camera-derived geometric features, encoders and phase cross
the browser inference boundary. No answers are saved in the input payload.
The references used to check them are part of the original trajectory archive.
"""

import argparse
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from . import CACHE, OUT, PUBLIC, features
from .capture import Lab, b64, pack
from .dataset import fingerprint, load, save
from .live import Archive
from .recheck_gallery import inspect

VECTORS = CACHE / "vectors"


def encode_packet(packet):
  assert set(packet) == {"vision", "geometry", "joints", "phase"}
  return {
    k: dict(
      shape=list(value.shape),
      dtype=str(value.dtype),
      bytes=b64(np.ascontiguousarray(value).tobytes()),
    )
    for k, value in packet.items()
  }


def unpack(blob):
  import base64

  out = {}
  for k, d in blob.items():
    assert d["dtype"] in ("float32", "int64")
    raw = base64.b64decode(d["bytes"], validate=True)
    out[k] = np.frombuffer(raw, dtype=d["dtype"]).reshape(d["shape"])
  return out


def generate(lab, original, model):
  actual = features.decode
  packets = []

  def capture(models, packet):
    assert len(models) == 1 and Path(models[0]).resolve() == model.resolve()
    a = actual(models, packet)
    packets.append(encode_packet(packet))
    return a

  with patch.object(features, "decode", capture):
    r = lab.run(original["request"])
  inspect(original, json.loads(gzip.decompress(pack(r))))
  # Motion monitoring has an additional pre-approach outside the table.
  skip = int(original["info"].get("monitor", 0))
  assert len(packets) == len(original["predictions"]) + skip
  return pack(
    dict(model=original["model"], observations=packets[skip:], prefix=packets[:skip])
  )


def check(clip, model, data):
  raw = json.loads(gzip.decompress(data))
  assert raw["model"] == clip["model"]
  assert len(raw["observations"]) == len(clip["predictions"])
  worst = 0.0
  for (i, trg), p in zip(clip["predictions"], raw["observations"]):
    obs = unpack(p)
    assert int(obs["phase"][0]) == i % 8
    result = features.decode([str(model)], obs)
    np.testing.assert_allclose(result, trg, atol=1e-6, rtol=0)
    worst = max(worst, float(np.max(abs(result - trg))))
  for p in raw["prefix"]:
    sample = features.decode([str(model)], unpack(p))
    np.testing.assert_allclose(
      sample[0, :6], clip["packets"][0]["monitor"]["raw"], rtol=0, atol=1e-6
    )
  return dict(steps=len(raw["observations"]), extra=len(raw["prefix"]), max_abs=worst)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--limit", type=int)
  p.add_argument("--only")
  p.add_argument("--verify", action="store_true")
  args = p.parse_args()
  cv2.setNumThreads(1)
  VECTORS.mkdir(parents=True, exist_ok=True)
  archive = Archive(PUBLIC / "index.html")
  index = load(OUT / "recordings.json")
  checks = index["checks"]
  assert len(checks) == len(archive.keys)
  lab = Lab()
  status = {}
  models = {}
  try:
    for k in archive.keys:
      key = k.decode("ascii")
      row = checks[key]
      if args.only and not key.startswith(args.only):
        continue
      if "chunk_max_abs" not in row:
        continue
      clip = json.loads(gzip.decompress(archive.get(key)))
      model = OUT / "models" / row["model"] / "actor.onnx"
      if row["model"] not in models:
        sha = fingerprint(model)
        assert sha == load(model.parent / "result.json")["deploy_sha"]
        models[row["model"]] = sha
      dst = VECTORS / (key + ".bin")
      try:
        if not dst.exists():
          if args.verify:
            raise FileNotFoundError(dst)
          blob = generate(lab, clip, model)
          result = check(clip, model, blob)
          with dst.open("xb") as f:
            f.write(blob)
        else:
          result = check(clip, model, dst.read_bytes())
        status[key] = dict(**result, sha=fingerprint(dst))
      except Exception:
        print("Failed", key, flush=True)
        raise
      if len(status) % 5 == 0 or len(status) < 4:
        print(len(status), key, flush=True)
      if args.limit and len(status) >= args.limit:
        break
  finally:
    lab.close()
  if not args.only and not args.limit:
    assert len(status) == index["summary"]["with_model"]
    summary = dict(
      cases=len(status),
      steps=sum(v["steps"] for v in status.values()),
      extra=sum(v["extra"] for v in status.values()),
      max_abs=max(v["max_abs"] for v in status.values()),
    )
    save(VECTORS / "index.json", dict(summary=summary, models=models, takes=status))
    print(summary, flush=True)


if __name__ == "__main__":
  main()
