"""Build local image crops without the demonstrator's contact channel."""

import cv2
import numpy as np

from . import HERE
from .dataset import DATA, blocks, fingerprint, raw_save, save
from .grip import NET_DIR, crop, project
from .vision import OFF, ROT, observe


def prepare(split):
  labels = []
  mono = DATA / split
  for n, (_, k, g) in enumerate(blocks(split)):
    with np.load(mono / "samples" / (k + ".npz"), allow_pickle=False) as src:
      keys = src["seed"]
      fields = src["fields"][:, 0, :]
    v = []
    with np.load(mono / "camera" / (k + ".npz"), allow_pickle=False) as cameras:
      for key, f in zip(keys, fields):
        # Reconstruct only the measured top plane. No teacher hint image.
        obs = observe(cameras[f"rgb_{key}"], cameras[f"depth_{key}"])
        image, margin = crop(obs, True)
        j = np.flatnonzero((OFF == f[4:6]).all(1) & (ROT == f[6]))
        if len(j) != 1:
          raise ValueError("Unknown teacher label")
        valid = project(obs)[2]
        assert valid[j[0]]
        v.append(
          dict(
            seed=key,
            top=image,
            gap=margin.astype("f2"),
            choice=j[0],
            safe=np.packbits(valid),
          )
        )
    p = NET_DIR / split / (k + ".npz")
    raw_save(p, {name: np.stack([item[name] for item in v]) for name in v[0]})
    labels.append(dict(archive=p.name, rows=len(v), sha=fingerprint(p)))
    if (n + 1) % 10 == 0:
      print(split, n + 1, flush=True)
  return labels


def items(split):
  values = []
  from .dataset import load

  for row in load(NET_DIR / "data.json")[split]:
    p = NET_DIR / split / row["archive"]
    if fingerprint(p) != row["sha"]:
      raise ValueError(p)
    with np.load(p, allow_pickle=False) as f:
      values.append(dict(f))
  out = {k: np.concatenate([v[k] for v in values]) for k in values[0]}
  out["safe"] = np.unpackbits(out["safe"], axis=1, count=len(OFF)).astype(bool)
  return out


def main():
  cv2.setNumThreads(1)
  out = {}
  for k in ("valid", "fit"):
    out[k] = prepare(k)
  out["sources"] = {
    x: fingerprint(HERE / x) for x in ("grip.py", "grip_data.py", "vision.py")
  }
  out["inputs"] = (
    "96 x 96 RGB, silhouette, material mask at 1.5 mm/pixel. No target markers, destination fields or candidate projections in the input."
  )
  save(NET_DIR / "data.json", out)
  print({k: sum(v["rows"] for v in out[k]) for k in ("fit", "valid")}, flush=True)


if __name__ == "__main__":
  main()
