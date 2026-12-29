"""Build weakly labelled image tiles from existing fit and validation cameras."""

import cv2
import numpy as np

from . import HERE
from .dataset import DATA, blocks, fingerprint, raw_save, read, save
from .photometry import ROOT, weak_labels


def main():
  cv2.setNumThreads(1)
  counts = {}
  for split, n in (("valid", 3), ("fit", 16)):
    images = []
    classes = []
    ids = []
    rng = np.random.default_rng(475)
    for _, key, _ in blocks(split):
      d = DATA / split
      samples = [
        int(r["seed"])
        for r in read(d / "records" / (key + ".csv"))
        if int(r["success"])
      ][:n]
      with np.load(d / "camera" / (key + ".npz"), allow_pickle=False) as h:
        for seed in samples:
          rgb = h["rgb_" + str(seed)]
          z = h["depth_" + str(seed)]
          seg, mask = weak_labels(rgb, z)
          im = np.concatenate([rgb, mask[..., None].astype("u1") * 255], -1)
          target = np.where(mask, seg, 255).astype("u1")
          for label in (1, 2, 3, 0):
            pool = np.argwhere(mask & (seg == label))
            if not len(pool):
              pool = np.argwhere(mask)
            y, x = np.clip(
              pool[rng.integers(len(pool))] + rng.integers(-6, 7, 2), 16, len(rgb) - 16
            )
            images.append(im[y - 16 : y + 16, x - 16 : x + 16].copy())
            classes.append(target[y - 16 : y + 16, x - 16 : x + 16].copy())
            ids.append(seed)
    path = ROOT / (split + ".npz")
    raw_save(path, dict(x=np.stack(images), y=np.stack(classes), seed=np.array(ids)))
    counts[split] = dict(photos=len(set(ids)), patches=len(ids), sha=fingerprint(path))
    print(split, counts[split], flush=True)
  save(
    ROOT / "tiles.json",
    dict(
      samples=counts,
      code={s: fingerprint(HERE / (s + ".py")) for s in ("optics_data", "photometry")},
      supervision="Pixel pseudo-labels from successful clean teacher observations. No segmentation IDs, no test images.",
    ),
  )


if __name__ == "__main__":
  main()
