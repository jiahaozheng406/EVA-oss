"""Regression replay for the overly deep box contact found during collection.

These selected failures and 12 original control cases cannot be used to
estimate overall success. They exercise two geometries on one arm only.
"""

import cv2

from . import OUT
from .control import Rule
from .dataset import DATA, read, save, table
from .episode import Bench
from .objects import ID, NOVEL, scene


def main():
  cv2.setNumThreads(1)
  cases = [
    scene(int(r["seed"]), r["kind"], float(r["scale"]))
    for r in read(DATA / "fit" / "index.csv")
    if not int(r["success"])
  ]
  probes = cases + [scene(67000 + j, k, 1.0) for j, k in enumerate(ID + NOVEL)]
  out = []
  for support in ("points", "plain"):
    with Bench(support) as b:
      for c in probes:
        a = b.run(c, Rule())
        out.append(
          dict(
            **a["info"],
            support=support,
            depth_mm=b.b.penetration_mm,
            selected=int(c.seed >= 1310000),
          )
        )
    print(
      support,
      sum(x["success"] for x in out if x["support"] == support),
      len(probes),
      flush=True,
    )
  table(OUT / "support" / "trials.csv", out)
  save(
    OUT / "support" / "setup.json",
    dict(
      selection="All rejected fit attempts plus one original development case per positive family. No substitution in the fit set.",
      change="Finite mat, identical top and aperture, only the bottom collision representation changed. Plain means flat boxes including the inscribed base of each cylinder. Points means finite inscribed sole contacts, four per box and six per disk, radius 2.5 mm, lower relief 2 mm. All final evaluation arms use points.",
      exclusion="Selected regression, not independent randomized scenes. All trajectories remain simulation only.",
      probes=len(probes),
      old_failures=len(cases),
    ),
  )


if __name__ == "__main__":
  main()
