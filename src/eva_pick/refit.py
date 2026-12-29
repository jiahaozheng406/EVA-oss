"""Reproducible retraining for table + unmarked dual-object scenarios."""

import argparse

from . import HERE
from .dataset import fingerprint
from .features import ACTORS
from .fit import configure, fit
from .pair_data import ROOT, combine


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument(
    "--models",
    nargs="+",
    choices=["bc", "act", "act_fk"],
    default=["act_fk", "bc", "act"],
  )
  p.add_argument("--seeds", type=int, nargs="+", default=[31])
  p.add_argument("--tag", default="r2")
  p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
  p.add_argument("--epochs", type=int, default=80)
  p.add_argument("--batch", type=int, default=224)
  p.add_argument("--lr", type=float, default=0.0016)
  args = p.parse_args()
  if (
    not args.tag.isalnum()
    or args.tag == "r1"
    or not 1 <= args.epochs <= 200
    or not 16 <= args.batch <= 512
  ):
    p.error("Invalid profile")
  args.smoke = False
  args.collection = "single+duo"
  args.mixed_sources = {
    s: fingerprint(ROOT / s)
    for s in ("collection.json", "fit/manifest.json", "valid/manifest.json")
  }
  args.mixed_sources.update(
    {s: fingerprint(HERE / s) for s in ("pair_data.py", "refit.py")}
  )
  for n in args.seeds:
    for m in args.models:
      path = ACTORS / args.tag / f"{m}_{n}"
      if path.exists():
        raise FileExistsError(path)
  configure(args.device)
  tr = combine("fit")
  va = combine("valid")
  print("mixed", len(tr["seed"]), len(va["seed"]), flush=True)
  for n in args.seeds:
    for m in args.models:
      fit(args, m, n, tr, va)


if __name__ == "__main__":
  main()
