"""Goal-conditioned manipulation on the original EVA assembly. Simulation only."""

from pathlib import Path

from eva_twin import ROOT

HERE = Path(__file__).resolve().parent
OUT = ROOT / "experiments" / "pick"
CACHE = ROOT / ".cache" / "eva_pick"
STATIC = ROOT / "src" / "frontend" / "public"
PUBLIC = STATIC / "eva-pick"
if (
  not (PUBLIC / "index.html").is_file()
  and (STATIC / "experiments/pick/index.html").is_file()
):
  PUBLIC = STATIC / "experiments/pick"
