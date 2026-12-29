"""Offline experiments using the project's SolidWorks EVA assembly. No hardware I/O."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CAD = ROOT / "src" / "frontend" / "public" / "urdf" / "ROBOARM.STEP.SLDASM"
OUT = ROOT / "experiments" / "twin"
NAMES = ("base_link",) + tuple(f"Link{i}" for i in range(1, 7))
