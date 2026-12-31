"""Shared paths, styling and command-line options for the figure scripts."""

import argparse
import locale
from pathlib import Path

from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
if not __debug__:
    raise RuntimeError("Run Python without -O to keep the numerical checks enabled.")

parser = argparse.ArgumentParser(
    description="Render the statistical figures from the archived 22-case simulation outputs."
)
parser.add_argument(
    "--data", type=Path, default=ROOT / "data", help="Root of the supporting data package"
)
parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "figures", help="Output folder")
parser.add_argument("--png", action="store_true", help="Also export 600 dpi PNG files")
parser.add_argument(
    "--font",
    choices=["auto", "stix"],
    default="auto",
    help="Use Times New Roman if installed, or use Matplotlib's bundled STIXGeneral",
)
args = parser.parse_args()
DATA = args.data.expanduser().resolve()
OUTPUT = args.out.expanduser().resolve()
if not DATA.is_dir():
    parser.error(f"Data folder does not exist: {DATA}. Supply the data package with --data.")
if DATA == OUTPUT or DATA in OUTPUT.parents:
    parser.error("Select an output directory outside the input data tree.")
CHECKS = OUTPUT / "checks"
CHECKS.mkdir(parents=True, exist_ok=True)
PNG = args.png
FONT = "STIXGeneral"
if args.font == "auto" and any(
    font.name == "Times New Roman" for font in font_manager.fontManager.ttflist
):
    FONT = "Times New Roman"
locale.setlocale(locale.LC_TIME, "C")
