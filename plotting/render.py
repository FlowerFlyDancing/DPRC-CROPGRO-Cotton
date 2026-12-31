"""Render the ten statistical figures, including per-panel consistency checks."""

import subprocess
import sys
from pathlib import Path

from plot_settings import DATA, FONT, OUTPUT, PNG

SCRIPTS = {
    "annual": ["Fig4_annual", "Fig5_scatter", "FigS1_boxplot"],
    "seasonal": ["Fig6_seasonal", "FigS2_seasonal"],
    "ablation": ["Fig7_ablation"],
    "root": ["Fig8_root", "FigS3_root"],
    "partitioning": ["Fig9_partitioning", "Fig10_substitution"],
}


def main():
    print(f"Data: {DATA}\nOutput: {OUTPUT}\nFont: {FONT}", flush=True)
    for script, figures in SCRIPTS.items():
        print(f"Rendering {', '.join(figures)}", flush=True)
        # Separate processes prevent style choices leaking into other figures.
        source = Path(__file__).resolve().with_name(script + ".py")
        subprocess.run([sys.executable, "-B", str(source), *sys.argv[1:]], check=True)
        for name in figures:
            for extension in ("pdf", "png") if PNG else ("pdf",):
                product = OUTPUT / f"{name}.{extension}"
                if not product.is_file() or not product.stat().st_size:
                    raise RuntimeError(f"Empty or missing figure: {product}")
    print(f"Verified {sum(map(len, SCRIPTS.values()))} figures.")


if __name__ == "__main__":
    main()
