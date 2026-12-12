"""One plot style for every figure, so the notebooks and the write-up look consistent."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

FIG_DIR = Path(__file__).resolve().parents[1] / "reports" / "figures"

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
BLUE = "#257de0"        # main color for single-series charts
ORANGE = "#f47230"
AQUA = "#00b894"
GRAY = "#9c9c9c"
RED = "#ec4647"
SEQ_CMAP = "Blues"

# fixed color per building type (same color in every chart)
BUILDING_COLORS = {"monolith": BLUE, "panel": ORANGE, "brick": AQUA, "other": GRAY, "not stated": GRAY}


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": TEXT_2,
        "axes.edgecolor": GRID,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "text.color": TEXT,
        "legend.frameon": False,
    })


def millions(ax, axis="y"):
    """Show tenge axis values as '40M'."""
    fmt = FuncFormatter(lambda v, _: f"{v / 1e6:,.0f}M")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def thousands(ax, axis="y"):
    fmt = FuncFormatter(lambda v, _: f"{v / 1e3:,.0f}k")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def save(fig, name: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", facecolor="white")
