"""Builds every data figure of the paper from results/*.json (no simulation here)."""

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import RES, ROOT, SC, load

OUT = ROOT / "figures"
C = {"1x1": "#000000", "2x1": "#0072B2", "4x1": "#56B4E9", "1x2": "#D55E00", "2x2": "#009E73"}
MK = {"1x1": "o", "2x1": "s", "4x1": "D", "1x2": "^", "2x2": "v"}
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 6.6,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.1,
        "lines.markersize": 3.6,
        "grid.linewidth": 0.35,
        "grid.alpha": 0.5,
        "pdf.fonttype": 42,
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "legend.edgecolor": "0.8",
        "legend.handlelength": 1.6,
        "legend.borderpad": 0.3,
        "legend.labelspacing": 0.25,
    }
)


def name(r):
    return f"{r['nt']}x{r['nr']}"


def lab(n):
    return n.replace("x", r"$\times$")


def tag(ax, s):
    ax.set_title(s, fontsize=8, loc="left", pad=3)
    ax.grid(True)


NAMES = {"LE": "Le 26", "LA": "De Lazzari 26", "GI": "Giestinhas 25", "GR": "López Grande 26", "CO": "Cocchi 25"}
NAMES |= {"TE": "Teixeira 26", "WA": "Wang 18", "YU": "Yuan 20", "KU": "Kumar 25"}


def cite(s):
    """Replace a two-letter tag by a short author-year label.

    When KEYTIDE_REFS (default figures/refs.json) names a JSON map from tags to reference numbers,
    written by the paper build from its .bbl file, the tag becomes the reference number instead.
    """
    f = Path(os.environ.get("KEYTIDE_REFS", OUT / "refs.json"))
    refs = json.loads(f.read_text()) if f.exists() else {}
    for k in NAMES:
        s = s.replace(f"[{k}]", f"[{refs[k]}]" if k in refs else NAMES[k])
    return s


def finish(fig, f):
    fig.savefig(OUT / f"{f}.pdf")
    fig.savefig(OUT / f"{f}.png", dpi=200)
    plt.close(fig)
