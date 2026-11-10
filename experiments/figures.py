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


def outage():
    e2 = load("e2_outage")
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 1.8), layout="constrained")
    a = ax[0]
    for n in C:
        r = [x for x in e2["curves"] if name(x) == n]
        ms = np.array([x["j"] for x in r]) * SC.tau_c * 1e3
        a.semilogy(ms, [x["theory"] for x in r], color=C[n], label=lab(n))
        a.semilogy(ms, [x["scalar"] for x in r], color=C[n], ls=":", lw=0.8)
        m = [(t, x["mc"]) for t, x in zip(ms, r, strict=True) if x.get("mc")]
        a.semilogy(*zip(*m, strict=True), MK[n], color=C[n], mfc="none", ls="none")
    a.set(ylim=(1e-7, 1.3), xlabel=r"Block duration $T_{\rm b}$ (ms)", ylabel=r"Finite-key outage $P_{\rm out}$")
    a.legend(loc="upper right")
    tag(a, "(a) Diversity order")

    a = ax[1]
    s = {(x["scheme"], x["nt"], x["nr"], x["j"]): x for x in e2["schemes"]}
    rows = [
        ("SISO", ("siso", 1, 1, 6)),
        ("SISO, P-RTS", ("prts", 1, 1, 6)),
        (r"2$\times$1 coherent split", ("split", 2, 1, 6)),
        (r"4$\times$1 coherent split", ("split", 4, 1, 6)),
        (r"2$\times$1 hopping", ("hop", 2, 1, 6)),
        (r"4$\times$1 hopping", ("hop", 4, 1, 6)),
        (r"2$\times$1 select (CSI)", ("select", 2, 1, 6)),
        (r"4$\times$1 select (CSI)", ("select", 4, 1, 6)),
    ]
    for i, (_, k) in enumerate(rows):
        x = s[k]
        hop = k[0] == "hop"
        if x["mc"] > 0:
            e = 1.96 * np.sqrt(x["mc"] / x["n"])
            a.errorbar(x["mc"], i, xerr=e, fmt="s" if hop else "o", color="#0072B2" if hop else "#000000", capsize=1.5)
        else:
            a.plot(3 / x["n"], i, "<", color="#000000")
    a.set_xscale("log")
    a.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=6.6)
    a.invert_yaxis()
    a.set(xlim=(1e-6, 0.5), xlabel=r"$P_{\rm out}$ at $T_{\rm b}=121$ ms")  # noqa: E501
    tag(a, "(b) Transmit schemes")

    a = ax[2]
    p = np.load(RES / "e3_waveoptics.npz")["p"]
    x = p / p.mean(0)
    for col, c, l in (
        (x[:, :1], "#000000", "1 branch"),
        (x[:, [0, 3]], "#D55E00", r"2 Rx, 10 cm"),
        (x[:, [0, 6]], "#0072B2", r"2 Tx, 10 cm"),
    ):
        v = np.sort(col.mean(1))
        a.loglog(v, np.arange(1, len(v) + 1) / len(v), drawstyle="steps-post", color=c, lw=0.9, label=l)
    g = np.geomspace(0.03, 4, 60)
    gg = SC.fading()
    a.loglog(g, [gg.cdf_mean(v, 1) for v in g], "k--", lw=0.9, label="model")
    a.loglog(g, [gg.cdf_mean(v, 2) for v in g], "--", color="0.45", lw=0.9)
    a.set(xlim=(0.04, 4), ylim=(8e-4, 1.3), xlabel=r"Normalised gain $g$", ylabel=r"$\Pr(\bar G\leq g)$")
    a.legend(loc="lower right")
    tag(a, "(c) Split-step wave optics")
    finish(fig, "outage")
