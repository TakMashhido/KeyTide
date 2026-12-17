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


def exchange():
    e4 = load("e4_exchange")
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.5), layout="constrained")
    a = ax[0]
    L = np.log(10)
    for n in C:
        r = [x for x in e4["points"] if name(x) == n]
        a.plot(
            [x["E"] / L for x in r], [x["lnT"] / L for x in r], MK[n], color=C[n], mfc="none", ms=2.6, mew=0.6, label=lab(n)
        )
        m = [x for x in r if "lnT_mc" in x]
        a.plot([x["E"] / L for x in m], [x["lnT_mc"] / L for x in m], "x", color="0.4", ms=2.6, mew=0.6)
    a.plot([0, 60], [0, 60], "k-", lw=0.7)
    a.set(xlim=(0, 60), ylim=(0, 60), xlabel=r"$\log_{10}e^{\,\mathcal{E}}$", ylabel=r"$\log_{10}{\rm E}[T/T_{\rm b}]$")
    a.legend(loc="lower right", fontsize=6, handlelength=0.8, handletextpad=0.3, labelspacing=0.25)
    tag(a, "(a) Exchange law")
    a = ax[1]
    for tb, c, m in ((0.02, "#0072B2", "s"), (0.1, "#D55E00", "^"), (0.4, "#009E73", "v")):
        r = [x for x in e4["ceiling"] if x["tau_b"] == tb]
        a.plot(
            [x["nt"] for x in r],
            [x["theta"] for x in r],
            m + "-",
            color=c,
            ms=2.8,
            label=rf"$\tau_{{\rm B}}={tb * 1e3:.0f}$ ms",
        )
        a.axhline(r[0]["cap"], color=c, ls=":", lw=0.8)
    r = [x for x in e4["ceiling"] if x["tau_b"] == 0.02]
    a.plot([x["nt"] for x in r], [x["theta_iid"] for x in r], "k--", lw=0.9, label="no blockage")
    a.set(ylim=(0, 10), xticks=[1, 4, 8, 12, 16], xlabel=r"Apertures $N_{\rm T}$", ylabel=r"Exponent $\theta$")
    a.legend(loc="upper right", bbox_to_anchor=(1, 0.56), fontsize=6)
    tag(a, "(b) Blockage ceiling")
    finish(fig, "exchange")


def provision():
    e5 = load("e5_provision")
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.5), layout="constrained")
    a = ax[0]
    for n in ("1x1", "2x2"):
        for g, ls in ((True, "-"), (False, "--")):
            r = [x for x in e5["pool"] if x["cfg"] == n and x["gated"] == g and x["cap"]]
            a.plot(
                [x["demand"] / 1e3 for x in r],
                [x["cap"] / 1e3 for x in r],
                MK[n] + ls,
                color=C[n],
                ms=3,
                mfc=C[n] if g else "none",
                label=f"{lab(n)} {'gated' if g else 'per-msg.'}",
            )
    a.set(xlabel=r"Demand $D$ (kb/s)", ylabel=r"Pool $C$ (kbit)", xlim=(0, 26), ylim=(0, 118), yticks=[0, 25, 50, 75, 100])
    a.legend(loc="upper left", fontsize=6, labelspacing=0.25)
    tag(a, "(a) Reserve needed")
    a = ax[1]
    for n in ("1x1", "2x1", "1x2", "2x2"):
        r = [x for x in e5["latency"] if x["cfg"] == n and x["ms"]]
        a.plot([x["demand"] / 1e3 for x in r], [x["ms"] for x in r], MK[n] + "-", color=C[n], ms=3, label=lab(n))
    a.set(xlabel=r"Demand $D$ (kb/s)", ylabel=r"Shortest $T_{\rm b}$ (ms)", ylim=(0, 175), xlim=(0, 34))
    a.legend(loc="lower right", ncol=2, fontsize=6)
    tag(a, "(b) Block latency")
    finish(fig, "provision")


def system():
    """Measured PUF quality (e6) next to the ns-3 starvation rate (e7)."""
    chk, pr = load("e7_check"), load("e6_puf")["profile"]
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.5), layout="constrained")
    a = ax[1]
    for n, xy in (("1x1", (4.6, 1.3)), ("2x1", (10.4, 0.05)), ("1x2", (11.2, 0.014))):
        for m, ls in (("gated", "-"), ("per_message", "--")):
            r = [x for x in chk if x["cfg"] == n and x["mode"] == m]
            a.plot([x["demand"] / 1e3 for x in r], [x["chain"] for x in r], ls, color=C[n], lw=0.9)
            r = [x for x in r if x["ns3"] > 0]
            y = np.array([x["ns3"] for x in r])
            se = np.array([x["se"] for x in r])
            err = [np.minimum(se, 0.8 * y), se]  # a bar reaching zero is cut on the log axis
            face = C[n] if m == "gated" else "none"
            a.errorbar([x["demand"] / 1e3 for x in r], y, yerr=err, fmt=MK[n], color=C[n], ms=3.2, capsize=1.5, mfc=face)
        a.text(*xy, lab(n), color=C[n], fontsize=6.5, bbox=dict(fc="w", ec="none", pad=0.6, alpha=0.85))
    a.set(yscale="log", ylim=(1e-2, 2e3), xlim=(3.6, 12.6), xlabel=r"Demand $D$ (kb/s)", ylabel="Unlocks per minute")
    a.plot([], [], "k-", label="gated")
    a.plot([], [], "k--", label="per-message")
    a.legend(loc="upper left", fontsize=6)
    tag(a, "(b) Starvation in ns-3")
    a = ax[0]
    a.plot(np.array(pr["ber"]) * 100, -np.log2(pr["guess"]), "o", color="#0072B2", mfc="none", ms=2.8, mew=0.7)
    a.plot(pr["raw_ber"] * 100, pr["raw_h_min"], "x", color="#D55E00", ms=5, mew=1.2)
    a.annotate("raw cells", (pr["raw_ber"] * 100, pr["raw_h_min"]), (3.3, 0.5), fontsize=6.5)
    a.annotate("after debiasing", (1.9, 0.94), (2.75, 0.84), fontsize=6.5)
    a.set(xlabel="Bit error rate (%)", ylabel="Min-entropy (bit/cell)", ylim=(0.3, 1.03), xlim=(1, 5.2))
    tag(a, "(a) Measured SRAM cells")
    finish(fig, "system")


def sensitivity():
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.5), layout="constrained", sharey=True)
    sty = {
        "throughput 1x1": ("#D55E00", "^--", r"throughput-opt. 1$\times$1"),
        "keytide 1x1": ("#000000", "o-", r"KeyTide 1$\times$1"),
        "keytide 2x1": ("#0072B2", "s-", r"KeyTide 2$\times$1"),
        "keytide 1x2": ("#CC79A7", "D-", r"KeyTide 1$\times$2"),
        "keytide 2x2": ("#009E73", "v-", r"KeyTide 2$\times$2"),
    }
    for a, f in zip(ax, ("e10_cn2", "e10_km"), strict=True):
        for k, (c, m, lb) in sty.items():
            r = [x for x in load(f) if x["rule"] == k and x["unlocks_year"]]
            a.semilogy([x["x"] for x in r], [x["unlocks_year"] for x in r], m, color=c, ms=3, label=lb)
        a.grid(True)
    ax[0].set(
        xscale="log",
        xlabel=r"$C_n^2$ (m$^{-2/3}$)",
        ylabel="PUF unlocks per year",
        ylim=(1, 1e15),
        yticks=[1e1, 1e4, 1e7, 1e10],
    )
    ax[0].legend(loc="upper left", fontsize=5.8, labelspacing=0.25)
    ax[1].set(xlabel="Distance (km)", xticks=[1, 2, 3, 4, 5])
    tag(ax[0], "(a) Turbulence, 3 km")
    tag(ax[1], r"(b) Distance")
    finish(fig, "sensitivity")


def pool():
    """One simulated pool trace under both tag rules."""
    e = load("e13_trace")
    fig, a = plt.subplots(figsize=(3.5, 1.5), layout="constrained")
    t, w = np.array(e["t"]), e["gated"]["working"] / 1e3
    a.axhspan(0, w, color="#009E73", alpha=0.22, lw=0)
    a.axvspan(*e["blocked"], color="0.55", alpha=0.28, lw=0)
    a.text(np.mean(e["blocked"]), 18.1, "beam blocked", fontsize=6.3, ha="center")
    a.axhline(e["cap"] / 1e3, color="k", lw=0.6, ls=":")
    for k, c, lb in (("per_message", "#D55E00", "per-message tags"), ("gated", "#00805E", "count-gated")):
        a.step(t, np.array(e[k]["level"]) / 1e3, where="post", color=c, lw=1.2, label=lb)
    u = e["per_message"]["unlocks"]
    a.plot(u, [0.9] * len(u), "*", color="#D55E00", ms=6.5, mec="w", mew=0.4, label="PUF unlock")
    x = t[np.array(e["turb"], bool)]
    a.plot(x, np.full(len(x), -1.3), "|", color="0.25", ms=5, mew=0.9, label="turbulence outage", clip_on=False)
    a.text(0.3, w / 2, r"working balance $w$", fontsize=6.3, va="center")
    a.text(0.3, e["cap"] / 1e3 + 0.4, r"pool limit $C$", fontsize=6.3)
    a.set(xlim=(0, t[-1]), ylim=(-2.4, 20.5), xlabel="Time (s)", ylabel="Stored key (kbit)", yticks=[0, 5, 10, 15])
    a.legend(loc="lower left", bbox_to_anchor=(0.0, 0.2), fontsize=6)
    a.grid(True)
    finish(fig, "pool")


def analysis():
    """Theorem 4 and Proposition 3 against exact values (E15)."""
    e = load("e15_analysis")
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.5), layout="constrained")
    a = ax[0]
    for d, c, m in (("1x1", "#000000", "o"), ("2x2", "#009E73", "v")):
        r = [x for x in e["credit"] if x["design"] == d]
        f = [x["ell"] / 1e3 for x in r]
        a.plot(f, [x["fixed"] / 1e3 for x in r], m + "-", color=c, ms=2.8, lw=0.9, label=rf"fixed, {lab(d)}")
        a.plot(f, [x["bound"] / 1e3 for x in r], "--", color=c, lw=0.9)
        a.axhline(r[0]["vl"] / 1e3, color=c, lw=1.4, ls=":")
    a.plot([], [], "k--", lw=0.9, label="Theorem 4")
    a.plot([], [], "k:", lw=1.4, label="variable")
    a.set(xscale="log", xlabel=r"Fixed length $\ell$ (kbit)", ylabel="Key per block (kbit)", ylim=(0, 17.5))
    a.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
    a.legend(loc="upper left", fontsize=5.3, labelspacing=0.12, borderpad=0.25, handlelength=1.5)
    tag(a, "(a) Credit")
    a = ax[1]
    for k, c, m, lb in (
        ("per_message", "#D55E00", "^", "per message"),
        ("gated", "#000000", "o", "gated"),
        ("gated_vl", "#009E73", "s", "gated, variable"),
    ):
        r = [x for x in e["floor"] if x["case"] == k]
        cap = [x["cap"] / 1e3 for x in r]
        a.semilogy(cap, [x["exact"] for x in r], m, color=c, ms=2.8, mfc="none", mew=0.7, label=lb)
        if k != "gated_vl":  # same failure debit as fixed-length gating, hence the same floor
            a.semilogy(cap, [x["floor"] for x in r], "-", color=c, lw=0.8)
    a.plot([], [], "k-", lw=0.8, label="Prop. 3")
    a.axhline(5, color="0.5", lw=0.6, ls="-.")
    a.set(xlabel=r"Pool $C$ (kbit)", ylabel="PUF unlocks per year", ylim=(1e-4, 3e3))
    a.legend(loc="lower left", fontsize=5.3, labelspacing=0.12, borderpad=0.25, handlelength=1.2)
    tag(a, "(b) Blockage floor")
    finish(fig, "analysis")
