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


def front(pts):
    """Designs not beaten on both net rate and unlocks (upper-left envelope)."""
    out, best = [], -1.0
    for p in sorted(pts, key=lambda p: (p["unlocks_year"], -p["rate"])):
        if p["rate"] > best:
            out.append(p)
            best = p["rate"]
    return out


METH = {  # row key: colour, marker, line, label
    "wang18": ("#56B4E9", "s", "--", r"selection [WA], 1$\times$1"),
    "le26": ("#D55E00", "^", "--", r"full burn [LE], 1$\times$1"),
    "lazzari26": ("#CC79A7", "P", "--", r"one key/round [LA], 1$\times$1"),
    "giest25": ("0.25", "x", ":", r"signatures [GI]$^\dagger$, 1$\times$1"),
    "yuan20": ("#E69F00", "D", "--", r"Rx diversity [YU], 1$\times$2"),
    "kumar25": ("#0072B2", "v", "--", r"CSI MIMO [KU], 2$\times$2"),
    "ours11": ("#009E73", "o", "-", r"KeyTide 1$\times$1"),
    "ours22": ("#00664B", "*", "-", r"KeyTide 2$\times$2"),
}


def compare():
    """Published methods on the same link (E14) and published field trials (E12)."""
    fig, ax = plt.subplots(1, 4, figsize=(7.16, 1.92), layout="constrained")
    e14 = load("e14_methods")
    a = ax[0]
    shape = {"1x1": "o", "1x2": "D", "2x2": "^"}
    pos = {  # label offsets in points
        "wang18": (6, -1),
        "le26": (-4, 5),
        "lazzari26": (-8, 9),
        "giest25": (7, -10),
        "yuan20": (5, -3),
        "kumar25": (5, -3),
        "ours11": (4, 8),
        "ours12": (5, -9),
        "ours22": (5, 2),
    }
    names = {
        "wang18": "[WA]",
        "le26": "[LE]",
        "lazzari26": "[LA]",
        "giest25": r"[GI]$^\dagger$",
        "yuan20": "[YU]",
        "kumar25": "[KU] CSI",
        "ours11": r"KeyTide 1$\times$1",
        "ours12": r"1$\times$2",
        "ours22": r"KeyTide 2$\times$2",
    }
    arr = {"yuan20": "1x2", "ours12": "1x2", "kumar25": "2x2", "ours22": "2x2"}
    a.axvspan(4, 20, color="#009E73", alpha=0.08, lw=0)
    for r in e14["rows"]:
        k = r["name"]
        ours = k.startswith("ours")
        c = "#009E73" if ours else ("0.45" if k == "giest25" else "#D55E00")
        a.plot(
            r["unlocks_year"],
            r["rate"] / 1e3,
            shape[arr.get(k, "1x1")],
            color=c,
            ms=5.2 if ours else 4.2,
            mec="k" if ours else ("0.45" if k == "giest25" else "w"),
            mew=0.4,
            mfc=c if k != "giest25" else "w",
        )
        a.annotate(
            cite(names[k]),
            (r["unlocks_year"], r["rate"] / 1e3),
            xytext=pos[k],
            textcoords="offset points",
            fontsize=5.6,
            color="#00664B" if ours else "0.2",
            va="center",
            ha="left",
        )
    for m, lb in shape.items():
        a.plot([], [], lb, color="0.5", ms=3.6, label=m.replace("x", r"$\times$"))
    a.set(xscale="log", xlim=(4, 5e4), ylim=(0, 125), xlabel="PUF unlocks per year", ylabel="Net key rate (kb/s)")
    a.legend(loc="center right", fontsize=5.4, handletextpad=0.2, borderpad=0.25, labelspacing=0.15)
    a.annotate("", (6, 118), (40, 118), arrowprops=dict(arrowstyle="->", color="#00664B", lw=0.8))
    a.text(42, 118, "better", fontsize=5.6, color="#00664B", va="center")
    tag(a, "(a) Published methods")

    sty = {
        "le26": ("#D55E00", "^--", "full burn [LE]"),
        "two_keys": ("#E69F00", "D--", "two keys/round [LA]"),
        "per_message": ("#56B4E9", "s--", "pad per message"),
        "response": ("#CC79A7", "P--", "one key/round [LA]"),
        "gated": ("#7FCDB4", "o-", "gated, fixed length"),
        "pqc": ("0.25", "x:", r"signatures [GI]$^\dagger$"),
        "keytide": ("#009E73", "o-", "KeyTide"),
    }
    a = ax[1]
    for k, (c, m, lb) in sty.items():
        r = [x for x in e14["sweep"] if x["scheme"] == k and x["unlocks_year"]]
        lw = 1.7 if k == "keytide" else 1.0
        a.semilogy([x["demand"] / 1e3 for x in r], [x["unlocks_year"] for x in r], m, color=c, ms=3.2, lw=lw, label=cite(lb))
    a.axhline(5, color="0.5", lw=0.7, ls="-.")
    a.set(
        ylim=(1e-4, 1e19),
        yticks=[1e-3, 1e1, 1e5, 1e9],
        xlabel=r"Demand $D$ (kb/s)",
        ylabel="PUF unlocks per year",
        xticks=[2, 4, 8, 12, 16],
    )
    a.legend(loc="upper left", fontsize=5.0, labelspacing=0.12, borderpad=0.25, handlelength=1.4)
    tag(a, r"(b) Authentication, 1$\times$1")

    e = load("e12_trials")
    rx = SC.optics * SC.detector
    ours = []
    for r in e14["rows"]:
        if r["name"] in ("ours11", "ours22"):
            nr = 1 if r["name"] == "ours11" else 2
            ours.append(dict(loss=-10 * np.log10(SC.link(nr).eta / rx), y=r["per_pulse"], block=r["tb"]))
    lab_t = {"grande26": ("[GR] 18.9 km", "#0072B2", "s"), "cocchi25": ("[CO] 50, 500 m", "#CC79A7", "D")}
    lab_t["teixeira26"] = ("[TE] fibre", "0.45", "^")
    a = ax[2]
    for n, ls, lb in ((1.164e10, "-", r"bound, $1.2\times10^{10}$"), (1.4e8, "--", r"bound, $1.4\times10^{8}$")):
        r = [x for x in e["bound"] if x["pulses"] == n and x["per_pulse"] > 0]
        a.semilogy([x["loss"] for x in r], [x["per_pulse"] for x in r], ls, color="k", lw=0.9, label=lb)
    for b, f in ((a, lambda x: x["skr"] / x["clock"]), (ax[3], lambda x: x["block"])):
        for k, (lb, c, m) in lab_t.items():
            r = [x for x in e["trials"] if x["key"] == k and f(x) is not None]
            b.semilogy([x["loss"] for x in r], [f(x) for x in r], m, color=c, ms=3.8, label=cite(lb) if r else None)
        g = (lambda x: x["y"]) if b is a else (lambda x: x["block"])
        b.semilogy(
            [x["loss"] for x in e["ours"]], [f(x) for x in e["ours"]], "*", color="#7FCDB4", ms=6, label="fixed length"
        )
        b.semilogy([x["loss"] for x in ours], [g(x) for x in ours], "*", color="#009E73", ms=8, label="KeyTide (sim.)")
        b.set(xlabel="Loss before receiver (dB)", xlim=(0, 30))
    a.set(ylim=(1e-8, 1e-1), ylabel="Key bits per pulse")
    a.legend(loc="lower left", fontsize=5.0, labelspacing=0.15, borderpad=0.25)
    tag(a, "(c) Key yield")
    a = ax[3]
    a.set(ylabel=r"Block time $T_{\rm b}$ (s)", ylim=(0.03, 400))
    sec = a.secondary_yaxis("right", functions=(lambda t: 8 * t, lambda w: w / 8))
    sec.set_ylabel(r"$DT_{\rm b}$ at 8 kb/s (kbit)")
    a.axhspan(0.03, 16.384 / 8, color="#009E73", alpha=0.10, lw=0)
    a.text(0.7, 1.05, "fits 16 kbit", fontsize=5.6, color="#00664B")
    a.legend(loc="upper left", fontsize=5.0, labelspacing=0.15, borderpad=0.25, handletextpad=0.2)
    tag(a, "(d) Block time")
    finish(fig, "compare")


def table():
    """LaTeX body of the benchmark table."""

    def sci(x):
        m, e = f"{x:.1e}".split("e")
        return rf"${m}\times10^{{{int(e)}}}$"

    def num(x, d=1):
        return sci(x) if x >= 1e4 or x < 1e-2 else (f"{x:.0f}" if x >= 100 else f"{x:.{d}f}")

    def heat(u):
        """Cell colour by the decade of the unlock rate: green (few) to orange (many)."""
        k = int(np.clip(np.ceil(np.log10(u / 15) * 1.2) + 1, 1, 6))
        return rf"\cellcolor{{heat{k}}}"

    e14 = load("e14_methods")
    rows = {r["name"]: r for r in e14["rows"]}
    meth = [
        (r"1$\times$1", "wang18", r"Real-time selection \cite{wang18}", "no"),
        (None, "le26", r"Full-burn pool \cite{le26}", "no"),
        (None, "lazzari26", r"One key per round \cite{lazzari26}", "no"),
        (None, "giest25", r"Signatures \cite{giest25}$^\dagger$", "no"),
        (None, "ours11", r"\textbf{KeyTide (this work)}", "no"),
        (r"1$\times$2", "yuan20", r"Receiver diversity \cite{yuan20}", "no"),
        (None, "ours12", r"\textbf{KeyTide (this work)}", "no"),
        (r"2$\times$2", "kumar25", r"CSI-based MIMO \cite{kumar25}", "yes"),
        (None, "ours22", r"\textbf{KeyTide (this work)}", "no"),
    ]
    out, k = [], 0
    for arr, key, label, csi in meth:
        r = rows[key]
        if arr and out:
            out.append(r"\midrule")
        ours = key.startswith("ours")
        color = r"\rowcolor{ourbg}" if ours else (r"\rowcolor{rowbg}" if k % 2 == 0 else "")
        k = 0 if ours else k + 1
        mark = "$^{*}$" if r["rule"] == "reserve" and not ours and key not in ("lazzari26", "giest25") else ""
        tags = "{}/{}".format(*r["auth"])
        b = (lambda t: rf"\textbf{{{t}}}") if ours else (lambda t: t)
        cells = [color + (arr or ""), label + mark, "variable" if r["vl"] else "fixed", tags, csi]
        cells += [f"{r['tb'] * 1e3:.0f}", b(f"{r['rate'] / 1e3:.1f}"), heat(r["unlocks_year"]) + b(num(r["unlocks_year"]))]
        cells += [b(f"{r['pool'] / 1e3:.1f}") if r["pool"] else "--", b(num(r["life"], 2))]
        out.append(" & ".join(cells) + r"\\")
    (RES / "methods_table.tex").write_text("\n".join(out) + "\n")

    abl = {(r["arr"], r["tag"]): r for r in e14["ablation"]}
    names = [
        ("full", r"\textbf{KeyTide}"),
        ("fixed", r"fixed output length"),
        ("ungated", r"tags on every message"),
        ("rate_rule", r"throughput rule"),
        ("signatures", r"signatures for tags$^\dagger$"),
    ]
    out = []
    for i, (t, lb) in enumerate(names):
        cells = [(r"\rowcolor{ourbg}" if t == "full" else (r"\rowcolor{rowbg}" if i % 2 == 0 else "")) + lb]
        for arr in ("siso11", "hop22"):
            r = abl[(arr, t)]
            cells += [f"{r['rate'] / 1e3:.1f}", heat(r["unlocks_year"]) + num(r["unlocks_year"]), f"{r['pool'] / 1e3:.1f}"]
        out.append(" & ".join(cells) + r"\\")
    (RES / "ablation_table.tex").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    import sys

    for f in (outage, exchange, provision, system, sensitivity, pool, analysis, compare, table):
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]:
            f()
