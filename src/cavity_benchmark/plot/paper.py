"""Figures for the MaxwellGP paper, as PDF, from the stored benchmark data.

Reruns nothing: reads the solver outputs under out/ and the analytic sphere
operator, and writes into out/figs/paper/.

The paper's figures are `uv run python -m cavity_benchmark.plot.paper --epgp-timings out/old`:
the accuracy of the fixed-noise rerun, run on lwirth-server, with the wall times of
the thesis runs on Euler, a full 128-core EPYC 7742 node like the BEM's.
The cost of a solve does not depend on the noise level or the weights, so each rerun
point (N_s, N_b) takes the time of the thesis run at the same point.
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from . import field
from .common import setup_style
from .sweep import grid_log_noise, sweep_rows

OUT = os.path.join("out", "figs", "paper")
WIDTH = 5.1  # SIAM text width is 5.125in


def style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "lines.linewidth": 1.1, "lines.markersize": 3,
        "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def grid(name, solver):
    return read(os.path.join("out", solver, "grid", name, "results.csv"))


def timed_grid(name, solver, timings):
    """The grid of solver, with the wall time of each run taken from the run at the
    same (N_s, N_b) under the root timings, or its own with timings None.
    With timings, only the points that have a timed run are kept."""
    rows = grid(name, solver)
    if timings is None:
        return rows
    secs = {(r["n_spectral"], r["n_boundary"]): r["secs"]
            for r in read(os.path.join(timings, solver, "grid", name, "results.csv"))}
    return [dict(r, secs=secs[k]) for r in rows
            if (k := (r["n_spectral"], r["n_boundary"])) in secs]


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f"{name}.pdf"))
    plt.close(fig)
    print(f"wrote {name}.pdf")


def per_nb(ax, rows, col, ylabel):
    nbs = sorted({int(r["n_boundary"]) for r in rows})
    cmap = plt.get_cmap("viridis")
    for i, nb in enumerate(nbs):
        rs = sorted((r for r in rows if int(r["n_boundary"]) == nb),
                    key=lambda r: int(r["n_spectral"]))
        ax.semilogy([int(r["n_spectral"]) for r in rs], [float(r[col]) for r in rs],
                    "o-", color=cmap(i / (len(nbs) - 1)), label=fr"$N_b = {nb}$")
    ax.set_xlabel(r"$N_s$")
    ax.set_ylabel(ylabel)
    ax.set_xticks([0, 256, 512, 768, 1024])


def fig_sphere_gp():
    fig, ax = plt.subplots(figsize=(0.62 * WIDTH, 2.3))
    per_nb(ax, grid("sphere", "epgp"), "err", r"$e_{\mathrm{ref}}$")
    ax.legend(frameon=False, ncol=2)
    save(fig, "sphere-gp-convergence")


def fig_ellipse_gp():
    rows = grid("ellipse", "epgp")
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.2), layout="constrained")
    per_nb(ax[0], rows, "recip", r"$e_{\mathrm{rec}}$")
    per_nb(ax[1], rows, "err", r"$e_{\mathrm{ref}}$ against BEM")
    ax[0].set_title("(a) reciprocity error")
    ax[1].set_title("(b) cross-validation")
    ax[1].legend(frameon=False, ncol=2)
    save(fig, "ellipse-gp-convergence")


def fig_bem_sphere():
    rows = [{k: (float(v) if k in ("err", "recip") else int(v)) for k, v in r.items()
             if k in ("p", "m", "dofs", "err", "recip")} for r in grid("sphere", "bem")]
    cmap = plt.get_cmap("viridis")
    ps = sorted({r["p"] for r in rows})
    ms = sorted({r["m"] for r in rows})
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.2), layout="constrained")
    xs_all, ys_all = [], []
    for i, p in enumerate(ps):
        rs = sorted((r for r in rows if r["p"] == p), key=lambda r: r["m"])
        xs, ys = [r["dofs"] for r in rs], [r["err"] for r in rs]
        xs_all += xs; ys_all += ys
        ax[0].loglog(xs, ys, "o-", color=cmap(i / (len(ps) - 1)), label=fr"$p = {p}$")
    x0, x1, y0 = min(xs_all), max(xs_all), max(ys_all)
    ax[0].loglog([x0, x1], [y0, y0 * (x1 / x0) ** -1.5], "k--", lw=0.8,
                 label=r"$\propto N^{-3/2}$")
    ax[0].set_xlabel(r"degrees of freedom $N$")
    ax[0].set_ylabel(r"$e_{\mathrm{ref}}$")
    ax[0].set_title(r"(a) $h$-refinement")
    ax[0].legend(frameon=False, ncol=2)
    for i, m in enumerate(ms):
        rs = sorted((r for r in rows if r["m"] == m), key=lambda r: r["p"])
        ax[1].semilogy([r["p"] for r in rs], [r["err"] for r in rs], "o-",
                       color=cmap(i / (len(ms) - 1)), label=fr"$m = {m}$")
    ax[1].set_xlabel(r"polynomial degree $p$")
    ax[1].set_ylabel(r"$e_{\mathrm{ref}}$")
    ax[1].set_xticks(ps)
    ax[1].set_title(r"(b) $p$-refinement")
    ax[1].legend(frameon=False)
    save(fig, "sphere-bem-convergence")


def fig_regularization():
    rows = {g: sweep_rows(g) for g in ("sphere", "ellipse")}
    ns = max(r["n_spectral"] for r in rows["sphere"])
    nb_max = max(r["n_boundary"] for r in rows["sphere"])
    sig0 = np.exp(grid_log_noise() / 2)
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.95), layout="constrained")
    nbs = sorted({r["n_boundary"] for r in rows["sphere"]})
    cmap = plt.get_cmap("viridis")
    for i, nb in enumerate(nbs):
        rs = sorted((r for r in rows["sphere"] if (r["n_spectral"], r["n_boundary"]) == (ns, nb)
                     and np.isfinite(r["err"])), key=lambda r: r["log_noise"])
        ax[0].loglog([np.exp(r["log_noise"] / 2) for r in rs], [r["err"] for r in rs], "-",
                     color=cmap(i / (len(nbs) - 1)), label=fr"$N_b = {nb}$")
    ax[0].set_xlabel(r"$\sigma_{\mathrm{n}}$")
    ax[0].set_ylabel(r"$e_{\mathrm{ref}}$")
    ax[0].set_title(fr"(a) sphere, $N_s = {ns}$")
    ax[0].legend(frameon=False, fontsize=5.5, handlelength=1.2)
    for g, mk in (("sphere", "-"), ("ellipse", "--")):
        rs = sorted((r for r in rows[g] if (r["n_spectral"], r["n_boundary"]) == (ns, nb_max)
                     and np.isfinite(r["err"])), key=lambda r: r["log_noise"])
        ax[1].loglog([np.exp(r["log_noise"] / 2) for r in rs], [r["cond"] for r in rs], mk,
                     label={"sphere": "sphere", "ellipse": "ellipsoid"}[g])
    ax[1].set_xlabel(r"$\sigma_{\mathrm{n}}$")
    ax[1].set_title(fr"(b) $\mathrm{{cond}}(\mathbf{{A}})$, $N_b = {nb_max}$")
    ax[1].legend(frameon=False)
    for a in ax[:2]:
        a.axvline(sig0, color="0.5", ls=":", lw=0.8)
    per_nb(ax[2], grid("sphere", "epgp"), "cond", "")
    ax[2].set_title(r"(c) sphere, $\mathrm{cond}(\mathbf{A})$")
    ax[2].set_xticks([0, 512, 1024])
    ax[2].legend(frameon=False, fontsize=5.5, ncol=1, handlelength=1.2)
    save(fig, "regularization")


def pareto_front(rows, col):
    pts = sorted((float(r["secs"]), float(r[col])) for r in rows if float(r["secs"]) > 0)
    front, best = [], np.inf
    for s, e in pts:
        if e < best:
            front.append((s, e)); best = e
    xs, ys = [], []
    for i, (s, e) in enumerate(front):
        if i:
            xs.append(s); ys.append(front[i - 1][1])
        xs.append(s); ys.append(e)
    return xs, ys


def pareto_panel(ax, geometry, col, epgp_timings=None):
    bem, gp = grid(geometry, "bem"), timed_grid(geometry, "epgp", epgp_timings)
    for rows, c, lab in ((bem, "C0", "BEM"), (gp, "C3", "Maxwell Gaussian process")):
        rows = [r for r in rows if float(r["secs"]) > 0]
        ax.scatter([float(r["secs"]) for r in rows], [float(r[col]) for r in rows],
                   s=6, color=c, alpha=0.35, lw=0)
        xs, ys = pareto_front(rows, col)
        ax.loglog(xs, ys, "-", color=c, label=lab)
    ax.set_xlabel("wall time [s]")


def fig_pareto(epgp_timings=None):
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.2), layout="constrained")
    pareto_panel(ax[0], "sphere", "err", epgp_timings)
    ax[0].set_ylabel(r"$e_{\mathrm{ref}}$")
    ax[0].set_title("(a) sphere, reference error")
    pareto_panel(ax[1], "ellipse", "recip", epgp_timings)
    ax[1].set_ylabel(r"$e_{\mathrm{rec}}$")
    ax[1].set_title("(b) ellipsoid, reciprocity error")
    ax[0].legend(frameon=False, loc="upper right", handlelength=1.0)
    save(fig, "pareto")


def fig_fields():
    """The field figures, with the std at the fitted amplitude, as PNG like field.py writes them."""
    os.makedirs(OUT, exist_ok=True)
    with plt.rc_context():
        plt.rcdefaults()  # the field style of field.py, not the line style above
        setup_style()
        for geometry, mode in (("sphere", "real"), ("sphere", "std"), ("ellipse", "std")):
            npz = os.path.join("out", "epgp", "field", geometry, "field.npz")
            field.render(npz, mode, os.path.join(OUT, f"{geometry}-field-{mode}.png"), fitted=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epgp-timings", metavar="ROOT",
                    help="take the MaxwellGP wall times of the Pareto figure from ROOT/epgp/grid "
                         "(default: those of the runs themselves)")
    args = ap.parse_args()
    style()
    fig_sphere_gp()
    fig_bem_sphere()
    fig_ellipse_gp()
    fig_regularization()
    fig_pareto(args.epgp_timings)
    fig_fields()


if __name__ == "__main__":
    main()
