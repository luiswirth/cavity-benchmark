"""Figures for the MaxwellGP paper, as PDF, from the stored benchmark data.

Reruns nothing: reads the solver outputs under out/ and the analytic sphere
operator, and writes into out/figs/paper/.
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .noise import noise_runs
from ..benchmark import config_path, reference_operator
from ..results.uq import entry_std
from cavity_maxwellgp import load_config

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


def noise_sweep(geometry):
    k, _, pts, e1, e2 = load_config(config_path(geometry))
    T_ref = reference_operator(geometry, k, pts, e1, e2)
    nref = np.linalg.norm(T_ref)
    M = T_ref.shape[0]
    sig, err, unc = [], [], []
    for ln, T, S in noise_runs(geometry):
        sig.append(np.exp(ln / 2))
        err.append(np.linalg.norm(T - T_ref) / nref)
        unc.append(np.sqrt(M * np.sum(entry_std(S) ** 2)) / nref)
    return np.array(sig), np.array(err), np.array(unc)


def noise_cond(geometry):
    base = os.path.join("out", "epgp", "noise", geometry)
    out = []
    for d in os.listdir(base):
        with open(os.path.join(base, d, "manifest.csv")) as f:
            cond = float(f.read().strip().split(",")[-1])
        out.append((np.exp(float(d[2:]) / 2), cond))
    return np.array(sorted(out)).T


def fig_regularization():
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.95), layout="constrained")
    sig, err, unc = noise_sweep("sphere")
    for s, e, u in zip(sig, err, unc):
        print(f"sphere sigma_n={s:.3e} err={e:.3e} unc={u:.3e}")
    ax[0].loglog(sig, err, "o-", label="error")
    ax[0].loglog(sig, unc, "s--", label="uncertainty")
    ax[0].set_xlabel(r"$\sigma_{\mathrm{n}}$")
    ax[0].set_title("(a) sphere, error and uncertainty")
    ax[0].legend(frameon=False)
    for g, mk in (("sphere", "o-"), ("ellipse", "s--")):
        s, c = noise_cond(g)
        for a, b in zip(s, c):
            print(f"{g} sigma_n={a:.3e} cond={b:.3e}")
        ax[1].loglog(s, c, mk, label={"sphere": "sphere", "ellipse": "ellipsoid"}[g])
    ax[1].set_xlabel(r"$\sigma_{\mathrm{n}}$")
    ax[1].set_title(r"(b) $\mathrm{cond}(\mathbf{A})$")
    ax[1].legend(frameon=False)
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


def pareto_panel(ax, geometry, col):
    bem, gp = grid(geometry, "bem"), grid(geometry, "epgp")
    for rows, c, lab in ((bem, "C0", "BEM"), (gp, "C3", "MaxwellGP")):
        rows = [r for r in rows if float(r["secs"]) > 0]
        ax.scatter([float(r["secs"]) for r in rows], [float(r[col]) for r in rows],
                   s=6, color=c, alpha=0.35, lw=0)
        xs, ys = pareto_front(rows, col)
        ax.loglog(xs, ys, "-", color=c, label=lab)
    ax.set_xlabel("wall time [s]")


def fig_pareto():
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.2), layout="constrained")
    pareto_panel(ax[0], "sphere", "err")
    ax[0].set_ylabel(r"$e_{\mathrm{ref}}$")
    ax[0].set_title("(a) sphere, reference error")
    pareto_panel(ax[1], "ellipse", "recip")
    ax[1].set_ylabel(r"$e_{\mathrm{rec}}$")
    ax[1].set_title("(b) ellipsoid, reciprocity error")
    ax[1].legend(frameon=False)
    save(fig, "pareto")


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    style()
    fig_sphere_gp()
    fig_bem_sphere()
    fig_ellipse_gp()
    fig_regularization()
    fig_pareto()


if __name__ == "__main__":
    main()
