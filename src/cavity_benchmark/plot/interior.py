"""Figures of the interior-measurement reconstruction, from out/interior/ (see `cavity_benchmark.interior`).

Writes out/interior/sweep.{pdf,png}, slice.{pdf,png}, and the medians over the draws
in summary.csv (and summary_half.csv for the lower-half sampling).
"""

import csv
import os

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from ..interior import OUT, R
from .paper import WIDTH, style

COLORS = ("#1b6ca8", "#d1495b", "#3c8d2f")


def save(fig, name):
    for fmt in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{fmt}"), dpi=220)
    plt.close(fig)
    print(f"wrote {OUT}/{name}.pdf")


def summary(d, name="summary"):
    etas, Ms = np.unique(d["eta"]), np.unique(d["M"])
    cols = ["ml_err", "oracle_err", "fixed_err", "ml_ratio", "ml_cover", "ml_z2",
            "ml_sigma_ratio", "fixed_ratio", "fixed_cover"]
    rows = []
    for eta in etas:
        for M in Ms:
            sel = (d["eta"] == eta) & (d["M"] == M)
            rows.append(dict(eta=eta, M=M, **{c: float(np.median(d[c][sel])) for c in cols}))
    with open(os.path.join(OUT, f"{name}.csv"), "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return etas, Ms


def band(ax, M, vals, color, ls="-", label=None, fill=True):
    q = np.percentile(vals, [25, 50, 75], axis=1)
    ax.plot(M, q[1], ls, color=color, marker="o" if ls == "-" else None, label=label)
    if fill:
        ax.fill_between(M, q[0], q[2], color=color, alpha=0.18, lw=0)


def sweep(d):
    etas, Ms = summary(d)
    fig, axs = plt.subplots(1, 3, figsize=(WIDTH, 1.85), constrained_layout=True)
    for eta, c in zip(etas, COLORS):
        per = lambda key: np.array([d[key][(d["eta"] == eta) & (d["M"] == M)] for M in Ms])
        lab = rf"$\eta = {eta:g}$"
        band(axs[0], Ms, per("ml_err"), c, label=lab)
        band(axs[0], Ms, per("fixed_err"), c, "--", fill=False)
        band(axs[0], Ms, per("oracle_err"), c, ":", fill=False)
        band(axs[1], Ms, per("ml_ratio"), c, label=lab)
        band(axs[1], Ms, per("fixed_ratio"), c, "--", fill=False)
        band(axs[2], Ms, per("ml_cover"), c, label=lab)
        band(axs[2], Ms, per("fixed_cover"), c, "--", fill=False)
    axs[1].axhline(1.0, color="k", lw=0.7)
    axs[2].axhline(0.95, color="k", lw=0.7)
    for ax in axs:
        ax.set_xscale("log")
        ax.set_xticks(Ms, [str(M) for M in Ms])
        ax.minorticks_off()
        ax.set_xlabel(r"measurement points $M$")
    axs[0].set_yscale("log")
    axs[1].set_yscale("log")
    axs[1].set_yticks([0.3, 0.5, 1, 2, 3])
    axs[1].yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    axs[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axs[0].set_title("relative error")
    axs[1].set_title("predicted std / actual error")
    axs[2].set_title("coverage of 95% intervals")
    axs[2].set_ylim(0, 1.02)
    handles = [plt.Line2D([], [], color=c, marker="o", label=rf"$\eta = {e:g}$")
               for e, c in zip(etas, COLORS)]
    handles += [plt.Line2D([], [], color="gray", ls=ls, label=lab) for ls, lab in
                (("-", "max. likelihood"), ("--", r"fixed $\sigma^2/s^2 = e^{-29}$"),
                 (":", "oracle ratio"))]
    fig.legend(handles=handles, loc="outside lower center", ncol=6, frameon=False,
               handlelength=1.8, columnspacing=1.0)
    save(fig, "sweep")


def emag(E):
    return np.sqrt(np.sum(np.abs(E) ** 2, axis=-1))


def slices(s):
    xs = s["xs"]
    ext = (xs[0], xs[-1], xs[0], xs[-1])
    truth = s["truth"]
    vmax = np.nanpercentile(emag(truth), 99.5)
    rows = (("uniform", "uniform"), ("half", "lower half"))
    errs = [emag(s[f"{n}_mean"] - truth) for n, _ in rows]
    stds = [np.sqrt(np.sum(s[f"{n}_var"], axis=-1)) for n, _ in rows]
    lo = np.nanpercentile(np.concatenate([e.ravel() for e in errs + stds]), 1)
    hi = np.nanpercentile(np.concatenate([e.ravel() for e in errs + stds]), 99.9)
    lognorm = mcolors.LogNorm(lo, hi)

    fig, axs = plt.subplots(2, 4, figsize=(WIDTH, 2.85), constrained_layout=True)
    for i, (name, label) in enumerate(rows):
        X = s[f"{name}_obs"]
        near = np.abs(X[:, 1]) < 1.0
        err, cov = s[f"{name}_scores"][0], s[f"{name}_scores"][2]
        panels = (
            (emag(truth), dict(vmin=0, vmax=vmax, cmap="magma"), r"$|\mathbf{E}^{\mathrm{s}}|$, exact"),
            (emag(s[f"{name}_mean"]), dict(vmin=0, vmax=vmax, cmap="magma"), "posterior mean"),
            (errs[i], dict(norm=lognorm, cmap="viridis"), "actual error"),
            (stds[i], dict(norm=lognorm, cmap="viridis"), "posterior std"),
        )
        for j, (img, kw, title) in enumerate(panels):
            ax = axs[i, j]
            im = ax.imshow(img, origin="lower", extent=ext, interpolation="nearest", **kw)
            ax.add_patch(plt.Circle((0, 0), R, fill=False, lw=0.8))
            if j >= 1:
                ax.plot(X[near, 0], X[near, 2], ".", color="white", ms=2.2, mec="k", mew=0.3)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(title)
            if j == 0:
                ax.set_ylabel(f"$M = {int(s['m'])}$, {label}\nerror {err:.2f}, coverage {cov:.2f}",
                              fontsize=6.5)
            if i == 1 and j in (1, 3):
                cb = fig.colorbar(im, ax=axs[:, 2:] if j == 3 else axs[:, :2],
                                  location="bottom", shrink=0.8, aspect=30, pad=0.02)
                if j == 3:
                    cb.ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 3)))
                    cb.ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
                    cb.ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    save(fig, "slice")


def main():
    style()
    sweep(np.load(os.path.join(OUT, "results.npz")))
    half = os.path.join(OUT, "results_half.npz")
    if os.path.exists(half):
        summary(np.load(half), "summary_half")
    slices(np.load(os.path.join(OUT, "slice.npz")))


if __name__ == "__main__":
    main()
