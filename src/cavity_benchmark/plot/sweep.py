"""Reference error against the noise level over the whole (N_s, N_b) grid, for both geometries.

Reads out/epgp/sweep/{geometry}/sweep.npz and writes a CSV of every point
(failed factorizations as nan) and a figure of the error against sigma_n at the
largest N_s, one curve per N_b, with the fixed noise level dashed.
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from cavity_maxwellgp import load_config

from ..benchmark import config_path, reference_operator
from .common import FIGS, setup_style

LABEL = {"sphere": "sphere, against analytic", "ellipse": "ellipsoid, against BEM"}


def grid_log_noise(geometry="sphere"):
    """The noise level the grid runs used, from their provenance (column 6)."""
    with open(os.path.join("out", "epgp", "grid", geometry, "provenance.csv")) as f:
        lns = {float(line.split(",")[5]) for line in f if line.strip()}
    assert len(lns) == 1, f"grid runs disagree on the noise: {lns}"
    return lns.pop()


def sweep_rows(geometry):
    """One dict per (n_boundary, n_spectral, log_noise): err, recip, unc, cond."""
    d = np.load(os.path.join("out", "epgp", "sweep", geometry, "sweep.npz"))
    k, _, pts, e1, e2 = load_config(config_path(geometry))
    T_ref = reference_operator(geometry, k, pts, e1, e2)
    nref = np.linalg.norm(T_ref)
    rows = []
    for a, nb in enumerate(d["n_boundary"]):
        for b, ns in enumerate(d["n_spectral"]):
            lmin, lmax = max(d["gram_eig"][a, b, 0], 0.0), d["gram_eig"][a, b, 1]
            w0 = float(d["prior_precision"][b]) + float(d["jitter"])
            for c, ln in enumerate(d["log_noise"]):
                T, std = d["T"][a, b, c], d["std"][a, b, c]
                s2 = np.exp(ln)
                rows.append({
                    "n_spectral": int(ns), "n_boundary": int(nb), "log_noise": float(ln),
                    "err": np.linalg.norm(T - T_ref) / nref,
                    "recip": np.linalg.norm(T - T.T) / np.linalg.norm(T),
                    # Frobenius norm of the matrix of entry standard deviations, relative to R_ref
                    "unc": np.sqrt(len(std) * np.sum(std**2)) / nref,
                    "cond": (w0 + lmax / s2) / (w0 + lmin / s2),
                })
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--geometries", nargs="+", default=["sphere", "ellipse"])
    ap.add_argument("--out", default=os.path.join(FIGS, "sweep.svg"))
    args = ap.parse_args()

    setup_style()
    fig, axes = plt.subplots(1, len(args.geometries), figsize=(6.0 * len(args.geometries), 4.6),
                             sharey=True, squeeze=False)
    os.makedirs(FIGS, exist_ok=True)
    table = os.path.splitext(args.out)[0] + ".csv"
    cols = ["n_spectral", "n_boundary", "log_noise", "err", "recip", "unc", "cond"]
    with open(table, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["geometry"] + cols)
        for ax, geometry in zip(axes[0], args.geometries):
            rows = sweep_rows(geometry)
            for r in rows:
                w.writerow([geometry] + [r[c] if isinstance(r[c], int) else f"{r[c]:.6e}" for c in cols])
            ns = max(r["n_spectral"] for r in rows)
            nbs = sorted({r["n_boundary"] for r in rows})
            cmap = plt.get_cmap("viridis")
            for i, nb in enumerate(nbs):
                rs = sorted((r for r in rows if (r["n_spectral"], r["n_boundary"]) == (ns, nb)
                             and np.isfinite(r["err"])), key=lambda r: r["log_noise"])
                ax.loglog([np.exp(r["log_noise"] / 2) for r in rs], [r["err"] for r in rs], "o-",
                          color=cmap(i / max(len(nbs) - 1, 1)), label=fr"$N_b = {nb}$")
            ax.axvline(np.exp(grid_log_noise() / 2), color="0.5", ls="--", lw=1.2)
            ax.set_xlabel(r"noise level $\sigma_n$")
            ax.set_title(f"{LABEL[geometry]}, $N_s = {ns}$")
        axes[0][0].set_ylabel(r"reference error $\epsilon$")
        axes[0][0].legend()

    fig.savefig(args.out)
    plt.close(fig)
    print(f"wrote {args.out} and {table}")


if __name__ == "__main__":
    main()
