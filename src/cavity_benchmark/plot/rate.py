"""Rate of the EPGP convergence in N_s, before the floor.

Fits log err = a - c N_s^beta on the descent, with beta free and with beta = 1
(exponential) and beta = 1/2 (root-exponential), at each N_b, and plots the
error against sqrt(N_s), where root-exponential convergence is a straight line.
The descent is the points below `--top` and above `--above` times the floor,
the smallest error at that N_b.
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

from .common import FIGS, setup_style

COLS = {"sphere": ("err",), "ellipse": ("recip", "err")}


def read(geometry):
    with open(os.path.join("out", "epgp", "grid", geometry, "results.csv")) as f:
        return list(csv.DictReader(f))


def descent(rows, nb, col, top, above):
    rs = sorted((r for r in rows if int(r["n_boundary"]) == nb), key=lambda r: int(r["n_spectral"]))
    ns = np.array([int(r["n_spectral"]) for r in rs], float)
    e = np.array([float(r[col]) for r in rs])
    floor = np.nanmin(e)
    # from the last point above `top` on, down to the first point within `above` x floor
    start = np.nonzero(e >= top)[0]
    i0 = start[-1] + 1 if len(start) else 0
    stop = np.nonzero((e <= above * floor) & (np.arange(len(e)) >= i0))[0]
    i1 = stop[0] if len(stop) else len(e)
    return ns[i0:i1], e[i0:i1], floor


def fit(ns, e):
    """Least squares in log err for beta free, 1 and 1/2: (a, c, beta, rms residual in decades)."""
    y = np.log(e)
    out = {}
    for name, beta in (("exp", 1.0), ("rootexp", 0.5)):
        X = np.stack([np.ones_like(ns), -ns**beta], axis=1)
        (a, c), *_ = np.linalg.lstsq(X, y, rcond=None)
        out[name] = (a, c, beta, np.sqrt(np.mean((X @ [a, c] - y) ** 2)) / np.log(10))
    f = lambda n, a, c, b: a - c * n**b
    try:
        (a, c, b), _ = curve_fit(f, ns, y, p0=(0.0, out["rootexp"][1], 0.5), maxfev=20000)
        out["free"] = (a, c, b, np.sqrt(np.mean((f(ns, a, c, b) - y) ** 2)) / np.log(10))
    except RuntimeError:
        out["free"] = (np.nan,) * 4
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--top", type=float, default=0.3)
    ap.add_argument("--above", type=float, default=10.0)
    ap.add_argument("--out", default=os.path.join(FIGS, "rate.svg"))
    args = ap.parse_args()

    setup_style()
    panels = [(g, c) for g in ("sphere", "ellipse") for c in COLS[g]]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.0 * len(panels), 4.2), squeeze=False)
    table = os.path.splitext(args.out)[0] + ".csv"
    with open(table, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["geometry", "error", "n_boundary", "model", "n_min", "n_max", "points",
                    "a", "c", "beta", "rms_decades"])
        for ax, (g, col) in zip(axes[0], panels):
            rows = read(g)
            nbs = sorted({int(r["n_boundary"]) for r in rows})
            cmap = plt.get_cmap("viridis")
            for i, nb in enumerate(nbs):
                ns, e, _ = descent(rows, nb, col, args.top, args.above)
                if len(ns) < 4:
                    continue
                fits = fit(ns, e)
                for name, (a, c, b, rms) in fits.items():
                    w.writerow([g, col, nb, name, int(ns[0]), int(ns[-1]), len(ns),
                                f"{a:.6e}", f"{c:.6e}", f"{b:.6e}", f"{rms:.6e}"])
                    print(f"{g} {col} nb={nb} {name:8s} N_s {int(ns[0])}..{int(ns[-1])} ({len(ns)} pts)"
                          f" c={c:.4g} beta={b:.3f} rms={rms:.3f} decades")
                color = cmap(i / max(len(nbs) - 1, 1))
                ax.semilogy(np.sqrt(ns), e, "o", color=color, label=fr"$N_b = {nb}$")
                a, c, b, _ = fits["rootexp"]
                ax.semilogy(np.sqrt(ns), np.exp(a - c * ns**b), "-", color=color, lw=0.8)
            ax.set_xlabel(r"$\sqrt{N_s}$")
            ax.set_title(f"{g}, {col}")
        axes[0][0].set_ylabel("error")
        axes[0][0].legend()
    fig.savefig(args.out)
    plt.close(fig)
    print(f"wrote {args.out} and {table}")


if __name__ == "__main__":
    main()
