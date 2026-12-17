"""The figure of the field reconstruction: actual error and posterior std on the plane y = 0,
from out/interior/slice.npz (see `cavity_benchmark.interior`)."""

import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from ..interior import OUT, R
from .paper import WIDTH, style


def main():
    style()
    s = np.load(os.path.join(OUT, "slice.npz"))
    xs, X = s["xs"], s["obs"]
    near = np.abs(X[:, 1]) < 1.0
    both = np.concatenate([s["err"].ravel(), s["std"].ravel()])
    norm = mcolors.LogNorm(*np.nanpercentile(both, [1, 99.9]))

    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 2.0), constrained_layout=True)
    for ax, key, title in zip(axs, ("err", "std"), ("actual error", "posterior std")):
        im = ax.imshow(s[key], origin="lower", extent=(xs[0], xs[-1], xs[0], xs[-1]),
                       norm=norm, cmap="viridis", interpolation="nearest")
        ax.add_patch(plt.Circle((0, 0), R, fill=False, lw=0.8))
        ax.plot([-R, R], [0, 0], "--", color="w", lw=0.6)
        ax.plot(X[near, 0], X[near, 2], ".", color="w", ms=2.5, mec="k", mew=0.3)
        ax.set_xlim(-1.02 * R, 1.02 * R)
        ax.set_ylim(-1.02 * R, 1.02 * R)
        ax.set_title(title)
        ax.set_axis_off()
    fig.colorbar(im, ax=axs, shrink=0.85, aspect=20)
    for fmt in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"slice.{fmt}"), dpi=220)
    print(f"wrote {OUT}/slice.pdf")


if __name__ == "__main__":
    main()
