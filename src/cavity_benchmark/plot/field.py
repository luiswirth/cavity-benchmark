import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .common import COMP, COMP_LABEL, align_phase, clip_vmax, decorate, emag, load_slice
from .calibration import fitted_amplitude

PANELS = [("Einc", "i"), ("Escat", "s"), ("Etot", "tot")]

def _re(Ec, mask, theta, fill):
    return np.where(mask, np.real(Ec * np.exp(-1j * theta)), fill)


def real_static(fig, ax, S):
    cl = COMP_LABEL[COMP]
    for a_, (key, sup) in zip(ax, PANELS):
        Ec = align_phase(S[key], S["mask"])[..., COMP]
        v = clip_vmax(np.abs(np.real(Ec)), S["mask"])
        a_.pcolormesh(S["xs"], S["zs"], _re(Ec, S["mask"], 0.0, np.nan),
                      shading="gouraud", cmap="coolwarm", vmin=-v, vmax=v,
                      rasterized=True)
        decorate(a_, S["a"], S["c"], S["src"], rf"$\mathrm{{Re}}\,E_{cl}^{{\mathrm{{{sup}}}}}$")


def std_static(fig, ax, S):
    std = emag(S["Escat_std"])
    v = clip_vmax(std, S["mask"])
    im = ax[0].pcolormesh(S["xs"], S["zs"], np.where(S["mask"], std, np.nan),
                          shading="gouraud", cmap="magma", vmin=0.0, vmax=v,
                          rasterized=True)
    decorate(ax[0], S["a"], S["c"], S["src"], r"$\sigma[\mathbf{E}^{\mathrm{s}}]$")
    fig.colorbar(im, ax=ax[0], fraction=0.046, pad=0.04)


MODES = {"real": (real_static, 3), "std": (std_static, 1)}


def field_amplitude(npz):
    """The fitted amplitude of the run that wrote the field slice npz;
    the geometry is the name of its directory."""
    d = np.load(npz)
    return fitted_amplitude(os.path.basename(os.path.dirname(npz)), int(d["n_spectral"]),
                            int(d["n_boundary"]), float(d["log_noise"]))


def load(npz, fitted):
    """The field slice, with the posterior std scaled by the fitted amplitude if asked.
    The posterior mean does not depend on the amplitude, the std scales by it."""
    S = load_slice(npz)
    if fitted:
        S["Escat_std"] = S["Escat_std"] * field_amplitude(npz)
    return S


def render(npz, mode, out, fitted=False):
    """One static field figure."""
    static_fn, ncols = MODES[mode]
    S = load(npz, fitted)
    fig, ax = plt.subplots(1, ncols, figsize=(5.0 * ncols, 6.2), squeeze=False)
    static_fn(fig, ax[0], S)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"wrote {out}")
