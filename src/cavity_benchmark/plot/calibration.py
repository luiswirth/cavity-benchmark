"""Calibration of the posterior standard deviation, with the prior amplitude fitted.

The prior covariance is scaled by an amplitude s^2, with the ratio of noise to
amplitude held at the fixed regularization sigma^2. Maximizing the marginal
likelihood over s^2 has the closed form s^2 = y^H C^-1 y / (n J), for the n = 2 N_b
tangential data of each of the J transmitters (`quad_tangential` of the sweep).
The posterior mean does not depend on s^2, and the posterior standard deviation
scales by s.

For each run, the error of every entry R_ij against the reference is set
against the predicted standard deviation s * sigma_i of its receiver. For a
calibrated complex Gaussian, |z|^2 = |e_ij|^2 / (s sigma_i)^2 is Exp(1)
distributed: mean 1, and |z| < 1.73 with probability 95%.

Reads out/epgp/calib/{geometry}/r{radius}/sweep.npz, the sweep with the dipoles
on a sphere of that radius, and writes a CSV.
"""

import argparse
import csv
import glob
import os

import numpy as np
from cavity_maxwellgp import load_config

from ..benchmark import GEOMETRIES, config_path, reference_operator
from ..sphere import reaction_operator_sphere
from .common import FIGS

Z95 = np.sqrt(np.log(20.0))


def reference(geometry, radius):
    k, _, pts, e1, e2 = load_config(config_path(geometry))
    if geometry == "sphere":
        return reaction_operator_sphere(k, float(max(GEOMETRIES[geometry])), pts, e1, e2, a=radius)
    assert radius == 1.0, "the BEM reference has the dipoles on the unit sphere only"
    return reference_operator(geometry, k, pts, e1, e2)


def amplitude(d, a, b, c):
    """The fitted amplitude s of run (a, b, c) of a calibration sweep d, in closed form."""
    J = d["T"].shape[-1]
    return float(np.sqrt(d["quad_tangential"][a, b, c] / (2 * int(d["n_boundary"][a]) * J)))


def fitted_amplitude(geometry, n_spectral, n_boundary, log_noise):
    """The fitted amplitude s of the run (n_spectral, n_boundary, log_noise),
    from the calibration sweep with the dipoles on the unit sphere."""
    d = np.load(os.path.join("out", "epgp", "calib", geometry, "r1", "sweep.npz"))
    a = int(np.flatnonzero(d["n_boundary"] == n_boundary)[0])
    b = int(np.flatnonzero(d["n_spectral"] == n_spectral)[0])
    c = int(np.flatnonzero(np.isclose(d["log_noise"], log_noise))[0])
    return amplitude(d, a, b, c)


def rows(geometry):
    out = []
    for path in sorted(glob.glob(os.path.join("out", "epgp", "calib", geometry, "r*", "sweep.npz"))):
        d = dict(np.load(path))
        radius = float(d["radius"])
        T_ref = reference(geometry, radius)
        J = T_ref.shape[1]
        for a, nb in enumerate(d["n_boundary"]):
            for b, ns in enumerate(d["n_spectral"]):
                for c, ln in enumerate(d["log_noise"]):
                    T, std = d["T"][a, b, c], d["std"][a, b, c]
                    if not np.all(np.isfinite(T)):
                        continue
                    amp2 = amplitude(d, a, b, c) ** 2
                    e = T - T_ref
                    z2 = np.abs(e) ** 2 / (amp2 * std[:, None] ** 2)
                    out.append({
                        "radius": radius, "n_spectral": int(ns), "n_boundary": int(nb),
                        "log_noise": float(ln), "amplitude": float(np.sqrt(amp2)),
                        "err": np.linalg.norm(e) / np.linalg.norm(T_ref),
                        "unc": np.sqrt(amp2 * J * np.sum(std**2)) / np.linalg.norm(T_ref),
                        "mean_z2": float(np.mean(z2)),
                        "median_z2": float(np.median(z2)),
                        "coverage95": float(np.mean(np.sqrt(z2) < Z95)),
                    })
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--geometries", nargs="+", default=["sphere", "ellipse"])
    ap.add_argument("--out", default=os.path.join(FIGS, "calibration.csv"))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cols = ["radius", "n_spectral", "n_boundary", "log_noise", "amplitude", "err", "unc",
            "mean_z2", "median_z2", "coverage95"]
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["geometry"] + cols)
        for g in args.geometries:
            for r in rows(g):
                w.writerow([g] + [r[c] if isinstance(r[c], int) else f"{r[c]:.6e}" for c in cols])
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
