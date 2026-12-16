"""The Gaussian process over the whole (N_s, N_b) grid at every noise level.

Reads out/epgp/sweep/{geometry}/sweep.npz; failed factorizations are nan.
"""

import os

import numpy as np
from cavity_maxwellgp import load_config

from ..benchmark import config_path, reference_operator

def sweep_rows(geometry):
    """One dict per (n_boundary, n_spectral, log_noise): err, recip, unc, cond."""
    d = dict(np.load(os.path.join("out", "epgp", "sweep", geometry, "sweep.npz")))
    k, _, pts, e1, e2 = load_config(config_path(geometry))
    T_ref = reference_operator(geometry, k, pts, e1, e2)
    nref = np.linalg.norm(T_ref)
    rows = []
    for a, nb in enumerate(d["n_boundary"]):
        for b, ns in enumerate(d["n_spectral"]):
            lmin, lmax = max(d["gram_eig"][a, b, 0], 0.0), d["gram_eig"][a, b, 1]
            w0 = float(d["prior_precision"][b])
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
