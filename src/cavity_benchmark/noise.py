"""The noise level that maximizes the marginal likelihood of the boundary data on the sphere.

The scale s is fitted along with it, in closed form at each ratio sigma^2 / s^2,
so the likelihood depends on the ratio alone. Prints log(sigma^2 / s^2) at the optimum
for each N_s, for the numbers in the supplement.
"""

import jax
import numpy as np
from cavity_maxwellgp import load_config
from cavity_maxwellgp.operators import (boundary_collocation, boundary_data, boundary_features,
                                        dipoles, quadrature_prior)

from .benchmark import config_path

jax.config.update("jax_enable_x64", True)

NB, NS = 8192, (64, 128, 192, 256, 384)


def main():
    k, semiaxes, points, e1, e2 = load_config(config_path("sphere"))
    x, normals = boundary_collocation(semiaxes, NB)
    y = np.asarray(boundary_data(semiaxes, k, NB, dipoles(points, e1, e2))).reshape(3 * NB, -1)
    n, transmitters = 2 * NB, y.shape[1]
    log_ratio = np.arange(-45.0, 2.0, 0.25)
    for ns in NS:
        pw, prior = quadrature_prior(ns, k)
        phi = np.asarray(boundary_features(pw, x, normals)).reshape(pw.n_features, -1).conj().T
        # The singular values of Phi W^(1/2) keep small ratios accurate, where the Gram matrix would not.
        u, sv, _ = np.linalg.svd(phi / np.sqrt(np.real(np.diag(np.asarray(prior.precision)))), full_matrices=False)
        c = u.conj().T @ y
        rest, c2 = np.sum(np.abs(y - u @ c) ** 2), np.sum(np.abs(c) ** 2, axis=1)
        nll = [n * transmitters * np.log(np.sum(c2 / (sv**2 + r)) + rest / r)
               + transmitters * (np.sum(np.log(sv**2 + r)) + (n - len(sv)) * np.log(r))
               for r in np.exp(log_ratio)]
        print(f"N_s = {ns}: log(sigma^2 / s^2) = {log_ratio[int(np.argmin(nll))]}", flush=True)


if __name__ == "__main__":
    main()
