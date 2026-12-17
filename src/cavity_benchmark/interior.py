"""Field reconstruction from noisy interior measurements, to test the uncertainty.

The ground truth is the scattered field of one dipole in the PEC sphere (radius 4,
k = 2), exact from its vector spherical harmonic expansion. The data are point values
of E^s at M random points inside, with complex Gaussian noise of eta times the rms
field; the boundary is not used. The amplitude s and the noise level sigma are fitted
by maximum likelihood, and the posterior is scored on random test points against
the exact field.

The measurement points lie either in the whole cavity or only in its lower half z < 0.

For a complex Gaussian error e of variance v, |e|^2 / v ~ Exp(1),
so the 95% interval is |e| < sqrt(ln 20) sqrt(v).
"""

import csv
import os

import jax
import jax.numpy as jnp
import numpy as np
from maxwellgp import Gaussian, PlaneWaves, electric
from scipy.optimize import minimize

from .sphere import scattered_field_sphere

jax.config.update("jax_enable_x64", True)

K, R = 2.0, 4.0
SOURCE, POL = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
N_SPECTRAL, M, ETAS, DRAWS = 512, 100, (0.01, 0.1, 0.3), 30
SLICE_ETA, NGRID = 0.1, 160
Z95 = np.log(20.0)
OUT = os.path.join("out", "interior")


def ball(rng, n, half=False):
    """n uniform points in the cavity, or in its lower half z < 0."""
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    X = R * rng.uniform(size=(n, 1)) ** (1 / 3) * u
    if half:
        X[:, 2] = -np.abs(X[:, 2])
    return X


def truth(X):
    return scattered_field_sphere(K, R, X, SOURCE, POL)


def features(pw, X, batch=2000):
    """The point values of the three components of E at X."""
    return jnp.concatenate([electric(pw.points(jnp.asarray(X[i:i + batch])))
                            for i in range(0, len(X), batch)], axis=1)


def prior(pw, log_s2):
    """Amplitude s: weight s^2 / N_s on each of the 2 N_s features."""
    return Gaussian.prior(jnp.full(pw.n_features, 2.0 * np.exp(log_s2) / pw.n_features))


def reconstruct(pw, X, y):
    """The posterior with s and sigma by maximum likelihood, and the fitted sigma."""
    Phi = features(pw, X)
    lml = prior(pw, 0.0).evidence(Phi, y)  # in (s^2, sigma^2)
    nlml = lambda x: -float(lml(np.exp(x[0]), np.exp(x[1])))  # noqa: E731
    start = min(((a, b) for a in range(-12, 8) for b in range(-24, 2)), key=nlml)
    # Bounded to the start grid: with the likelihood flat in sigma below it, the posterior cannot be factored.
    log_s2, log_n2 = minimize(nlml, start, method="Nelder-Mead", bounds=[(-12, 7), (-24, 1)]).x
    return prior(pw, log_s2).condition(Phi, y, np.exp(log_n2)), np.exp(log_n2 / 2)


def measure(rng, X, sigma):
    E = truth(X)
    return jnp.asarray(E + sigma * (rng.normal(size=E.shape) + 1j * rng.normal(size=E.shape)) / np.sqrt(2))


def scores(mean, var, ref):
    e2 = np.abs(mean - ref) ** 2
    return dict(err=np.sqrt(e2.sum() / np.sum(np.abs(ref) ** 2)),
                ratio=np.sqrt(var.mean() / e2.mean()),
                cover=float(np.mean(e2 < Z95 * var)))


def main():
    os.makedirs(OUT, exist_ok=True)
    pw = PlaneWaves.fibonacci(N_SPECTRAL, K)
    Xt = ball(np.random.default_rng(0), 3000)
    Et = truth(Xt)
    rms = np.sqrt(np.mean(np.abs(Et) ** 2))
    Phi_t = features(pw, Xt)

    # The representation error of the plane waves: a least-squares fit to dense exact data.
    Xd = ball(np.random.default_rng(1), 1500)
    Phi_d = np.asarray(features(pw, Xd)).reshape(pw.n_features, -1)
    c = np.linalg.lstsq(Phi_d.T, truth(Xd).ravel(), rcond=None)[0]
    floor = np.linalg.norm(np.asarray(Phi_t).reshape(pw.n_features, -1).T @ c - Et.ravel()) / np.linalg.norm(Et)
    print(f"representation error {floor:.1e}", flush=True)

    rows = []
    for half in (False, True):
        for eta in ETAS:
            draws = []
            for seed in range(DRAWS):
                rng = np.random.default_rng([int(1e4 * eta), seed, half])
                X = ball(rng, M, half)
                post, sigma = reconstruct(pw, X, measure(rng, X, eta * rms))
                draws.append(dict(sigma=sigma / (eta * rms),
                                  **scores(post.mean(Phi_t), post.var(Phi_t), Et)))
            row = dict(half=half, eta=eta, **{k: float(np.median([d[k] for d in draws])) for k in draws[0]})
            print(row, flush=True)
            rows.append(row)
    with open(os.path.join(OUT, "summary.csv"), "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # The figure: one draw in the lower half, on the plane y = 0.
    xs = np.linspace(-R, R, NGRID)
    XX, ZZ = np.meshgrid(xs, xs)
    inside = XX**2 + ZZ**2 < (0.999 * R) ** 2
    Xs = np.stack([XX[inside], np.zeros(inside.sum()), ZZ[inside]], axis=1)
    rng = np.random.default_rng(7)
    X = ball(rng, M, half=True)
    post, _ = reconstruct(pw, X, measure(rng, X, SLICE_ETA * rms))
    Phi_s = features(pw, Xs)
    err, std = np.full(XX.shape, np.nan), np.full(XX.shape, np.nan)
    err[inside] = np.linalg.norm(np.asarray(post.mean(Phi_s) - truth(Xs)).reshape(-1, 3), axis=1)
    std[inside] = np.sqrt(np.asarray(post.var(Phi_s)).reshape(-1, 3).sum(axis=1))
    np.savez(os.path.join(OUT, "slice.npz"), xs=xs, err=err, std=std, obs=X)
    print(f"wrote {OUT}/summary.csv, slice.npz")


if __name__ == "__main__":
    main()
