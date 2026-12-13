"""Reconstruction of a cavity field from sparse, noisy interior measurements.

A prototype experiment, not in the paper. The ground truth is the scattered field of
one dipole in the PEC sphere (radius 4, k = 2), exact from its vector spherical
harmonic expansion. The data are noisy point values of E^s (Dirac currents) at M
random interior points; the boundary is not used. The prior is the default
plane-wave prior of `maxwellgp`, each of the N_s directions with weight 1/N_s,
scaled by an amplitude s^2.

Three fits of the same features, all with the posterior mean of a GP:
- `ml`: s^2 and the noise variance sigma^2 by maximum marginal likelihood,
- `fixed`: the boundary-value setup of the paper, sigma^2 / s^2 = e^-29, s^2 in closed form,
- `oracle`: the ratio sigma^2 / s^2 that minimizes the true test error (mean only).

Everything is done in the eigenbasis of the Gram matrix G = Phi Phi^H of the
features at the data, so the marginal likelihood is closed form in (s^2, sigma^2).
With alpha = s^2 / N_s, C = alpha Phi^H Phi + sigma^2 I, b = U^H Phi y:

  y^H C^-1 y = |y|^2 / sigma^2 - sum_i |b_i|^2 alpha / (sigma^2 (sigma^2 + alpha lambda_i))
  log det C  = n log sigma^2 + sum_i log(1 + alpha lambda_i / sigma^2)

Calibration: for a complex Gaussian error e of variance v, |e|^2 / v ~ Exp(1), so the
95% interval is |e| < sqrt(ln 20) sqrt(v).
"""

import argparse
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
from maxwellgp import MaxwellKernel
from scipy.optimize import minimize

from .sphere import scattered_field_sphere

jax.config.update("jax_enable_x64", True)

K, R = 2.0, 4.0
SOURCE, POL = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
LOG_RATIO_FIXED = -29.0
Z95 = np.log(20.0)
OUT = os.path.join("out", "interior")


def ball(rng, n, radius=R, half=False):
    """n uniform points in the ball, or in its lower half z < 0."""
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    X = radius * rng.uniform(size=(n, 1)) ** (1 / 3) * u
    if half:
        X[:, 2] = -np.abs(X[:, 2])
    return X


def truth(X):
    return scattered_field_sphere(K, R, X, SOURCE, POL)


def e_features(feature_map, X, batch=2000):
    """The features of the three Cartesian components of E at X, (F, 3N)."""
    out = []
    for i in range(0, len(X), batch):
        phi = feature_map.full(jnp.asarray(X[i:i + batch]))
        F = phi.shape[0]
        out.append(np.asarray(phi).reshape(F, -1, 6)[:, :, :3].reshape(F, -1))
    return np.concatenate(out, axis=1)


class Fit:
    """The regression in the eigenbasis of G = Phi Phi^H.

    The data term y^H C^-1 y is formed from the residual, y^H (y - m) / sigma^2 with m
    the posterior mean at the data, since its closed form in the eigenbasis cancels
    catastrophically once sigma^2 is far below the data.
    """

    def __init__(self, Phi, y, n_spectral):
        self.n, self.ns, self.y = len(y), n_spectral, y
        lam, self.U = np.linalg.eigh(Phi @ Phi.conj().T)
        self.lam = np.clip(lam, 0.0, None)
        self.b = self.U.conj().T @ (Phi @ y)
        self.UhPhi = self.U.conj().T @ Phi

    def _weights(self, log_s2, log_n2):
        d = self.ns / np.exp(log_s2) + self.lam / np.exp(log_n2)
        return (self.b / np.exp(log_n2)) / d, d

    def quad(self, log_s2, log_n2):
        """y^H C^-1 y."""
        mu, _ = self._weights(log_s2, log_n2)
        return float(np.vdot(self.y, self.y - self.UhPhi.conj().T @ mu).real) / np.exp(log_n2)

    def nlml(self, log_s2, log_n2):
        """y^H C^-1 y + log det C, the complex Gaussian nlml without its constant."""
        a, n2 = np.exp(log_s2) / self.ns, np.exp(log_n2)
        return (self.quad(log_s2, log_n2) + self.n * log_n2
                + np.sum(np.log1p(a * self.lam / n2)))

    def amplitude(self, log_ratio):
        """The ML s^2 at a fixed ratio sigma^2 / s^2, in closed form: y^H C~^-1 y / n."""
        return self.quad(0.0, log_ratio) / self.n

    def ml(self):
        grid = [(ls, ln) for ls in np.arange(-12, 8, 1.0) for ln in np.arange(-24, 2, 1.0)]
        x0 = min(grid, key=lambda g: self.nlml(*g))
        res = minimize(lambda x: self.nlml(*x), x0, method="Nelder-Mead",
                       options=dict(xatol=1e-6, fatol=1e-9, maxiter=2000))
        return res.x

    def project(self, Phi_q):
        """The query features in the eigenbasis, Q = U^H Phi_q."""
        return self.U.conj().T @ Phi_q

    def posterior(self, Q, log_s2, log_n2):
        """Posterior mean and variance of the field components at the projected queries Q."""
        mu, d = self._weights(log_s2, log_n2)
        return Q.conj().T @ mu, np.sum(np.abs(Q) ** 2 / d[:, None], axis=0)


def scores(mean, var, ref):
    e2 = np.abs(mean - ref) ** 2
    return dict(
        err=np.sqrt(e2.sum() / np.sum(np.abs(ref) ** 2)),
        ratio=np.sqrt(var.mean() / e2.mean()),
        cover=float(np.mean(e2 < Z95 * var)),
        z2=float(np.mean(e2 / var)),
    )


def trial(fm, n_spectral, X, eta, rms, Phi_t, Et, rng):
    Phi = e_features(fm, X)
    sigma = eta * rms
    noise = sigma * (rng.normal(size=3 * len(X)) + 1j * rng.normal(size=3 * len(X))) / np.sqrt(2)
    y = truth(X).ravel() + noise
    fit = Fit(Phi, y, n_spectral)
    Q = fit.project(Phi_t)
    row = {}

    log_s2, log_n2 = fit.ml()
    mean, var = fit.posterior(Q, log_s2, log_n2)
    row.update({f"ml_{k}": v for k, v in scores(mean, var, Et).items()})
    row["ml_sigma_ratio"] = np.sqrt(np.exp(log_n2)) / sigma
    row["ml_s"] = np.sqrt(np.exp(log_s2))

    log_s2f = np.log(fit.amplitude(LOG_RATIO_FIXED))
    mean, var = fit.posterior(Q, log_s2f, log_s2f + LOG_RATIO_FIXED)
    row.update({f"fixed_{k}": v for k, v in scores(mean, var, Et).items()})

    errs = [scores(fit.posterior(Q, 0.0, lr)[0], np.ones(len(Et)), Et)["err"]
            for lr in np.arange(-30, 4, 1.0)]
    row["oracle_err"] = min(errs)
    return row, (log_s2, log_n2)


def run(args):
    os.makedirs(OUT, exist_ok=True)
    fm = MaxwellKernel(args.n_spectral, K).feature_map
    rng = np.random.default_rng(0)
    Xt = ball(rng, args.n_test)
    Et = truth(Xt).ravel()
    rms = np.sqrt(np.mean(np.abs(Et) ** 2))
    Phi_t = e_features(fm, Xt)
    print(f"N_s={args.n_spectral} test points={args.n_test} rms component={rms:.4e}", flush=True)

    # The floor: dense, nearly exact data, the representation error of N_s plane waves.
    Xd = ball(np.random.default_rng(1), 1500)
    fit = Fit(e_features(fm, Xd), truth(Xd).ravel(), args.n_spectral)
    Q = fit.project(Phi_t)
    floor = min(scores(fit.posterior(Q, 0.0, lr)[0], np.ones(len(Et)), Et)["err"]
                for lr in np.arange(-34, -10, 1.0))
    print(f"representation floor (1500 points, best ratio): {floor:.3e}", flush=True)

    rows = []
    for eta in args.eta:
        for M in args.m:
            t0 = time.time()
            for seed in range(args.seeds):
                trng = np.random.default_rng([int(1e4 * eta), M, seed])
                X = ball(trng, M, half=args.half)
                row, _ = trial(fm, args.n_spectral, X, eta, rms, Phi_t, Et, trng)
                rows.append(dict(eta=eta, M=M, seed=seed, **row))
            sel = [r for r in rows if r["eta"] == eta and r["M"] == M]
            med = {k: np.median([r[k] for r in sel]) for k in sel[0] if k not in ("eta", "M", "seed")}
            print(f"eta={eta:<5} M={M:<4} err ml {med['ml_err']:.3e} fixed {med['fixed_err']:.3e} "
                  f"oracle {med['oracle_err']:.3e} | ml ratio {med['ml_ratio']:.2f} cover "
                  f"{med['ml_cover']:.3f} sigma/true {med['ml_sigma_ratio']:.2f} | fixed ratio "
                  f"{med['fixed_ratio']:.2e} cover {med['fixed_cover']:.3f}  ({time.time() - t0:.0f}s)",
                  flush=True)
    keys = list(rows[0])
    np.savez(os.path.join(OUT, "results_half.npz" if args.half else "results.npz"), **{k: np.array([r[k] for r in rows]) for k in keys},
             n_spectral=args.n_spectral, n_test=args.n_test, rms=rms, floor=floor)
    if args.half:
        return

    # Slices: one draw each, uniform over the ball and in its lower half only.
    ng = args.ngrid
    xs = np.linspace(-R, R, ng)
    XX, ZZ = np.meshgrid(xs, xs)
    inside = XX**2 + ZZ**2 < (0.999 * R) ** 2
    Xs = np.stack([XX[inside], np.zeros(inside.sum()), ZZ[inside]], axis=1)
    Es = truth(Xs).ravel()
    Phi_s = e_features(fm, Xs)
    slices = {}
    for name, half in (("uniform", False), ("half", True)):
        srng = np.random.default_rng(7)
        X = ball(srng, args.slice_m, half=half)
        y = truth(X).ravel()
        sigma = args.slice_eta * rms
        y = y + sigma * (srng.normal(size=y.size) + 1j * srng.normal(size=y.size)) / np.sqrt(2)
        fit = Fit(e_features(fm, X), y, args.n_spectral)
        log_s2, log_n2 = fit.ml()
        mean, var = fit.posterior(fit.project(Phi_s), log_s2, log_n2)
        sc = scores(mean, var, Es)
        print(f"slice {name}: err {sc['err']:.3e} ratio {sc['ratio']:.2f} cover {sc['cover']:.3f} "
              f"sigma/true {np.sqrt(np.exp(log_n2)) / sigma:.2f}", flush=True)
        for key, v in (("mean", mean), ("var", var)):
            g = np.full((ng, ng, 3), np.nan, dtype=v.dtype)
            g[inside] = v.reshape(-1, 3)
            slices[f"{name}_{key}"] = g
        slices[f"{name}_obs"] = X
        slices[f"{name}_scores"] = np.array([sc["err"], sc["ratio"], sc["cover"]])
    g = np.full((ng, ng, 3), np.nan, dtype=complex)
    g[inside] = Es.reshape(-1, 3)
    np.savez(os.path.join(OUT, "slice.npz"), xs=xs, truth=g, eta=args.slice_eta,
             m=args.slice_m, **slices)
    print(f"wrote {OUT}/results.npz, slice.npz")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-spectral", type=int, default=512)
    ap.add_argument("--n-test", type=int, default=3000)
    ap.add_argument("--m", type=int, nargs="+", default=[25, 50, 100, 200, 400])
    ap.add_argument("--eta", type=float, nargs="+", default=[0.01, 0.1, 0.3],
                    help="noise std relative to the rms field component")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--half", action="store_true",
                    help="measure in the lower half z < 0 only (still tested on the whole cavity)")
    ap.add_argument("--ngrid", type=int, default=160, help="even, so the grid misses the origin")
    ap.add_argument("--slice-m", type=int, default=100)
    ap.add_argument("--slice-eta", type=float, default=0.1)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
