# cavity-benchmark

Cross-validation harness for the cavity reaction-operator benchmark. It owns the
shared cavity config, the analytic sphere reference operator, and the
aggregation and plotting of both solvers' outputs (and the EPGP uncertainty). It
does no heavy solving and does not run on a cluster; it consumes the operators
produced by [cavity-bem](https://github.com/luiswirth/cavity-bem) and
[cavity-maxwellgp](https://github.com/luiswirth/cavity-maxwellgp).

Two geometries:

- `ellipse` (semi-axes 4, 4, 6): EPGP cross-validated against the BEM reference.
- `sphere` (4, 4, 4): EPGP validated against the exact analytic operator.

The solver/benchmark split is compute against analysis. It is justified by
compute locality (the solvers run on a cluster, this does not), by treating both
solvers uniformly, and by archival reproducibility, since the operators are the
deliverable. Rule of thumb: output bound for a document goes through the file
pipeline, solver writes operators and the benchmark plots them; pure exploration
may import a solver inline and skip it. Do not force scratch experiments through
the archival pipeline.

## Requirements

- [uv](https://docs.astral.sh/uv/)

`uv` pulls `cavity-maxwellgp` (and transitively `maxwellgp`) from GitHub over https.

## Workflow

```bash
uv run gen-config              # write res/config_{shape}.txt (rarely needed; committed)

# 1. produce operators with each solver (see their READMEs), locally or on a cluster
# 2. collect them into out/{solver}/{mode}/{shape}/:
./pull-euler.sh                # from ETH Euler (default)
REMOTE=.. ./pull-euler.sh      # from local sibling checkouts

uv run make-figures            # aggregate CSVs + generate all figures into out/figs/
```

`make-figures` accepts `--skip-anim` and `--skip-field` to skip the slow field
plots.

The figures and result CSVs are pulled into the thesis with `cavity-thesis/pull-results.sh`.

## The MaxwellGP paper

```bash
./reproduce.sh           # rerun every Gaussian process result, about 3 h on one machine
./reproduce.sh figures   # only the figures, from the stored results
```

reruns every Gaussian process result of the paper from the current code into
`out/epgp/{sweep,calib,field}` and `out/interior`, makes all of the paper's figures
from them, and copies the figures into the sibling `paper/figures`.
The BEM (`out/bem`) and the wall times of the thesis runs on Euler (`out/old`) are
fixed measurements and are not rerun: the convergence points are the noise sweep
at the fixed noise level, each timed by the thesis run at the same (N_s, N_b).

The interior experiment (`src/cavity_benchmark/interior.py`) reconstructs the
scattered field of one dipole in the spherical cavity from noisy point values of
E at random interior points, with the amplitude and the noise fitted by maximum
marginal likelihood, and checks the calibration of the posterior against the
exact field.

## Collecting results

`pull-euler.sh` rsyncs the solver `out/{mode}/{shape}/` dirs (bem: `grid`;
epgp: `grid`, `field`, `ksweep`, `noise`, `sweep`) from `$REMOTE` into
`out/{bem,epgp}/{mode}/{shape}/`. `REMOTE` is any rsync source root holding the two
solver repos: the Euler login node by default, a local parent directory for a fully
local run, or another host.

## Layout consumed

- `out/bem/grid/{shape}/`, `out/epgp/grid/{shape}/` convergence grids (with `manifest.csv`)
- the ellipse BEM reference operator is the most refined grid run, `out/bem/grid/ellipse/T_p5_m4.dat`
- `out/epgp/{field,noise,ksweep}/{shape}/` field slice, noise sweep, conditioning sweep
- `out/epgp/sweep/{shape}/sweep.npz` the grid at every noise level
