# cavity-benchmark

The cavity benchmark of the MaxwellGP paper: the reaction operator of dipoles in a
PEC cavity, computed by the Maxwell Gaussian process
([cavity-maxwellgp](https://github.com/luiswirth/cavity-maxwellgp)) and checked
against the BEM ([cavity-bem](https://github.com/luiswirth/cavity-bem)) and,
in the sphere, against the analytic series. It owns the cavity configuration,
the reference operators, the interior reconstruction experiment and the
paper's figures.

Two geometries:

- `ellipse` (semi-axes 4, 4, 6): against the BEM reference.
- `sphere` (4, 4, 4): against the exact analytic operator.

## Reproducing the paper

```bash
./reproduce.sh           # rerun every Gaussian process result, about 4–5 h on one machine
./reproduce.sh figures   # only the figures, from the stored results
```

reruns every Gaussian process result of the paper from the current code into
`out/epgp/{sweep,calib,field}` and `out/interior`, makes all of the paper's figures
from them, and copies the figures into the sibling `paper/figures`.
`out/figs/calibration.csv` holds the calibration numbers the text quotes.
Needs [uv](https://docs.astral.sh/uv/).

The BEM (`out/bem`) and the wall times of the thesis runs on Euler (`out/old`) are
fixed measurements and are not rerun: the convergence points are the noise sweep
at the fixed noise level, each timed by the thesis run at the same (N_s, N_b).
The thesis's own pipeline is at the tag `semester-thesis`.

The interior experiment (`src/cavity_benchmark/interior.py`) reconstructs the
scattered field of one dipole in the spherical cavity from noisy point values of
E at random interior points, with the amplitude and the noise fitted by maximum
marginal likelihood, and checks the calibration of the posterior against the
exact field.

`uv run gen-config` writes the committed `res/config_{shape}.txt`.
