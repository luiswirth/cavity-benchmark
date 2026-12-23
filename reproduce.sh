#!/usr/bin/env bash
# Rerun every Gaussian process result of the MaxwellGP paper from the current code,
# make all of the paper's figures from them, and copy the figures into the paper.
#
#   ./reproduce.sh           # everything, about 3 h on lwirth-server
#   ./reproduce.sh figures   # only the figures, from the stored results
#
# The current code is main of maxwellgp and cavity-maxwellgp on GitHub: the full
# rerun locks to it first, so uv.lock records the code that made the results.
# Not rerun, as fixed measurements: the BEM (out/bem) and the wall times of the
# thesis runs on Euler (out/old). Needs uv, and the paper checked out at ../../paper.
set -euo pipefail
cd "$(dirname "$0")"
export SOURCE_DATE_EPOCH=0  # no creation date in the PDFs, so unchanged figures stay byte-identical
OUT=out/epgp
FIGURES=../../paper/figures

if [[ "${1:-}" != figures ]]; then
  uv lock --upgrade-package maxwellgp --upgrade-package cavity-maxwellgp
  gp() { uv run epgp-operator "$@"; }
  for g in sphere ellipse; do
    gp sweep --config res/config_$g.txt --outdir $OUT/sweep/$g
    gp field --config res/config_$g.txt --n-spectral 1024 --n-boundary 8192 \
      --source 0 0 1 --pol 1 0 0 --out $OUT/field/$g/field.npz
  done
  # Calibration: the dipoles on spheres of growing radius, against the analytic operator.
  calib() {
    gp sweep --config res/config_$1.txt --ns 128 192 256 384 512 1024 --nb 2048 8192 \
      --ln-max -12 --ln-min -29 --radius "$2" --outdir $OUT/calib/$1/r$2
  }
  calib ellipse 1
  for r in 1 2 3 3.5; do calib sphere "$r"; done
  uv run interior
fi

uv run python -m cavity_benchmark.plot.paper
uv run python -m cavity_benchmark.plot.calibration  # out/figs/calibration.csv, for the numbers in the text
uv run python -m cavity_benchmark.plot.interior
uv run python -m cavity_benchmark.noise  # printed, for the numbers in the supplement
cp out/figs/paper/* $FIGURES/
cp out/interior/slice.pdf $FIGURES/interior-slice.pdf
uv run python $FIGURES/../scripts/prior_samples.py
