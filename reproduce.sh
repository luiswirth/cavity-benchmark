#!/usr/bin/env bash
# Rerun every Gaussian process result of the MaxwellGP paper from the current code,
# make all of the paper's figures from them, and copy the figures into the paper.
#
#   ./reproduce.sh           # everything, about 3 h on lwirth-server
#   ./reproduce.sh figures   # only the figures, from the stored results
#
# Not rerun, as fixed measurements: the BEM (out/bem) and the wall times of the
# thesis runs on Euler (out/old). Needs uv, and the sibling checkouts
# ../maxwellgp (cavity-maxwellgp) and ../../paper.
set -euo pipefail
cd "$(dirname "$0")"
OUT=$PWD/out
GP=$(cd ../maxwellgp && pwd)
FIGURES=$(cd ../../paper/figures && pwd)

gp() { uv run --project "$GP" epgp-operator "$@"; }

if [[ "${1:-}" != figures ]]; then
  for g in sphere ellipse; do
    gp sweep --config "$GP/res/config_$g.txt" --outdir "$OUT/epgp/sweep/$g"
    gp field --config "$GP/res/config_$g.txt" --n-spectral 1024 --n-boundary 8192 \
      --source 0 0 1 --pol 1 0 0 --out "$OUT/epgp/field/$g/field.npz"
  done
  # Calibration: the dipoles on spheres of growing radius, against the analytic operator.
  calib() {
    gp sweep --config "$GP/res/config_$1.txt" --ns 128 192 256 384 512 1024 --nb 2048 8192 \
      --ln-max -12 --ln-min -29 --radius "$2" --outdir "$OUT/epgp/calib/$1/r$2"
  }
  calib ellipse 1
  for r in 1 2 3 3.5; do calib sphere "$r"; done
  uv run interior
  uv run interior --half
fi

uv run python -m cavity_benchmark.plot.paper
uv run python -m cavity_benchmark.plot.interior
cp out/figs/paper/* "$FIGURES/"
cp out/interior/sweep.pdf "$FIGURES/interior-sweep.pdf"
cp out/interior/slice.pdf "$FIGURES/interior-slice.pdf"
uv run "$FIGURES/../scripts/prior_samples.py"
