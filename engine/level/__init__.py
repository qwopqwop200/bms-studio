"""Difficulty predictor for (crops of) charts: chart traits + raw statistics -> gradient-boosted trees -> unified
difficulty score (the scale of data/level_scale_<mode>.json)."""
import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')   # one BLAS / OpenMP thread for the small per-chart feature and tree work
