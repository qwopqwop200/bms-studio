"""Difficulty of a chart from its features (level.features.all_features).

SP: mean of the members of data/level_sp.joblib (trait metrics "b", or trait metrics + raw statistics "br"; a member
with nan_col gets one extra NaN input column). DP: mean of the models of data/level_dp.joblib on trait metrics + raw
statistics. Trait metrics enter as sign(x) log(1 + |x|) (NaN when missing), raw statistics the same way."""
import math
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
_M = {}


def _load(name):
    if name not in _M:
        import joblib
        _M[name] = joblib.load(DATA / f'{name}.joblib')
    return _M[name]


def _slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def sp_level(feat):
    D = _load('level_sp')
    m = feat['metrics']
    b = np.array([math.copysign(math.log1p(abs(m[k])), m[k]) if k in m and math.isfinite(m[k]) else np.nan
                  for k in D['kb']], np.float64).astype(np.float32)
    raw = feat['raw'] or {}
    r = _slog(np.array([raw.get(k, np.nan) for k in D['kr']], np.float32))
    br = np.concatenate([b, r])
    out = []
    for mb in D['members']:
        X = b if mb['feats'] == 'b' else br
        if mb['nan_col']:
            X = np.concatenate([X, np.array([np.nan], np.float32)])
        out.append(float(mb['model'].predict(X[None].astype(np.float32))[0]))
    return float(np.mean(out))


def dp_level(feat):
    D = _load('level_dp')
    m, raw = feat['metrics'], feat['raw'] or {}
    b = [math.copysign(math.log1p(abs(m[k])), m[k]) if k in m and math.isfinite(m[k]) else float('nan') for k in D['kb']]
    r = [float(_slog(np.float32(raw.get(k, np.nan)))) for k in D['kr']]
    X = np.array([b + r], np.float32)
    return float(np.mean([mm.predict(X)[0] for mm in D['models']]))


def level_of(feat, mode):
    return dp_level(feat) if mode == 'DP' else sp_level(feat)
