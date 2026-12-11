"""Chart dict -> the three feature families of the difficulty predictor:
  traits  : level.traits extractors -> {'trait.metric': float}
  raw     : level.rawfeat statistics
  new     : level.newfeat statistics"""
import importlib
import math

from . import newfeat, rawfeat

TRAITS = {'density_burst': 'density', 'stamina': 'stamina', 'chords': 'chords', 'stairs': 'stairs', 'jacks': 'jacks',
          'trills': 'trills', 'scratch': 'scratch', 'holds': 'holds', 'rhythm': 'rhythm', 'gimmick': 'gimmick',
          'one_hand': 'dp_one_hand', 'independence': 'dp_independence', 'landing_span': 'dp_landing'}


def _finite(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, dict):
        return {str(k): _finite(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_finite(x) for x in v]
    return v


def traits_of(chart):
    out = {}
    for t, mod in TRAITS.items():
        try:
            r = importlib.import_module(f'.traits.{mod}', __package__).extract(chart)
            if not isinstance(r, dict) or r.get('status') not in ('ok', 'partial', 'not_applicable', 'unavailable'):
                raise ValueError('Invalid trait result')
            out[t] = _finite(r)
        except Exception as e:  # a failing extractor reports itself unavailable
            out[t] = {'status': 'unavailable', 'metrics': {}, 'warnings': [f'{type(e).__name__}: {e}']}
    return out


def flat_metrics(traits):
    """{'trait.metric': float} for numeric metrics (None -> NaN)."""
    o = {}
    for t, res in traits.items():
        for k, v in (res.get('metrics') or {}).items():
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                o[f'{t}.{k}'] = float(v)
            elif v is None:
                o[f'{t}.{k}'] = float('nan')
    return o


def all_features(chart):
    tr = traits_of(chart)
    return dict(traits=tr, metrics=flat_metrics(tr), raw=rawfeat.feats(chart), new=newfeat.feats(chart))
