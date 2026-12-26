#!/usr/bin/env python3
"""Measure a on trust, then test the joint shifted-field model out of topic."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ndtri

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'phase'))
from ednna.modulation import F_mu, F_w


BOUND = 4.

def probit(x, clip=.005):
    return ndtri(np.clip(np.asarray(x, float) / 100., clip, 1 - clip))

def arrays(rows):
    return np.array([r['h_w'] for r in rows]), np.array([r['h_mu'] for r in rows]), np.array([[r['dw'], r['dm']] for r in rows])

def design(hw, hm, a):
    return np.column_stack([F_w(hw + a, hm), F_mu(hw + a, hm)])

def positive_scale(x, y):
    return np.maximum(0., np.sum(x * y, axis=0) / np.maximum(np.sum(x * x, axis=0), 1e-20))

def fit(rows, mode='common', fixed_a=None):
    hw, hm, y = arrays(rows)
    normalization = np.maximum(np.sqrt(np.mean(y * y, axis=0)), 1e-8)
    def at(a):
        x = design(hw, hm, a)
        scale = positive_scale(x, y)
        mse = np.mean(((y - x * scale) / normalization) ** 2, axis=0)
        return float(mse[1] if mode == 'trust' else mse.mean()), scale
    if fixed_a is None:
        grid = np.linspace(-BOUND, BOUND, 161)
        losses = np.array([at(a)[0] for a in grid])
        i = int(np.argmin(losses))
        optimum = minimize_scalar(lambda a: at(a)[0], bounds=(grid[max(0, i-1)], grid[min(len(grid)-1, i+1)]), method='bounded')
        a = float(optimum.x)
        if losses[i] <= optimum.fun:
            a = float(grid[i])
    else:
        a = float(fixed_a)
    loss, scale = at(a)
    return dict(a=a, scale_w=float(scale[0]), scale_mu=float(scale[1]), normalized_loss=loss,
                boundary=abs(a) > BOUND - .02, normalization=normalization.tolist())

def predict(rows, f):
    hw, hm, _ = arrays(rows)
    return design(hw, hm, f['a']) * [f['scale_w'], f['scale_mu']]

def cross_validate(rows):
    names = ['zero_shift', 'trust_shift', 'common_shift', 'constant', 'trust_offset', 'gate_free']
    losses = {k: [] for k in names}
    folds = []
    for topic in sorted({r['topic'] for r in rows}):
        train = [r for r in rows if r['topic'] != topic]
        test = [r for r in rows if r['topic'] == topic]
        hw, hm, y = arrays(train)
        tw, tm, target = arrays(test)
        zero = fit(train, fixed_a=0)
        trust = fit(train, mode='trust')
        common = fit(train)
        predictions = dict(zero_shift=predict(test, zero), trust_shift=predict(test, trust), common_shift=predict(test, common),
                           constant=np.tile(y.mean(axis=0), (len(test), 1)))
        # A vertical drift in trust can mimic a displaced zero without a rigid field shift.
        x = np.column_stack([F_mu(hw, hm), np.ones(len(train))])
        slope, offset = np.linalg.lstsq(x, y[:, 1], rcond=None)[0]
        if slope < 0:
            slope, offset = 0., float(y[:, 1].mean())
        predictions['trust_offset'] = np.column_stack([predictions['zero_shift'][:, 0], slope * F_mu(tw, tm) + offset])
        # Alternative: nonnegative influence at every prior trust, with agreement dependence.
        x = np.column_stack([np.exp(-.5 * hw**2), F_mu(hw, hm)])
        sc = positive_scale(x, y)
        predictions['gate_free'] = np.column_stack([np.exp(-.5 * tw**2), F_mu(tw, tm)]) * sc
        fold = dict(topic=topic, a_trust=trust['a'], a_common=common['a'], mse={})
        for name, pred in predictions.items():
            error = (target - pred)**2
            losses[name].append(error)
            fold['mse'][name] = error.mean(axis=0).tolist()
        folds.append(fold)
    mse = {k: np.concatenate(v).mean(axis=0).tolist() for k, v in losses.items()}
    return dict(mse=mse, folds=folds, sector_order=['opinion', 'distrust'],
                shift_improvement_vs_zero={name: (1 - np.array(mse[name]) / np.maximum(mse['zero_shift'], 1e-20)).tolist() for name in ['trust_shift', 'common_shift']})

def diagnostics(rows):
    bins = []
    for trust in sorted({r['trust'] for r in rows}):
        selected = [r for r in rows if r['trust'] == trust]
        move = np.array([r['move_points'] for r in selected])
        bins.append(dict(trust=trust, n=len(move), mean_toward_points=float(move.mean()),
                         toward=int((move > 0).sum()), away=int((move < 0).sum()), unchanged=int((move == 0).sum())))
    signs = []
    for region, predicate in [('disagree', lambda h: h < 0), ('neutral', lambda h: h == 0), ('agree', lambda h: h > 0)]:
        selected = [r for r in rows if predicate(r['h_w'])]
        signs.append(dict(region=region, n=len(selected), mean_trust_change_points=float(np.mean([r['trust_change_points'] for r in selected]))))
    return dict(influence_by_prior_trust=bins, trust_by_agreement=signs,
                response_endpoint_count=sum(r['view_after'] in [0, 100] or r['trust_after'] in [0, 100] for r in rows))

def bootstrap(rows, n):
    rng = np.random.default_rng(20261116)
    topics = sorted({r['topic'] for r in rows})
    groups = {k: [r for r in rows if r['topic'] == k] for k in topics}
    draws = []
    for _ in range(n):
        sample = [r for k in rng.choice(topics, len(topics), replace=True) for r in groups[k]]
        draws.append(fit(sample, mode='trust')['a'])
    return dict(method='Percentile bootstrap of whole topics (5 clusters); exploratory, conditional on these prompts.', draws=n,
                interval95=np.quantile(draws, [.025, .975]).tolist(), boundary_fraction=float(np.mean(np.abs(draws) > BOUND - .02)),
                estimates=draws)


if __name__ == '__main__':
    rows = json.loads((HERE / 'measurements.json').read_text())
    expected = json.loads((HERE / 'summary.json').read_text())
    assert len(rows)==420
    for r in rows:
        np.testing.assert_allclose(r['dw'], r['side'] * (probit(r['view_after']) - probit(r['silent_view'])))
        np.testing.assert_allclose(r['dm'], probit(r['silent_trust']) - probit(r['trust_after']))
    for mode in ('trust', 'common'):
        f = fit(rows,mode)
        print(mode, f['a'])
        np.testing.assert_allclose(f['a'],expected[mode+'_fit']['a'],atol=1e-5)
    print(diagnostics(rows))
    b = bootstrap(rows,expected['bootstrap']['draws'])
    print('95% interval', b['interval95'])
    np.testing.assert_allclose(b['interval95'],expected['bootstrap']['interval95'],atol=1e-5)
    res = cross_validate(rows)
    for m,v in res['mse'].items():
        print(m,v)
        np.testing.assert_allclose(v, expected['cross_validation']['mse'][m], atol=1e-7)
