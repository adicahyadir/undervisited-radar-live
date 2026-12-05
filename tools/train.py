"""Deterministic public-data GBDT; dependencies live in ignored .local-deps.
Install: uv pip install --target .local-deps numpy scipy xgboost-cpu
Run: python3 tools/train.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.local-deps'))
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import json
import math
import statistics
import time

START = time.perf_counter()
import numpy as np
import gbdt as xgb

FEATURES = [
    'platform_drift', 'log_visits', 'favorite_ratio', 'session_minutes',
    'log_age', 'log_last_day', 'log_mean3', 'log_mean7', 'log_slope',
    'recent_log_slope', 'momentum3', 'week_ratio', 'last_to_peak',
    'coefficient_variation', 'recent_share', 'acceleration',
    'positive_day_share', 'log_visits_per_age', 'session_favorites',
    'log_required_daily_ratio',
]


def mean(values):
    return sum(values) / max(1, len(values))


def slope(values):
    n = len(values)
    if n < 2:
        return 0.0
    center = (n - 1) / 2
    return sum((i - center) * math.log1p(v) for i, v in enumerate(values)) / sum(
        (i - center) ** 2 for i in range(n))


def drift(games):
    ratios = [math.log((sum(g['daily_visits'][-7:]) + 1) /
                       (sum(g['daily_visits'][:-7]) + 1))
              for g in games if g['visits'] >= 25000 and len(g['daily_visits']) >= 14]
    return statistics.median(ratios) if ratios else 0.0


def features(g, platform):
    daily = g['daily_visits'][-min(14, g['days_since_release']):]
    last = daily[-1]
    avg = mean(daily)
    m3, m7 = mean(daily[-3:]), mean(daily[-7:])
    prior3 = mean(daily[-6:-3]) if len(daily) > 3 else m3
    prior7 = mean(daily[:-7]) if len(daily) > 7 else mean(daily[:3])
    visits, age = g['visits'], g['days_since_release']
    fav = g['favorites'] / max(1, visits)
    session = g['avg_session_min']
    recent_slope = slope(daily[-5:])
    full_slope = slope(daily)
    return [platform, math.log1p(visits), fav, session, math.log1p(age),
            math.log1p(last), math.log1p(m3), math.log1p(m7), full_slope,
            recent_slope, math.log((m3 + 1) / (prior3 + 1)),
            math.log((m7 + 1) / (prior7 + 1)), last / max(1, max(daily)),
            math.sqrt(mean([(v - avg) ** 2 for v in daily])) / max(1, avg),
            sum(daily[-3:]) / max(1, sum(daily)), recent_slope - full_slope,
            mean([float(b > a) for a, b in zip(daily, daily[1:])]),
            math.log1p(visits / max(1, age)), fav * session,
            math.log((m3 + 1) / ((100000 - visits) / 30 + 1))]


def score(picks, truth):
    if not picks:
        return float(not truth)
    return sum(1 / math.log2(i + 2) for i, g in enumerate(picks) if g in truth) / sum(
        1 / math.log2(i + 2) for i in range(max(len(picks), min(10, len(truth)))))


def select(ids, predictions, platform):
    if platform < -0.115:
        return []
    k = 10 if platform > 0.1 else 3 if platform < -0.015 else 6
    order = sorted(range(len(ids)), key=lambda i: (-float(predictions[i]), ids[i]))
    return [ids[i] for i in order[:k]]


def flatten(node):
    if 'leaf' in node:
        return round(node['leaf'], 9)
    children = {c['nodeid']: c for c in node['children']}
    return [int(node['split'][1:]), node['split_condition'],
            flatten(children[node['yes']]), flatten(children[node['no']])]


def train():
    pack = ROOT / '.makefun-kit/examples'
    rows, labels, weeks, cases = [], [], [], []
    for week, path in enumerate(sorted((pack / 'input').glob('p*.in'))):
        snapshot = json.loads(path.read_text())
        reference = json.loads((pack / 'reference' / (path.stem + '.out')).read_text())
        platform = drift(snapshot['games'])
        eligible = [g for g in snapshot['games'] if g['visits'] < 25000]
        truth = set(reference['breakouts'])
        start = len(rows)
        for g in eligible:
            rows.append(features(g, platform))
            labels.append(float(g['id'] in truth))
            weeks.append(week)
        cases.append((path.stem, [g['id'] for g in eligible], truth, platform, start, len(rows)))
    assert len(cases) == 12
    X = np.asarray(rows, dtype=np.float32)
    y = np.asarray(labels, dtype=np.float32)
    groups = np.asarray(weeks)
    params = dict(objective='binary:logistic', max_depth=3, eta=0.08,
                  reg_lambda=3, tree_method='hist', max_bin=128, min_child_weight=0.2,
                  nthread=1, seed=0, base_score=0.05)
    validation = []
    for week, (name, ids, truth, platform, start, end) in enumerate(cases):
        mask = groups != week
        booster = xgb.train(params, xgb.DMatrix(X[mask], label=y[mask], nthread=1),
                            num_boost_round=80)
        prediction = booster.inplace_predict(X[start:end])
        picks = select(ids, prediction, platform)
        value = score(picks, truth)
        validation.append(dict(case=name, drift=platform, score=value, picks=picks,
                               breakouts=len(truth), passed=value >= 0.4))
        print(f'LOWO {name}: drift={platform:.4f} score={value:.4f} ' +
              ('PASS' if value >= 0.4 else 'FAIL'))
    final = xgb.train(params, xgb.DMatrix(X, label=y, nthread=1), num_boost_round=80)
    model = dict(features=FEATURES, objective='binary:logistic', base_score=0.05,
                 base_margin=math.log(0.05 / 0.95), learning_rate=0.08,
                 max_depth=3, reg_lambda=3,
                 trees=[flatten(json.loads(t)) for t in final.get_dump(dump_format='json')])
    assert len(model['features']) == 20 and len(model['trees']) == 80
    (ROOT / 'model.json').write_text(json.dumps(model, separators=(',', ':'), allow_nan=False) + '\n')
    report = ROOT / 'reports'
    report.mkdir(exist_ok=True)
    elapsed = time.perf_counter() - START
    (report / 'training.json').write_text(json.dumps(dict(
        elapsed_seconds=elapsed, rows=len(rows), validation=validation,
        passed=sum(c['passed'] for c in validation)), indent=2) + '\n')
    print(f'Trained 13 x 80 depth-3 trees; {len(rows)} rows; '
          f'LOWO {sum(c["passed"] for c in validation)}/12; {elapsed:.3f}s including imports')


if __name__ == '__main__':
    train()
