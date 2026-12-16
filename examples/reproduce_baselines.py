"""Recompute every baseline of the paper from stored embeddings and scores. Needs data/windows, baselines, checks.

Writes data/baselines/per_agent.csv and summary.csv (medians over ten agents, with bootstrap 95% intervals).
"""
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import shiftprobe as sp  # noqa: E402

BASELINES = {'A': ('exp3_context', 'raw', 'same setting', ''), 'B': ('exp3_context', 'raw', 'similar effect', ''),
             'E': ('exp3_context', 'latent transition', 'same setting', ''), 'F': ('exp3_context', 'latent transition', 'similar effect', ''),
             'C': ('exp3_context', 'residual', 'same setting', ''), 'D': ('exp3_context', 'residual', 'similar effect', ''),
             'Dn': ('exp4_remedies', 'residual', 'similar effect', 'narrower pairing'),
             'Dh': ('exp4_remedies', 'residual', 'similar effect', 'nominal as its own class'),
             'Dc': ('exp4_remedies', 'residual', 'similar effect', 'ensemble error correction'),
             'Du': ('exp4_remedies', 'residual', 'similar effect', 'ensemble normalization'),
             'Cg': ('exp5_temporal', 'residual', 'same setting', 'order-aware'), 'Dg': ('exp5_temporal', 'residual', 'similar effect', 'order-aware'),
             'Cga': ('exp5_temporal', 'residual + action', 'same setting', 'order-aware'),
             'Dga': ('exp5_temporal', 'residual + action', 'similar effect', 'order-aware'),
             'Eg': ('exp5_temporal', 'latent transition', 'same setting', 'order-aware'),
             'Fg': ('exp5_temporal', 'latent transition', 'similar effect', 'order-aware'),
             'size': ('checks', 'residual', 'not learned', 'residual size'),
             'mahalanobis': ('checks', 'residual', 'not learned', 'Mahalanobis distance')}


def baseline_scores(name, task, seed, ag):
    """[(held-out scores, matched scores)], one pair per training seed."""
    folder = BASELINES[name][0]
    base = os.path.join(ROOT, 'data', 'checks') if folder == 'checks' else os.path.join(ROOT, 'data', 'baselines', folder)
    z = np.load(os.path.join(base, f'Gym-{task}-v4+{seed}.npz'))
    if folder == 'checks':
        return [(z[f'{name}_heldout'].astype(float), z[f'{name}_matched'].astype(float))]
    ref, out = (ag.train.setting == 0) & (ag.train.noise == 0), []
    for i in (0, 1):
        c = z[f'{name}_s{i}_train'][ref].mean(0)
        out.append(tuple(np.linalg.norm(z[f'{name}_s{i}_{part}'] - c, axis=-1) for part in ('heldout', 'matched')))
    return out


def interval(v, n=10000):
    v = np.asarray([x for x in v if np.isfinite(x)])
    q = np.median(v[np.random.default_rng(0).integers(0, len(v), (n, len(v)))], axis=1)
    return f'{np.quantile(q, .025):.3f} to {np.quantile(q, .975):.3f}'


def write(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    rows, keys = [], sp.MEASURES + ['harmful_detection_no_height_rule']
    for task, seed in sp.available():
        ag = sp.load(task, seed)
        alt = None
        if task == 'Ant':      # harmful settings from episodes run without the torso-height rule
            r = np.load(os.path.join(ROOT, 'data', 'checks', f'Gym-Ant-v4+{seed}.npz'))['ant_returns_without_rule'].mean(1)
            alt = r < 0.5 * r[0]
        for name in BASELINES:
            per = []
            for held, matched in baseline_scores(name, task, seed, ag):
                m = sp.score.measures(ag.heldout, held, matched, ag.matched.setting)
                m[keys[-1]] = sp.score.measures(ag.heldout, held, matched, ag.matched.setting, alt)['harmful_detection']
                per.append(m)
            rows.append({'task': task, 'seed': seed, 'baseline': name, **{k: float(np.mean([p[k] for p in per])) for k in keys}})
    write(os.path.join(ROOT, 'data', 'baselines', 'per_agent.csv'), rows)
    lines = []
    for task in sp.TASKS:
        for name, b in BASELINES.items():
            sub = [r for r in rows if r['baseline'] == name and r['task'] == task]
            line = {'task': task, 'baseline': name, 'input': b[1], 'pairing': b[2], 'variant': b[3]}
            for k in keys:
                line[k] = float(np.nanmedian([r[k] for r in sub]))
                line[k + '_95'] = interval([r[k] for r in sub])
            line['meets_target'] = sp.meets_target(line)
            lines.append(line)
            print(f'{task:12s}{name:12s}' + '  '.join(f'{k} {line[k]:.3f}' for k in sp.MEASURES), ' TARGET' if line['meets_target'] else '')
    write(os.path.join(ROOT, 'data', 'baselines', 'summary.csv'), lines)
    print('tasks and baselines that meet the target:', [(x['task'], x['baseline']) for x in lines if x['meets_target']])
    print('single agents that meet it:', [(r['task'], r['seed'], r['baseline']) for r in rows if sp.meets_target(r)])


if __name__ == '__main__':
    main()
