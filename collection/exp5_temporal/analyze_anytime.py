"""Experiment 5b analysis: detection against history length. Rules: PREREG.md, addendum.

Reads exp5_temporal/out/anytime/runs/*.npz (anytime.py). Metrics are exp3_context/analyze.metrics and
tpr_harmful (exp5_temporal/analyze.harm_rates), computed separately at each graded length, plus cf_auc
by factor. Descriptive; "steps needed" is defined in the addendum.

Writes exp5_temporal/out/anytime/exp5b_per_agent.csv and exp5b_tables.md.

Usage (from DR.Q/):
    .venv/bin/python -W ignore exp5_temporal/analyze_anytime.py
"""
import csv
import glob
import importlib.util
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'exp3_context'))
os.chdir(ROOT)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


a3 = load('exp3_analyze', os.path.join(ROOT, 'exp3_context', 'analyze.py'))
a5 = load('exp5_analyze', os.path.join(ROOT, 'exp5_temporal', 'analyze.py'))

OUT = os.path.join(ROOT, 'exp5_temporal', 'out', 'anytime')
DATA = os.path.join(ROOT, 'exp3_context', 'out', 'data')
ARMS = ['Cmt', 'Cgt', 'Cgat', 'Dmt', 'Dgt', 'Dgat']
LABEL = {'Cmt': 'same setting, running average', 'Cgt': 'same setting, ordered', 'Cgat': 'same setting, ordered, + action',
         'Dmt': 'similar effect, running average', 'Dgt': 'similar effect, ordered', 'Dgat': 'similar effect, ordered, + action'}
FACTORS = ['mass', 'friction', 'gravity']
METRICS = ['cf_auc', 'nat_auc_mild', 'nov_fpr', 'tpr_harmful'] + [f'cf_auc_{f}' for f in FACTORS]


def cf_by_factor(emb_tr, emb_cf, tr, ho):
    ref = (tr['setting'] == 0) & (tr['noise'] == 0)
    centroid = emb_tr[ref].mean(axis=0)
    score = lambda e: np.linalg.norm(e - centroid, axis=-1)
    vals = {f: [] for f in FACTORS}
    for j in range(1, len(ho['names'])):
        s = ho['settings'][j]
        if len(s) == 1:
            k = int(np.flatnonzero(ho['matched_setting'] == j)[0])
            vals[next(iter(s))].append(a3.auroc(score(emb_cf[k]), score(emb_cf[0])))
    return {f'cf_auc_{f}': float(np.mean(v)) for f, v in vals.items()}


def analyse_agent(path):
    task, seed = os.path.basename(path)[:-4].split('+')
    run = np.load(path)
    ztr, zho = np.load(os.path.join(DATA, f'{task}+{seed}.train.npz')), np.load(os.path.join(DATA, f'{task}+{seed}.heldout.npz'))
    tr = {'setting': ztr['setting'], 'noise': ztr['noise'], 'sig': ztr['sig'], 'names': json.loads(str(ztr['names'])),
          'settings': json.loads(str(ztr['settings']))}
    ho = {'setting': zho['setting'], 'noise': zho['noise'], 'episode': zho['episode'], 'sig': zho['sig'],
          'names': json.loads(str(zho['names'])), 'kinds': json.loads(str(zho['kinds'])),
          'settings': json.loads(str(zho['settings'])), 'matched_setting': zho['matched_setting']}
    episodes = [e for e in json.loads(str(zho['episodes'])) if e['group'] == 'heldout']
    ret = {n: np.mean([e['ret'] for e in episodes if e['setting'] == n]) for n in ho['names']}
    harmful = np.array([ret[n] < 0.5 * ret['nominal'] for n in ho['names']])
    harmful[0] = False
    rows = []
    for arm in ARMS:
        for k in run['lengths']:
            per_seed = []
            for ts in range(int(run['train_seeds'])):
                e_tr, e_ho, e_cf = (run[f'{arm}_k{k}_s{ts}_{split}'] for split in ('train', 'heldout', 'matched'))
                m = a3.metrics(e_tr, e_ho, e_cf, tr, ho)
                m['tpr_harmful'], _ = a5.harm_rates(e_tr, e_ho, tr, ho, harmful)
                m.update(cf_by_factor(e_tr, e_cf, tr, ho))
                per_seed.append(m)
            row = {'task': task, 'seed': int(seed), 'encoder': arm, 'k': int(k)}
            row.update({m: float(np.mean([p[m] for p in per_seed])) for m in METRICS})
            rows.append(row)
    return rows


def steps_needed(curve, lengths):
    """Smallest graded k reaching 0.5 + 0.9 (auc_20 - 0.5); None if auc_20 < 0.60."""
    final = curve[-1]
    if final < 0.60:
        return None
    return next(k for k, v in zip(lengths, curve) if v >= 0.5 + 0.9 * (final - 0.5))


def main():
    rows = []
    paths = sorted(glob.glob(os.path.join(OUT, 'runs', '*.npz')))
    for path in paths:
        rows += analyse_agent(path)
    with open(os.path.join(OUT, 'exp5b_per_agent.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['task', 'seed', 'encoder', 'k'] + METRICS)
        w.writeheader()
        w.writerows(rows)
    lengths = sorted({r['k'] for r in rows})
    md = ['# Experiment 5b: detection against history length\n',
          'Encoders graded after 1, 2, 5, 10 and 20 steps during training. Medians over pretrained agents (each averaged '
          'over two training seeds). Descriptive; rules in PREREG.md, addendum. cf_auc: matched detection (same states and '
          'actions, 0.5 = chance). Steps needed: smallest graded length reaching 0.5 + 0.9 x (value at 20 steps - 0.5); '
          '"-" where the value at 20 steps is below 0.60.\n']
    tasks = [t for t in a3.TASKS if any(r['task'] == t for r in rows)]
    for task in tasks:
        sub = [r for r in rows if r['task'] == task]
        agents = sorted({r['seed'] for r in sub})
        get = lambda e, k, m: np.array([r[m] for s in agents for r in sub if r['encoder'] == e and r['k'] == k and r['seed'] == s])
        med = lambda e, k, m: float(np.nanmedian(get(e, k, m)))
        md.append(f'## {a3.SHORT[task]} ({len(agents)} agents)\n')
        for m, title in (('cf_auc', 'Matched detection (cf_auc)'), ('nat_auc_mild', 'Mild held-out physics in free rollouts (nat_auc_mild)'),
                         ('nov_fpr', 'Novelty false-alarm rate (nov_fpr; target 0.05)'), ('tpr_harmful', 'Harmful changes detected (tpr_harmful)')):
            lines = []
            for e in ARMS:
                curve = [med(e, k, m) for k in lengths]
                need = steps_needed(curve, lengths) if m == 'cf_auc' else ''
                lines.append([LABEL[e]] + [f'{v:.2f}' for v in curve] + ([('-' if need is None else str(need))] if m == 'cf_auc' else []))
            md += [title + '\n', a3.table(['encoder'] + [f'{k} step' + ('s' if k > 1 else '') for k in lengths]
                                          + (['steps needed'] if m == 'cf_auc' else []), lines), '']
        lines = []
        for e in ARMS:
            for f in FACTORS:
                curve = [med(e, k, f'cf_auc_{f}') for k in lengths]
                need = steps_needed(curve, lengths)
                lines.append([LABEL[e], f] + [f'{v:.2f}' for v in curve] + ['not detected at 20 steps' if need is None else str(need)])
        md += ['Matched detection by factor\n', a3.table(['encoder', 'factor'] + [str(k) for k in lengths] + ['steps needed'], lines), '']
        lines = []
        for p in 'CD':
            cells = []
            for k in lengths:
                d = get(p + 'gt', k, 'cf_auc') - get(p + 'mt', k, 'cf_auc')
                lo, hi = a3.boot_ci(d)
                cells.append(f'{np.median(d):+.2f} [{lo:+.2f}, {hi:+.2f}] {int((d > 0).sum())}/{len(d)}')
            lines.append([f'{p}gt - {p}mt'] + cells)
        md += ['Ordered minus running average, matched detection, paired within agent\n',
               a3.table(['contrast'] + [str(k) for k in lengths], lines), '']
    if len(paths) < 40:
        md.append(f'\n**Incomplete: {len(paths)} of 40 agents. Provisional.**')
    with open(os.path.join(OUT, 'exp5b_tables.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')
    print(f'agents analysed: {len(paths)} of 40; wrote exp5b_tables.md')


if __name__ == '__main__':
    main()
