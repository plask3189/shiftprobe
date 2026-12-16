"""Exploratory follow-up to Experiment 4 (NOT in PREREG.md; written after the Experiment 4 results were read).

Question: do the encoders detect the held-out physics changes that actually hurt the agent?
A held-out setting is "harmful" for an agent if its mean greedy return (4 episodes, collect.py) is below
50% of that agent's held-out nominal return; otherwise "harmless". Same alarm as exp3_context/analyze.py:
distance to the centroid of greedy nominal training windows, 5% threshold calibrated two-fold on held-out
nominal episodes. No training, no rollouts: frozen embeddings from exp3_context/out/runs and exp4_remedies/out/runs.

Writes exp4_remedies/out/exp4_harmful.md and exp4_harmful_per_agent.csv.

Usage (from DR.Q/):
    .venv/bin/python -W ignore exp4_remedies/harmful.py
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
spec = importlib.util.spec_from_file_location('exp3_analyze', os.path.join(ROOT, 'exp3_context', 'analyze.py'))
a3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a3)

OUT = os.path.join(ROOT, 'exp4_remedies', 'out')
DATA = os.path.join(ROOT, 'exp3_context', 'out', 'data')
ARMS = [('C', 'exp3'), ('D', 'exp3'), ('Dn', 'exp4'), ('Dh', 'exp4'), ('Dc', 'exp4'), ('Du', 'exp4')]
LABEL = {'C': 'C same setting', 'D': 'D similar effect (proposed)', 'Dn': 'Dn narrower pairing',
         'Dh': 'Dh nominal as a hard class', 'Dc': 'Dc minus nominal-error estimate', 'Du': 'Du scaled by ensemble spread'}
COLS = ['n_harmful', 'auc_harmful', 'tpr_harmful', 'auc_harmless', 'tpr_harmless', 'nov_fpr']


def analyse_agent(task, seed):
    ztr = np.load(os.path.join(DATA, f'{task}+{seed}.train.npz'))
    zho = np.load(os.path.join(DATA, f'{task}+{seed}.heldout.npz'))
    names = json.loads(str(zho['names']))
    episodes = [e for e in json.loads(str(zho['episodes'])) if e['group'] == 'heldout']
    ret = {n: np.mean([e['ret'] for e in episodes if e['setting'] == n]) for n in names}
    harmful = np.array([ret[n] < 0.5 * ret['nominal'] for n in names])
    harmful[0] = False
    setting, noise, episode = zho['setting'], zho['noise'], zho['episode']
    ref = (ztr['setting'] == 0) & (ztr['noise'] == 0)
    familiar = (setting == 0) & (noise == 0)
    noisy = (setting == 0) & np.isclose(noise, 0.3)
    fam_eps = np.unique(episode[familiar])
    folds = [np.isin(episode, fam_eps[i::2]) & familiar for i in (0, 1)]
    runs = {'exp3': np.load(os.path.join(ROOT, 'exp3_context', 'out', 'runs', f'{task}+{seed}.npz')),
            'exp4': np.load(os.path.join(OUT, 'runs', f'{task}+{seed}.npz'))}
    rows = []
    for arm, src in ARMS:
        run = runs[src]
        per_seed = []
        for k in [k[:-6] for k in run.files if k.startswith(arm + '_s') and k.endswith('_train')]:
            centroid = run[f'{k}_train'][ref].mean(axis=0)
            s = np.linalg.norm(run[f'{k}_heldout'] - centroid, axis=-1)
            thresholds = [np.quantile(s[f], 0.95) for f in folds]
            fire = lambda sel: float(np.mean([np.mean(s[sel] > t) for t in thresholds]))
            auc, tpr = {True: [], False: []}, {True: [], False: []}
            for j in range(1, len(names)):
                sel = setting == j
                if sel.any():
                    auc[bool(harmful[j])].append(a3.auroc(s[sel], s[familiar]))
                    tpr[bool(harmful[j])].append(fire(sel))
            mean = lambda v: float(np.mean(v)) if v else np.nan
            per_seed.append([len(auc[True]), mean(auc[True]), mean(tpr[True]), mean(auc[False]), mean(tpr[False]), fire(noisy)])
        row = {'task': task, 'seed': seed, 'encoder': arm}
        row.update(dict(zip(COLS, np.mean(per_seed, axis=0))))
        rows.append(row)
    return rows


def main():
    rows = []
    for path in sorted(glob.glob(os.path.join(OUT, 'runs', '*.npz'))):
        task, seed = os.path.basename(path)[:-4].split('+')
        rows += analyse_agent(task, int(seed))
    with open(os.path.join(OUT, 'exp4_harmful_per_agent.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['task', 'seed', 'encoder'] + COLS)
        w.writeheader()
        w.writerows(rows)
    md = ['# Experiment 4, exploratory follow-up: detection of the changes that hurt\n',
          'Not pre-registered; written after the Experiment 4 results were read. A held-out setting is harmful for an '
          'agent if its mean return is below 50% of that agent\'s nominal return (4 episodes each). auc = AUROC against '
          'familiar nominal windows; tpr = share of windows above the 5% alarm threshold; nov_fpr = the same share for '
          'action-noise windows under nominal physics. Medians over agents; an agent with no harmful (or no harmless) '
          'setting is left out of that column.\n']
    for task in a3.TASKS:
        sub = [r for r in rows if r['task'] == task]
        if not sub:
            continue
        n = [r['n_harmful'] for r in sub if r['encoder'] == 'C']
        md.append(f'## {a3.SHORT[task]} (harmful settings per agent: median {np.median(n):.0f} of 30, range {min(n):.0f} to {max(n):.0f})\n')
        lines = []
        for arm, _ in ARMS:
            lines.append([LABEL[arm]] + [f'{np.nanmedian([r[c] for r in sub if r["encoder"] == arm]):.2f}' for c in COLS[1:]])
        md += [a3.table(['encoder'] + COLS[1:], lines), '']
        d = np.array([[r['tpr_harmful'] for r in sub if r['encoder'] == e] for e in ('Dh', 'D', 'C')])
        for i, other in ((1, 'D'), (2, 'C')):
            diff = d[0] - d[i]
            diff = diff[~np.isnan(diff)]
            lo, hi = a3.boot_ci(diff)
            md.append(f'Dh - {other}, tpr_harmful, paired: median {np.median(diff):+.2f} [{lo:+.2f}, {hi:+.2f}], {len(diff)} agents\n')
    with open(os.path.join(OUT, 'exp4_harmful.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
