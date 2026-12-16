"""Experiment 4 analysis: remedies for novelty sensitivity, and the raw-state residual. Rules: PREREG.md.

Reads exp4_remedies/out/runs/*.npz (run.py) and, for arms C and D, exp3_context/out/exp3_per_agent.csv.
Metrics are computed by exp3_context/analyze.metrics, unchanged, per agent and training seed, averaged
over training seeds within the agent, and compared as paired differences across the agents of a task.

Writes exp4_remedies/out/exp4_per_agent.csv, exp4_tables.md and exp4_checks.txt.

Usage (from DR.Q/):
    .venv/bin/python -W ignore exp4_remedies/analyze.py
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
REMEDIES = ['Dn', 'Dh', 'Dc', 'Du']
NEW = REMEDIES + ['Rs', 'Re']
LABEL = {'C': 'C residual, same setting (Exp. 3)', 'D': 'D residual, similar effect (Exp. 3)',
         'Dn': 'Dn narrower pairing', 'Dh': 'Dh nominal as a hard class', 'Dc': 'Dc residual minus nominal-error estimate',
         'Du': 'Du residual scaled by ensemble spread', 'Rs': 'Rs raw-state residual, same setting',
         'Re': 'Re raw-state residual, similar effect'}
SHOW = ['nat_auc_mild', 'nat_auc', 'cf_auc', 'effect_r2_compound', 'nov_fpr', 'nov_auc', 'nov_auc_0.1', 'nominal_fpr']


def analyse_agent(path):
    task, seed = os.path.basename(path)[:-4].split('+')
    run = np.load(path)
    ztr, zho = np.load(os.path.join(DATA, f'{task}+{seed}.train.npz')), np.load(os.path.join(DATA, f'{task}+{seed}.heldout.npz'))
    tr = {'setting': ztr['setting'], 'noise': ztr['noise'], 'sig': ztr['sig'], 'names': json.loads(str(ztr['names'])),
          'settings': json.loads(str(ztr['settings']))}
    ho = {'setting': zho['setting'], 'noise': zho['noise'], 'episode': zho['episode'], 'sig': zho['sig'],
          'names': json.loads(str(zho['names'])), 'kinds': json.loads(str(zho['kinds'])),
          'settings': json.loads(str(zho['settings'])), 'matched_setting': zho['matched_setting']}
    rows = []
    for arm in NEW + ['Dx']:
        keys = [k[:-6] for k in run.files if k.startswith(arm + '_s') and k.endswith('_train')]
        per_seed = [a3.metrics(run[f'{k}_train'], run[f'{k}_heldout'], run[f'{k}_matched'], tr, ho) for k in keys]
        row = {'task': task, 'seed': int(seed), 'encoder': arm, 'train_seeds': len(per_seed)}
        row.update({m: float(np.mean([p[m] for p in per_seed])) for m in per_seed[0]})
        rows.append(row)
    familiar = (ho['setting'] == 0) & (ho['noise'] == 0)
    noisy = (ho['setting'] == 0) & np.isclose(ho['noise'], 0.3)
    changed = ho['setting'] > 0
    u = run['u_heldout']
    info = {'task': task, 'seed': int(seed), 'repro': float(run['repro_max_abs_diff']), 'ev': run['helper_ev'].tolist(),
            'u_noisy_auc': a3.auroc(u[noisy], u[familiar]), 'u_changed_auc': a3.auroc(u[changed], u[familiar])}
    return rows, info


def diff_cell(x, y):
    d = np.asarray(x) - np.asarray(y)
    lo, hi = a3.boot_ci(d)
    return np.median(d), lo, hi, int((d > 0).sum()), len(d)


def fmt(cell):
    med, lo, hi, wins, n = cell
    return f'{med:+.2f} [{lo:+.2f}, {hi:+.2f}] {wins}/{n}'


def main():
    rows, infos = [], []
    for path in sorted(glob.glob(os.path.join(OUT, 'runs', '*.npz'))):
        r, info = analyse_agent(path)
        rows += r
        infos.append(info)
    done = {(r['task'], r['seed']) for r in rows}
    with open(os.path.join(ROOT, 'exp3_context', 'out', 'exp3_per_agent.csv'), newline='') as f:
        for r in csv.DictReader(f):
            if r['encoder'] in ('C', 'D') and (r['task'], int(r['seed'])) in done:
                row = {'task': r['task'], 'seed': int(r['seed']), 'encoder': r['encoder'], 'train_seeds': int(r['train_seeds'])}
                row.update({m: float(r[m]) for m in a3.H1 + a3.H2 + a3.EXTRA})
                rows.append(row)
    fields = ['task', 'seed', 'encoder', 'train_seeds'] + a3.H1 + a3.H2 + a3.EXTRA
    with open(os.path.join(OUT, 'exp4_per_agent.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, restval='')
        w.writeheader()
        w.writerows(rows)

    md = ['# Experiment 4: remedies for novelty sensitivity, and a raw-state residual\n',
          'Medians over pretrained agents (each averaged over two training seeds). Differences are paired within '
          'agent: median [bootstrap 95% interval of the median] wins. Tasks are never pooled. C and D are '
          "Experiment 3's values for the same agents. Decision rules: PREREG.md.\n"]
    verdict = {x: {} for x in REMEDIES}
    restored = {x: {} for x in REMEDIES}
    q2 = []
    tasks = [t for t in a3.TASKS if any(r['task'] == t for r in rows)]
    for task in tasks:
        value = {(r['encoder'], r['seed']): r for r in rows if r['task'] == task}
        agents = sorted({s for (e, s) in value if e == 'Dn'})
        col = lambda e, m: [value[(e, s)][m] for s in agents]
        md.append(f'## {a3.SHORT[task]} ({len(agents)} agents)\n')
        md += [a3.table(['encoder'] + SHOW, [[LABEL[e]] + [f'{np.median(col(e, m)):.2f}' for m in SHOW]
                                              for e in ['C', 'D'] + NEW]), '']
        lines = []
        for x in REMEDIES:
            c1 = diff_cell(col(x, 'nov_fpr'), col('D', 'nov_fpr'))
            c2 = diff_cell(col(x, 'nat_auc_mild'), col('D', 'nat_auc_mild'))
            c3 = diff_cell(col(x, 'effect_r2_compound'), col('C', 'effect_r2_compound'))
            r1, r2, r3 = c1[0] < 0 and c1[2] < 0, c2[0] >= -0.02, c3[0] > 0 and c3[1] > 0
            verdict[x][task] = r1 and r2 and r3
            restored[x][task] = verdict[x][task] and np.median(col(x, 'nov_fpr')) <= np.median(col('C', 'nov_fpr')) + 0.10
            lines.append([LABEL[x], fmt(c1) + (' PASS' if r1 else ' fail'), fmt(c2) + (' PASS' if r2 else ' fail'),
                          fmt(c3) + (' PASS' if r3 else ' fail'), 'WORKS' if verdict[x][task] else 'no',
                          'yes' if restored[x][task] else 'no'])
        md += ['Decision rules per remedy\n',
               a3.table(['remedy', '1. nov_fpr - D (below 0)', '2. nat_auc_mild - D (at least -0.02)',
                         '3. effect_r2_compound - C (above 0)', 'works here', 'restores invariance'], lines), '']
        lines = []
        for raw, latent in (('Rs', 'C'), ('Re', 'D')):
            cells = [diff_cell(col(raw, m), col(latent, m)) for m in ('cf_auc', 'nat_auc_mild', 'nov_fpr')]
            lines.append([f'{raw} - {latent}'] + [fmt(c) for c in cells])
            q2.append((task, raw, cells[0]))
        md += ['Raw-state residual against latent residual\n', a3.table(['contrast', 'cf_auc', 'nat_auc_mild', 'nov_fpr'], lines), '']

    md.append('## Verdicts\n')
    for x in REMEDIES:
        n = sum(verdict[x].values())
        md.append(f'- **{LABEL[x]}**: works in {n} of {len(tasks)} tasks '
                  f'({", ".join(a3.SHORT[t] for t in tasks if verdict[x][t]) or "none"}); restores invariance in '
                  f'{sum(restored[x].values())}. Overall: {"WORKS" if n >= 3 else "does not work"}.')
    wins = [f'{a3.SHORT[t]} ({raw})' for t, raw, c in q2 if c[0] > 0 and c[1] > 0]
    md.append(f'- **Raw-state residual beats the latent residual on cf_auc (interval excludes 0)**: {", ".join(wins) or "nowhere"}.')
    with open(os.path.join(OUT, 'exp4_tables.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')

    lines = [f'agents analysed: {len(infos)}',
             f'1. Dx reproduces Experiment 3 stored D (seed 0): max |diff| over agents {max(i["repro"] for i in infos):.2e} '
             f'{"PASS" if max(i["repro"] for i in infos) < 1e-5 else "FAIL"}']
    for task in tasks:
        sel = [i for i in infos if i['task'] == task]
        ev = np.median([i['ev'] for i in sel], axis=0)
        lines.append(f'{a3.SHORT[task]}: helper fit on held-out nominal windows, variance explained (median over agents): '
                     f'correction familiar {ev[0][0]:.2f}, noisy {ev[1][0]:.2f}; raw model familiar {ev[0][1]:.2f}, noisy {ev[1][1]:.2f}; '
                     f'ensemble spread u as a detector: noisy vs familiar AUROC {np.median([i["u_noisy_auc"] for i in sel]):.2f}, '
                     f'changed physics vs familiar {np.median([i["u_changed_auc"] for i in sel]):.2f}')
    with open(os.path.join(OUT, 'exp4_checks.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print('\n'.join(md[-len(REMEDIES) - 1:]))


if __name__ == '__main__':
    main()
