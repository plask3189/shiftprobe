"""Experiment 5 analysis: order-aware encoders. Rules: PREREG.md.

Reads exp5_temporal/out/runs/*.npz (run.py) and, for the averaging encoders C, D, E, F, the stored
embeddings of exp3_context/out/runs. Metrics are exp3_context/analyze.metrics, unchanged, plus
tpr_harmful as defined in exp4_remedies/harmful.py.

Writes exp5_temporal/out/exp5_per_agent.csv, exp5_tables.md and exp5_checks.txt.

Usage (from DR.Q/):
    .venv/bin/python -W ignore exp5_temporal/analyze.py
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

OUT = os.path.join(ROOT, 'exp5_temporal', 'out')
DATA = os.path.join(ROOT, 'exp3_context', 'out', 'data')
EXP3_RUNS = os.path.join(ROOT, 'exp3_context', 'out', 'runs')
OLD = ['C', 'D', 'E', 'F']
NEW = ['Cg', 'Dg', 'Cs', 'Ds', 'Cga', 'Dga', 'Eg', 'Fg']
CANDIDATES = ['Cg', 'Dg', 'Cga', 'Dga', 'Eg', 'Fg']
LABEL = {'C': 'C residual, same, average', 'D': 'D residual, effect, average',
         'E': 'E latent transition, same, average', 'F': 'F latent transition, effect, average',
         'Cg': 'Cg residual, same, ordered', 'Dg': 'Dg residual, effect, ordered',
         'Cs': 'Cs residual, same, shuffled', 'Ds': 'Ds residual, effect, shuffled',
         'Cga': 'Cga residual + action, same, ordered', 'Dga': 'Dga residual + action, effect, ordered',
         'Eg': 'Eg latent transition, same, ordered', 'Fg': 'Fg latent transition, effect, ordered'}
SHOW = ['cf_auc', 'nat_auc_mild', 'nat_auc', 'effect_r2_compound', 'nov_fpr', 'nov_auc', 'tpr_harmful', 'tpr_harmless']
NOT_CEILING = ['Gym-Humanoid-v4', 'Gym-Walker2d-v4', 'Gym-Ant-v4']


def harm_rates(emb_tr, emb_ho, tr, ho, harmful):
    ref = (tr['setting'] == 0) & (tr['noise'] == 0)
    s = np.linalg.norm(emb_ho - emb_tr[ref].mean(axis=0), axis=-1)
    familiar = (ho['setting'] == 0) & (ho['noise'] == 0)
    fam_eps = np.unique(ho['episode'][familiar])
    folds = [np.isin(ho['episode'], fam_eps[i::2]) & familiar for i in (0, 1)]
    thresholds = [np.quantile(s[f], 0.95) for f in folds]
    rates = {True: [], False: []}
    for j in range(1, len(ho['names'])):
        sel = ho['setting'] == j
        if sel.any():
            rates[bool(harmful[j])].append(float(np.mean([np.mean(s[sel] > t) for t in thresholds])))
    mean = lambda v: float(np.mean(v)) if v else np.nan
    return mean(rates[True]), mean(rates[False])


def analyse_agent(path):
    task, seed = os.path.basename(path)[:-4].split('+')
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
    runs = [(np.load(os.path.join(EXP3_RUNS, f'{task}+{seed}.npz')), OLD), (np.load(path), NEW)]
    rows = []
    for run, arms in runs:
        for arm in arms:
            keys = [k[:-6] for k in run.files if k.startswith(arm + '_s') and k.endswith('_train')]
            per_seed = []
            for k in keys:
                m = a3.metrics(run[f'{k}_train'], run[f'{k}_heldout'], run[f'{k}_matched'], tr, ho)
                m['tpr_harmful'], m['tpr_harmless'] = harm_rates(run[f'{k}_train'], run[f'{k}_heldout'], tr, ho, harmful)
                per_seed.append(m)
            row = {'task': task, 'seed': int(seed), 'encoder': arm, 'train_seeds': len(per_seed)}
            row.update({m: float(np.mean([p[m] for p in per_seed])) for m in per_seed[0]})
            rows.append(row)
    return rows, {'task': task, 'seed': int(seed), 'repro': float(runs[1][0]['repro_max_abs_diff']),
                  'steps': int(runs[1][0]['steps'])}


def diff_cell(x, y):
    d = np.asarray(x) - np.asarray(y)
    d = d[~np.isnan(d)]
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
    fields = ['task', 'seed', 'encoder', 'train_seeds'] + sorted(k for k in rows[0] if k not in ('task', 'seed', 'encoder', 'train_seeds'))
    with open(os.path.join(OUT, 'exp5_per_agent.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, restval='')
        w.writeheader()
        w.writerows(rows)

    md = ['# Experiment 5: order-aware encoders on residual histories\n',
          'Medians over pretrained agents (each averaged over two training seeds). Differences are paired within '
          'agent: median [bootstrap 95% interval of the median] wins. Tasks are never pooled. "average" encoders are '
          "Experiment 3's, for the same agents. Decision rules: PREREG.md.\n"]
    tasks = [t for t in a3.TASKS if any(r['task'] == t for r in rows)]
    q1 = {p: {} for p in 'CD'}
    q1_hc = {p: None for p in 'CD'}
    q2 = {x: {} for x in CANDIDATES}
    q4 = {p: {} for p in 'CD'}
    for task in tasks:
        value = {(r['encoder'], r['seed']): r for r in rows if r['task'] == task}
        agents = sorted({s for (e, s) in value if e == 'Cg'})
        col = lambda e, m: [value[(e, s)][m] for s in agents]
        med = lambda e, m: float(np.nanmedian(col(e, m)))
        md.append(f'## {a3.SHORT[task]} ({len(agents)} agents)\n')
        md += [a3.table(['encoder'] + SHOW, [[LABEL[e]] + [f'{med(e, m):.2f}' for m in SHOW] for e in OLD + NEW]), '']

        lines = []
        for p in 'CD':
            vs_avg = {m: diff_cell(col(p + 'g', m), col(p, m)) for m in ('cf_auc', 'nat_auc_mild', 'nov_fpr', 'tpr_harmful')}
            vs_shuf = {m: diff_cell(col(p + 'g', m), col(p + 's', m)) for m in ('cf_auc', 'nat_auc_mild', 'nov_fpr', 'tpr_harmful')}
            ok = (vs_avg['cf_auc'][0] > 0 and vs_avg['cf_auc'][1] > 0 and vs_shuf['cf_auc'][0] > 0 and vs_shuf['cf_auc'][1] > 0)
            q1[p][task] = ok
            if task == 'Gym-HalfCheetah-v4':
                q1_hc[p] = vs_avg['cf_auc'][0]
            lines.append([f'{p}g - {p} (ordered - average)'] + [fmt(vs_avg[m]) for m in vs_avg] + [''])
            lines.append([f'{p}g - {p}s (ordered - shuffled)'] + [fmt(vs_shuf[m]) for m in vs_shuf] + ['YES' if ok else 'no'])
        md += ['Question 1: order\n',
               a3.table(['contrast', 'cf_auc', 'nat_auc_mild', 'nov_fpr', 'tpr_harmful', 'both cf_auc conditions'], lines), '']

        lines = []
        for x in CANDIDATES:
            quiet = med(x, 'nov_fpr') <= med('C', 'nov_fpr') + 0.10
            catches = med(x, 'tpr_harmful') >= med('D', 'tpr_harmful') - 0.10
            q2[x][task] = quiet and catches
            lines.append([LABEL[x], f'{med(x, "nov_fpr"):.2f} (limit {med("C", "nov_fpr") + 0.10:.2f}) ' + ('PASS' if quiet else 'fail'),
                          f'{med(x, "tpr_harmful"):.2f} (limit {med("D", "tpr_harmful") - 0.10:.2f}) ' + ('PASS' if catches else 'fail'),
                          'YES' if q2[x][task] else 'no'])
        md += ['Question 2: the trade-off\n', a3.table(['encoder', 'nov_fpr', 'tpr_harmful', 'resolves here'], lines), '']

        lines = [[f'{p}ga - {p}g'] + [fmt(diff_cell(col(p + 'ga', m), col(p + 'g', m)))
                                       for m in ('cf_auc', 'nat_auc_mild', 'nov_fpr', 'tpr_harmful')] for p in 'CD']
        md += ['Question 3: adding the action\n', a3.table(['contrast', 'cf_auc', 'nat_auc_mild', 'nov_fpr', 'tpr_harmful'], lines), '']

        lines = []
        for p, latent in (('C', 'E'), ('D', 'F')):
            cells = [diff_cell(col(p + 'g', m), col(latent + 'g', m)) for m in ('cf_auc', 'nat_auc_mild', 'nov_fpr')]
            q4[p][task] = cells[0][0] > 0 and cells[0][1] > 0
            before = [diff_cell(col(p, m), col(latent, m)) for m in ('cf_auc', 'nat_auc_mild', 'nov_fpr')]
            lines.append([f'{p}g - {latent}g (ordered)'] + [fmt(c) for c in cells])
            lines.append([f'{p} - {latent} (average, Exp. 3)'] + [fmt(c) for c in before])
        md += ['Question 4: residual against latent transition\n', a3.table(['contrast', 'cf_auc', 'nat_auc_mild', 'nov_fpr'], lines), '']

    md.append('## Verdicts\n')
    complete = len(tasks) == 4
    for p in 'CD':
        n = sum(q1[p].get(t, False) for t in NOT_CEILING)
        hc_ok = q1_hc[p] is not None and q1_hc[p] >= -0.01
        md.append(f'- **Question 1, pairing {p}**: both conditions hold in {n} of 3 tasks not at ceiling '
                  f'({", ".join(a3.SHORT[t] for t in NOT_CEILING if q1[p].get(t)) or "none"}); HalfCheetah difference '
                  f'{q1_hc[p] if q1_hc[p] is None else format(q1_hc[p], "+.2f")}. Overall: '
                  f'{"order IMPROVES extraction" if n >= 2 and hc_ok else "order does not improve extraction"}.')
    for x in CANDIDATES:
        n = sum(q2[x].values())
        md.append(f'- **Question 2, {LABEL[x]}**: resolves the trade-off in {n} of {len(tasks)} tasks '
                  f'({", ".join(a3.SHORT[t] for t in tasks if q2[x][t]) or "none"}). Overall: {"RESOLVES" if n >= 3 else "does not resolve"}.')
    for p in 'CD':
        n = sum(q4[p].values())
        md.append(f'- **Question 4, pairing {p}**: residual beats latent transition with ordered encoders in {n} of {len(tasks)} tasks '
                  f'({", ".join(a3.SHORT[t] for t in tasks if q4[p][t]) or "none"}). Overall: {"advantage SURVIVES" if n >= 3 else "advantage does not survive"}.')
    if not complete or len(infos) < 40:
        md.append(f'\n**Incomplete: {len(infos)} of 40 agents. Verdicts are provisional.**')
    with open(os.path.join(OUT, 'exp5_tables.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')

    worst = max(i['repro'] for i in infos)
    lines = [f'agents analysed: {len(infos)} of 40',
             f'training steps: {sorted({i["steps"] for i in infos})}',
             f'Dx reproduces Experiment 3 stored D (seed 0): max |diff| over agents {worst:.2e} {"PASS" if worst < 1e-5 else "FAIL"}']
    with open(os.path.join(OUT, 'exp5_checks.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print('\n'.join(md[md.index('## Verdicts\n'):]))


if __name__ == '__main__':
    main()
