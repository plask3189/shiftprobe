"""Experiment 2 analysis: single residuals against 5-, 10- and 20-step residual histories.

Reads exp2_histories/out/data/<task>+<seed>.npz (run.py). Three parts.

A. Matched probes (the Experiment 1 design), per history length k and summary (size, direction):
   AUROC of changed against nominal step physics on the same states and actions (B vs A on familiar
   states, D vs Cs on states a physics change leads to), and the rate at which a detector with a 5%
   false-positive rate on calibration data fires under NOMINAL physics on unfamiliar states.

B. Online detection on whole episodes. Threshold per agent and detector: the largest value the
   trailing-k summary takes in the 10 calibration episodes (so about 1 in 11 held-out nominal episodes
   is expected to raise an alarm). Alarm step = first step above the threshold. For episodes that end
   in a fall, lead time = fall step - alarm step.

C. The residual in the 100 steps before a fall, for falls under changed physics and for falls caused
   by action noise on nominal physics.

Humanoid under changed mass uses the 'fix' quantities (observation leak removed), as in Experiment 1.

Writes exp2_histories/out/exp2_matched.csv, exp2_episodes.csv, exp2_tables.md, exp2_checks.txt and
figures/proposal_v3/fig_exp2_history_auroc and fig_exp2_fall_aligned (.pdf, .png).

Usage (from DR.Q/):
    .venv/bin/python -W ignore exp2_histories/analyze.py
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

OUT = os.path.join(ROOT, 'exp2_histories', 'out')
TASKS = ['Gym-Humanoid-v4', 'Gym-Walker2d-v4', 'Gym-HalfCheetah-v4', 'Gym-Ant-v4']
SHORT = {t: t.replace('Gym-', '').replace('-v4', '') for t in TASKS}
FACTORS = ['mass', 'friction', 'gravity']
FACTOR_CODE = {'nominal': 0, 'mass': 1, 'friction': 2, 'gravity': 3}
SRC = {'nominal_test': 0, 'noise_0.1': 1, 'noise_0.3': 2, 'noise_0.5': 4, 'shifted': 3}
KS = [1, 5, 10, 20]
DETECTORS = [('size', 1)] + [(stat, k) for k in KS[1:] for stat in ('size', 'dir')]
ALIGN = 100          # steps before a fall
MIN_STEPS = 150      # episodes at least this long enter the fall-aligned average


def auroc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    ranks = rankdata(np.concatenate([pos, neg]))
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def trace_key(stat, k, fix):
    return 'tr_d' + fix if k == 1 else f'tr_{stat}{k}{fix}'


def analyse_agent(path):
    task, seed = os.path.basename(path)[:-4].split('+')
    z = np.load(path)
    episodes = json.loads(str(z['episodes']))
    offsets = np.concatenate([[0], np.cumsum([ep['steps'] for ep in episodes])])
    humanoid = task == 'Gym-Humanoid-v4'

    def series(i, stat, k):
        ep = episodes[i]
        fix = '_fix' if humanoid and ep['factor'] == 'mass' else ''
        return z[trace_key(stat, k, fix)][offsets[i]:offsets[i + 1]]

    cal = [i for i, ep in enumerate(episodes) if ep['source'] == 'nominal_cal']
    cal_values = {det: np.concatenate([series(i, *det) for i in cal]) for det in DETECTORS}
    cal_values = {det: v[~np.isnan(v)] for det, v in cal_values.items()}
    thr95 = {det: np.quantile(v, 0.95) for det, v in cal_values.items()}
    thr_max = {det: v.max() for det, v in cal_values.items()}
    d_median = float(np.median(cal_values[('size', 1)]))

    # ---- A. matched blocks
    matched = []
    col = {name: z[name] for name in ('source', 'src_factor', 'src_level', 'step_factor', 'step_level', 'k')}

    def cell(stat, k, source, src, step, fix):
        m = ((col['source'] == SRC[source]) & (col['k'] == k)
             & (col['src_factor'] == FACTOR_CODE[src[0]]) & np.isclose(col['src_level'], src[1])
             & (col['step_factor'] == FACTOR_CODE[step[0]]) & np.isclose(col['step_level'], step[1]))
        return z[stat + fix][m]

    nom = ('nominal', 1.0)
    levels = sorted(set(np.round(col['step_level'][col['step_factor'] == 1], 4)))
    for factor in FACTORS:
        fix = '_fix' if humanoid and factor == 'mass' else ''
        for level in levels:
            ch = (factor, level)
            for stat, k in DETECTORS:
                a = cell(stat, k, 'nominal_test', nom, nom, fix)
                b = cell(stat, k, 'nominal_test', nom, ch, fix)
                cs = cell(stat, k, 'shifted', ch, nom, fix)
                d = cell(stat, k, 'shifted', ch, ch, fix)
                cn = cell(stat, k, 'noise_0.3', nom, nom, fix)
                dn = cell(stat, k, 'noise_0.3', nom, ch, fix)
                t = thr95[(stat, k)]
                matched.append({'task': task, 'seed': int(seed), 'factor': factor, 'level': level, 'stat': stat, 'k': k,
                                'auc_B_vs_A': auroc(b, a), 'auc_D_vs_Cs': auroc(d, cs), 'auc_Dn_vs_Cn': auroc(dn, cn),
                                'fpr_A': np.mean(a > t), 'tpr_B': np.mean(b > t), 'fpr_Cs': np.mean(cs > t),
                                'fpr_Cn03': np.mean(cn > t),
                                'fpr_Cn01': np.mean(cell(stat, k, 'noise_0.1', nom, nom, fix) > t),
                                'fpr_Cn05': np.mean(cell(stat, k, 'noise_0.5', nom, nom, fix) > t)})

    # ---- B. online alarms, and C. fall-aligned residuals
    ep_rows, aligned = [], []
    nominal_ret = np.mean([ep['ret'] for ep in episodes if ep['source'].startswith('nominal')])
    for i, ep in enumerate(episodes):
        row = {'task': task, 'seed': int(seed), 'source': ep['source'], 'factor': ep['factor'], 'level': ep['level'],
               'episode': ep['episode'], 'steps': ep['steps'], 'fell': int(ep['terminated']),
               'ret_share': ep['ret'] / nominal_ret}
        for det in DETECTORS:
            above = np.flatnonzero(series(i, *det) > thr_max[det])     # nan compares False
            row[f'alarm_{det[0]}{det[1]}'] = int(above[0]) + 1 if len(above) else -1   # steps taken when it fires
        ep_rows.append(row)
        if ep['terminated'] and ep['steps'] >= MIN_STEPS and ep['source'] != 'nominal_cal':
            group = ep['factor'] if ep['source'] == 'shifted' else ep['source']
            aligned.append((task, int(seed), group, series(i, 'size', 1)[-ALIGN:] / d_median,
                            series(i, 'dir', 10)[-ALIGN:] / float(np.median(cal_values[('dir', 10)]))))
    return matched, ep_rows, aligned, json.loads(str(z['checks']))


def med(values):
    values = [v for v in values if not np.isnan(v)]
    return np.median(values) if values else np.nan


def table(header, lines):
    return '\n'.join(['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
                     + ['| ' + ' | '.join(line) + ' |' for line in lines])


def det_name(det):
    return 'single step' if det[1] == 1 else f'{det[1]} steps, {"size" if det[0] == "size" else "direction"}'


def main():
    paths = sorted(glob.glob(os.path.join(OUT, 'data', '*.npz')))
    matched, ep_rows, aligned, checks = [], [], [], []
    for path in paths:
        m, e, al, c = analyse_agent(path)
        matched += m
        ep_rows += e
        aligned += al
        checks.append((os.path.basename(path), c))
    for name, rows in (('exp2_matched.csv', matched), ('exp2_episodes.csv', ep_rows)):
        with open(os.path.join(OUT, name), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    md = ['# Experiment 2: residual histories\n', f'{len(paths)} agents. Medians over agents and levels unless stated.\n']

    # ---- A
    def pick(key, **where):
        return [r[key] for r in matched if all(r[c] == v for c, v in where.items())]

    for key, title in (('auc_B_vs_A', 'A1. AUROC, changed vs nominal physics on the same familiar states (B vs A)'),
                       ('auc_D_vs_Cs', 'A2. AUROC, changed vs nominal physics on states a physics change leads to (D vs Cs)')):
        lines = []
        for task in TASKS:
            for factor in FACTORS:
                lines.append([SHORT[task], factor] + [f'{med(pick(key, task=task, factor=factor, stat=s, k=k)):.2f}'
                                                      for s, k in DETECTORS])
        lines.append(['all', 'all'] + [f'{med(pick(key, stat=s, k=k)):.2f}' for s, k in DETECTORS])
        md += [f'## {title}\n', table(['task', 'factor'] + [det_name(d) for d in DETECTORS], lines), '']

    lines = []
    for det in DETECTORS:
        s, k = det
        cases = defaultdict(dict)
        for r in matched:
            if r['stat'] == s and r['k'] == k:
                cases[(r['task'], r['factor'], r['level'])][r['seed']] = r['auc_B_vs_A']
        case_med = np.array([med(list(v.values())) for v in cases.values()])
        lines.append([det_name(det), f'{np.mean(case_med >= 0.8):.0%}', f'{np.mean(case_med >= 0.95):.0%}',
                      f'{np.mean(case_med <= 0.6):.0%}'])
    md += ['## A3. Share of the 84 task x factor x level cases by matched AUROC (B vs A, median agent)\n',
           table(['detector', 'AUROC >= 0.8', 'AUROC >= 0.95', 'AUROC <= 0.6'], lines), '']

    lines = []
    for task in TASKS:
        for det in DETECTORS:
            s, k = det
            lines.append([SHORT[task], det_name(det)] + [f'{med(pick(c, task=task, stat=s, k=k)):.0%}' for c in
                                                         ('fpr_A', 'fpr_Cn01', 'fpr_Cn03', 'fpr_Cn05', 'fpr_Cs', 'tpr_B')])
    md += ['## A4. Detector calibrated to 5% false positives: how often it fires\n',
           'Columns 3-7 are NOMINAL step physics (every firing is a false positive); the last column is changed '
           'physics on familiar states (true positives).\n',
           table(['task', 'detector', 'held-out nominal', 'action noise 0.1', 'action noise 0.3', 'action noise 0.5',
                  'states from changed physics', 'changed physics, familiar states'], lines), '']

    # ---- B
    def eps(**where):
        return [r for r in ep_rows if all(r[c] == v for c, v in where.items())]

    lines, lead_summary = [], {}
    for task in TASKS:
        for det in DETECTORS:
            key = f'alarm_{det[0]}{det[1]}'

            def share(rows):
                return f'{np.mean([r[key] > 0 for r in rows]):.0%}' if rows else '-'

            shifted = eps(task=task, source='shifted')
            falls = [r for r in shifted if r['fell']]
            survived = [r for r in shifted if not r['fell']]
            leads = [r['steps'] - r[key] if r[key] > 0 else np.nan for r in falls]
            warned = [l for l in leads if not np.isnan(l)]
            lead_summary[(task, det)] = (len(falls), len(warned), np.median(warned) if warned else np.nan)
            lines.append([SHORT[task], det_name(det), share(eps(task=task, source='nominal_test')),
                          share(eps(task=task, source='noise_0.1')), share(eps(task=task, source='noise_0.3')),
                          share(eps(task=task, source='noise_0.5')), share(survived),
                          f'{len(warned)} of {len(falls)}' if falls else '-',
                          f'{np.median(warned):.0f}' if warned else '-',
                          f'{np.mean([l >= 20 for l in leads]):.0%}' if falls else '-',
                          f'{np.median([r[key] for r in falls if r[key] > 0]):.0f}' if warned else '-',
                          f'{np.median([r["steps"] for r in falls]):.0f}' if falls else '-'])
    md += ['## B. Online detection on whole episodes\n',
           'Threshold: the largest value in the 10 calibration episodes. Columns 3-6 are nominal physics (false '
           'alarms). "Survived" = changed-physics episodes that did not fall. Lead = fall step minus alarm step, '
           'over falls that were preceded by an alarm.\n',
           table(['task', 'detector', 'alarm: held-out nominal', 'alarm: noise 0.1', 'alarm: noise 0.3',
                  'alarm: noise 0.5', 'alarm: changed physics, survived', 'falls warned', 'median lead (steps)',
                  'falls with lead >= 20', 'median alarm step', 'median fall step'], lines), '']

    # per factor, single step vs 10-step direction
    lines = []
    for task in TASKS:
        for factor in FACTORS:
            for level in sorted({r['level'] for r in eps(task=task, source='shifted', factor=factor)}):
                rows = eps(task=task, source='shifted', factor=factor, level=level)
                lines.append([SHORT[task], factor, f'x{level:g}', f'{np.mean([r["fell"] for r in rows]):.0%}',
                              f'{np.median([r["ret_share"] for r in rows]):.0%}']
                             + [f'{np.mean([r[f"alarm_{s}{k}"] > 0 for r in rows]):.0%}' for s, k in DETECTORS])
    md += ['## B2. Share of changed-physics episodes with an alarm, by level\n',
           table(['task', 'factor', 'level', 'fell', 'median return share'] + [det_name(d) for d in DETECTORS], lines),
           '']

    # ---- C
    groups = defaultdict(list)
    for task, seed, group, d, v in aligned:
        if len(d) == ALIGN:
            groups[(task, 'changed physics' if group in FACTORS else group)].append((d, v))
            if group in FACTORS:
                groups[(task, group)].append((d, v))
    lines = []
    marks = [100, 50, 20, 10, 5, 2, 1]
    for (task, group), items in sorted(groups.items(), key=lambda kv: (TASKS.index(kv[0][0]), kv[0][1])):
        d = np.stack([i[0] for i in items])
        lines.append([SHORT[task], group, str(len(d))] + [f'{np.median(d[:, -m]):.2f}' for m in marks])
    md += ['## C. Single-step residual before a fall (multiples of the nominal median; median over falls)\n',
           f'Falls in episodes of at least {MIN_STEPS} steps. Columns: steps before the terminating step.\n',
           table(['task', 'cause of fall', 'falls'] + [f'-{m}' for m in marks], lines), '']

    with open(os.path.join(OUT, 'exp2_tables.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')

    worst = max(c['replay_max_abs_diff'] for _, c in checks)
    warnings = sum(c['warnings'] for _, c in checks)
    held = [np.mean([r['alarm_size1'] > 0 for r in eps(task=t, source='nominal_test')]) for t in TASKS]
    with open(os.path.join(OUT, 'exp2_checks.txt'), 'w') as f:
        f.write(f'agents: {len(paths)}\nreplay max |diff|: {worst}\nsimulator warnings: {warnings}\n'
                f'held-out nominal episodes with a single-step alarm, per task: {held} (expected about 1/11)\n'
                f'median held-out FPR at the 5% threshold, single step: {med(pick("fpr_A", stat="size", k=1)):.3f}\n')
    print(open(os.path.join(OUT, 'exp2_checks.txt')).read())
    figures(matched, groups)


def figures(matched, groups):
    import make_proposal_figures as base
    from make_proposal_figures import INK, INK_MUTED, INK_SECONDARY, NAME, SURFACE, WIDTH
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    base.OUTDIR = os.path.join('figures', 'proposal_v3')
    base.setup_style()
    plt = base.plt
    fcolor = {'mass': '#6250d6', 'friction': '#eb6834', 'gravity': '#1baf7a'}
    fmarker = {'mass': 'o', 'friction': 's', 'gravity': '^'}
    ftitle = {'mass': 'Body mass', 'friction': 'Ground friction', 'gravity': 'Gravity'}

    # ---- AUROC against history length
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.7), sharey=True)
    for ax, task in zip(axes, TASKS):
        base.style_axis(ax)
        ax.set_title(NAME[task], loc='left', color=INK, fontweight='bold', pad=5)
        ax.axhline(0.5, color=INK_SECONDARY, linewidth=0.8, linestyle=(0, (3, 2)), zorder=2)
        for factor in FACTORS:
            for stat, style in (('size', '-'), ('dir', (0, (1.2, 1.6)))):
                y = [med([r['auc_B_vs_A'] for r in matched if r['task'] == task and r['factor'] == factor
                          and r['k'] == k and r['stat'] == ('size' if k == 1 else stat)]) for k in KS]
                ax.plot(range(len(KS)), y, color=fcolor[factor], linewidth=1.5, linestyle=style, zorder=3)
                ax.plot(range(len(KS)), y, linestyle='', marker=fmarker[factor], markersize=3.8, color=fcolor[factor],
                        markerfacecolor=fcolor[factor] if stat == 'size' else SURFACE, markeredgecolor=fcolor[factor],
                        markeredgewidth=0.9, zorder=4)
        ax.set_xticks(range(len(KS)))
        ax.set_xticklabels([str(k) for k in KS])
        ax.set_xlim(-0.3, len(KS) - 0.7)
        ax.set_ylim(0.42, 1.03)
        ax.yaxis.set_major_locator(FixedLocator([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]))
    axes[0].set_ylabel('Detection AUROC, matched states', color=INK_SECONDARY)
    axes[0].annotate('chance', xy=(len(KS) - 0.75, 0.5), xytext=(0, -3), textcoords='offset points', ha='right',
                     va='top', color=INK_SECONDARY, fontsize=6.5)
    fig.supxlabel('Residual history length (steps)', fontsize=8, color=INK_SECONDARY)
    key = [Line2D([], [], color=fcolor[f], linewidth=1.5, marker=fmarker[f], markersize=4, label=ftitle[f])
           for f in FACTORS]
    key += [Line2D([], [], color=INK_SECONDARY, linewidth=1.5, marker='o', markersize=4, label='average error size'),
            Line2D([], [], color=INK_SECONDARY, linewidth=1.5, linestyle=(0, (1.2, 1.6)), marker='o', markersize=4,
                   markerfacecolor=SURFACE, label='size of the average error')]
    fig.legend(handles=key, loc='upper center', ncol=5, frameon=False, labelcolor=INK_SECONDARY, fontsize=6.8,
               handletextpad=0.5, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=0.8)
    base.save(fig, 'fig_exp2_history_auroc')

    # ---- residual before a fall
    panels = [t for t in TASKS if (t, 'changed physics') in groups]
    fig, axes = plt.subplots(1, len(panels), figsize=(WIDTH, 2.9), sharey=True)
    x = np.arange(-ALIGN + 1, 1)
    noise_group = {t: next((g for g in ('noise_0.5', 'noise_0.3') if len(groups.get((t, g), [])) >= 5), None)
                   for t in panels}
    for ax, task in zip(np.atleast_1d(axes), panels):
        base.style_axis(ax)
        ax.set_title(NAME[task], loc='left', color=INK, fontweight='bold', pad=5)
        ax.axhline(1, color=INK_SECONDARY, linewidth=0.8, linestyle=(0, (3, 2)), zorder=2)
        for factor in FACTORS:
            items = groups.get((task, factor), [])
            if len(items) >= 5:
                d = np.stack([i[0] for i in items])
                ax.fill_between(x, np.quantile(d, 0.25, axis=0), np.quantile(d, 0.75, axis=0), color=fcolor[factor],
                                alpha=0.12, linewidth=0, zorder=2)
                ax.plot(x, np.median(d, axis=0), color=fcolor[factor], linewidth=1.5, zorder=4)
        if noise_group[task]:
            d = np.stack([i[0] for i in groups[(task, noise_group[task])]])
            ax.plot(x, np.median(d, axis=0), color=INK, linewidth=1.3, linestyle=(0, (4, 2)), zorder=5)
        ax.set_yscale('log')
        ax.set_xlim(-ALIGN + 1, 0)
        ax.xaxis.set_major_locator(FixedLocator([-90, -60, -30, 0]))
        ax.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'×{v:g}'))
    np.atleast_1d(axes)[0].set_ylabel('Prediction residual, relative to\nnormal physics (log scale)',
                                      color=INK_SECONDARY)
    fig.supxlabel('Steps before the fall (0 = the step that ends the episode)', fontsize=8, color=INK_SECONDARY)
    key = [Line2D([], [], color=fcolor[f], linewidth=1.5, label=f'fall under changed {ftitle[f].lower()}')
           for f in FACTORS]
    key += [Line2D([], [], color=INK, linewidth=1.3, linestyle=(0, (4, 2)),
                   label='fall under action noise, normal physics'),
            Line2D([], [], color=INK_MUTED, linewidth=5, alpha=0.3, label='middle half of falls')]
    fig.legend(handles=key, loc='upper center', ncol=3, frameon=False, labelcolor=INK_SECONDARY, fontsize=6.8,
               handletextpad=0.6, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.87), w_pad=0.8)
    base.save(fig, 'fig_exp2_fall_aligned')
    print('noise group used per task:', noise_group)


if __name__ == '__main__':
    main()
