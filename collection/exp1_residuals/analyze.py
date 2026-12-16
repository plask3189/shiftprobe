"""Experiment 1, analysis: do prediction residuals identify physics changes, beyond state novelty?

Reads exp1_residuals/out/probes/<task>+<seed>.npz (run.py). Per agent, factor and level it forms the
cells of the 2 x 2 design from one-step matched probes:

    A   nominal-rollout test states,        nominal step
    B   the same states and actions,        changed step      (physics effect, familiar states)
    Cs  states from the changed-physics rollout, nominal step (novelty that a physics change causes)
    D   the same states and actions,        changed step      (physics effect, unfamiliar states)
    Cn  states from action-noise rollouts on nominal physics, nominal step (novelty with no change)
    Dn  the same states and actions,        changed step

The residual is d = ||(e - mu) / sigma|| / sqrt(512). Everything is computed per transition and per
window (the mean of d over a segment of 20 consecutive steps). Detection threshold: the 95th percentile
of d over the agent's calibration episodes, so the designed false-positive rate is 5%.

Humanoid under changed mass is analysed twice: 'raw' observations and 'fix' (mass-dependent observation
features divided by the mass factor). All other cases have one variant.

Writes, in exp1_residuals/out/: exp1_per_agent.csv, exp1_summary.csv (median over agents), exp1_tables.md,
exp1_checks.txt, and figures/proposal_v3/fig_exp1_auroc.{pdf,png}.

Usage (from DR.Q/):
    .venv/bin/python -W ignore exp1_residuals/analyze.py
"""
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
OUT = os.path.join(ROOT, 'exp1_residuals', 'out')
TASKS = ['Gym-Humanoid-v4', 'Gym-Walker2d-v4', 'Gym-HalfCheetah-v4', 'Gym-Ant-v4']
SHORT = {t: t.replace('Gym-', '').replace('-v4', '') for t in TASKS}
FACTORS = ['mass', 'friction', 'gravity']
FACTOR_CODE = {'nominal': 0, 'mass': 1, 'friction': 2, 'gravity': 3}
SEG_LEN = 20
SCALES = ('step', 'window')


def auroc(pos, neg):
    """Probability that a random positive scores above a random negative (ties count half)."""
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    ranks = rankdata(np.concatenate([pos, neg]))
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def novelty_baseline(ood, d, bins=15):
    """Monotone-in-rank baseline: the median residual of nominal-physics probes at each novelty level."""
    edges = np.quantile(ood, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, ood, side='right') - 1, 0, bins - 1)
    xs = np.array([np.median(ood[idx == b]) for b in range(bins) if (idx == b).any()])
    ys = np.array([np.median(d[idx == b]) for b in range(bins) if (idx == b).any()])
    return lambda q: np.interp(q, xs, ys)


def analyse_agent(path):
    z = np.load(path)
    task, seed = os.path.basename(path)[:-4].split('+')
    variants = ['raw', 'fix'] if task == 'Gym-Humanoid-v4' else ['raw']
    src, sf, sl = z['source'], z['step_factor'], z['step_level']
    srcf, srcl = z['src_factor'], z['src_level']
    seg_key = src * 100000 + srcf * 10000 + np.round(srcl * 100).astype(int) * 100 + z['seg']
    d_cal = z['d_cal']
    thr = {'step': np.quantile(d_cal, 0.95),
           'window': np.quantile(d_cal[:len(d_cal) // SEG_LEN * SEG_LEN].reshape(-1, SEG_LEN).mean(axis=1), 0.95)}
    nominal_step = sf == 0
    rows = []
    for variant in variants:
        d_all, ood_all = (z['d'], z['ood']) if variant == 'raw' else (z['d_fix'], z['ood_fix'])
        baseline = novelty_baseline(ood_all[nominal_step], d_all[nominal_step])
        r_all = d_all / baseline(ood_all)
        rho_nominal = spearmanr(ood_all[nominal_step], d_all[nominal_step])[0]

        def cell(mask):
            """Per-transition and per-window arrays of one cell."""
            order = np.flatnonzero(mask)
            keys = seg_key[order]
            uniq, inverse = np.unique(keys, return_inverse=True)
            count = np.bincount(inverse)
            out = {}
            for name, arr in (('d', d_all), ('ood', ood_all), ('r', r_all)):
                out[name] = {'step': arr[order], 'window': np.bincount(inverse, weights=arr[order]) / count}
            return out

        a = cell((src == 0) & nominal_step)
        cn = {sd: cell((src == code) & nominal_step) for sd, code in ((0.1, 1), (0.3, 2))}
        cn_all = cell(((src == 1) | (src == 2)) & nominal_step)
        for factor in FACTORS:
            f = FACTOR_CODE[factor]
            if variant == 'fix' and factor != 'mass':
                continue
            for level in np.unique(sl[sf == f]):
                step_here = (sf == f) & (sl == level)
                from_here = (src == 3) & (srcf == f) & (srcl == level)
                b = cell((src == 0) & step_here)
                dn = cell(((src == 1) | (src == 2)) & step_here)
                cs = cell(from_here & nominal_step)
                dd = cell(from_here & step_here)
                row = {'task': task, 'seed': int(seed), 'variant': variant, 'factor': factor, 'level': float(level),
                       'rho_d_ood_nominal_physics': rho_nominal,
                       'rho_d_ood_changed_physics': spearmanr(ood_all[step_here], d_all[step_here])[0],
                       'ood_A': np.median(a['ood']['step']), 'ood_Cs': np.median(cs['ood']['step']),
                       'ood_Cn0.1': np.median(cn[0.1]['ood']['step']), 'ood_Cn0.3': np.median(cn[0.3]['ood']['step'])}
                med_a = np.median(a['d']['step'])
                for name, c in (('B', b), ('Cs', cs), ('D', dd), ('Cn0.1', cn[0.1]), ('Cn0.3', cn[0.3]), ('Dn', dn)):
                    row[f'ratio_{name}'] = np.median(c['d']['step']) / med_a
                row['paired_B_gt_A'] = np.mean(b['d']['step'] > a['d']['step'])
                row['paired_D_gt_Cs'] = np.mean(dd['d']['step'] > cs['d']['step'])
                row['paired_ratio_B_A'] = np.median(b['d']['step'] / a['d']['step'])
                row['paired_ratio_D_Cs'] = np.median(dd['d']['step'] / cs['d']['step'])
                for scale in SCALES:
                    g = lambda c, key='d': c[key][scale]  # noqa: E731
                    row[f'auroc_B_vs_A_{scale}'] = auroc(g(b), g(a))            # physics, familiar states
                    row[f'auroc_D_vs_Cs_{scale}'] = auroc(g(dd), g(cs))         # physics, unfamiliar states
                    row[f'auroc_Dn_vs_Cn_{scale}'] = auroc(g(dn), g(cn_all))    # physics, noise states
                    row[f'auroc_Cs_vs_A_{scale}'] = auroc(g(cs), g(a))          # novelty only (shift-induced)
                    row[f'auroc_Cn0.1_vs_A_{scale}'] = auroc(g(cn[0.1]), g(a))  # novelty only (noise)
                    row[f'auroc_Cn0.3_vs_A_{scale}'] = auroc(g(cn[0.3]), g(a))
                    row[f'auroc_D_vs_A_{scale}'] = auroc(g(dd), g(a))           # naive: both differ
                    row[f'auroc_ood_D_vs_A_{scale}'] = auroc(g(dd, 'ood'), g(a, 'ood'))
                    row[f'auroc_resid_D_vs_A_{scale}'] = auroc(g(dd, 'r'), g(a, 'r'))
                    changed = np.concatenate([g(b, 'r'), g(dd, 'r'), g(dn, 'r')])
                    unchanged = np.concatenate([g(a, 'r'), g(cs, 'r'), g(cn_all, 'r')])
                    row[f'auroc_resid_changed_vs_nominal_{scale}'] = auroc(changed, unchanged)
                    row[f'auroc_d_changed_vs_nominal_{scale}'] = auroc(
                        np.concatenate([g(b), g(dd), g(dn)]), np.concatenate([g(a), g(cs), g(cn_all)]))
                    row[f'auroc_ood_changed_vs_nominal_{scale}'] = auroc(
                        np.concatenate([g(b, 'ood'), g(dd, 'ood'), g(dn, 'ood')]),
                        np.concatenate([g(a, 'ood'), g(cs, 'ood'), g(cn_all, 'ood')]))
                    for name, c in (('A', a), ('Cn0.1', cn[0.1]), ('Cn0.3', cn[0.3]), ('Cs', cs)):
                        row[f'fpr_{name}_{scale}'] = np.mean(g(c) > thr[scale])
                    for name, c in (('B', b), ('D', dd), ('Dn', dn)):
                        row[f'tpr_{name}_{scale}'] = np.mean(g(c) > thr[scale])
                rows.append(row)
    return rows, json.loads(str(z['checks'])), json.loads(str(z['rollouts']))


def med(rows, key):
    values = [r[key] for r in rows if not np.isnan(r[key])]
    return np.median(values) if values else np.nan


def table(header, lines):
    return ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)] + ['| ' + ' | '.join(l) + ' |' for l in lines]


def main():
    paths = sorted(glob.glob(os.path.join(OUT, 'probes', '*.npz')))
    per_agent, checks, returns = [], [], {}
    for path in paths:
        rows, check, rollouts = analyse_agent(path)
        per_agent += rows
        task, seed = os.path.basename(path)[:-4].split('+')
        checks.append((task, int(seed), check))
        returns[(task, int(seed))] = [r for r in rollouts if r['source'] == 'nominal']
    keys = list(per_agent[0])
    with open(os.path.join(OUT, 'exp1_per_agent.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(per_agent)

    groups = {}
    for r in per_agent:
        groups.setdefault((r['task'], r['variant'], r['factor'], r['level']), []).append(r)
    metric_keys = [k for k in keys if k not in ('task', 'seed', 'variant', 'factor', 'level')]
    summary = []
    for (task, variant, factor, level), rows in sorted(
            groups.items(), key=lambda kv: (TASKS.index(kv[0][0]), kv[0][1], FACTORS.index(kv[0][2]), kv[0][3])):
        row = {'task': task, 'variant': variant, 'factor': factor, 'level': level, 'n_agents': len(rows)}
        row.update({k: med(rows, k) for k in metric_keys})
        for k in ('auroc_B_vs_A_window', 'auroc_D_vs_Cs_window'):
            row[k + '_n_above_half'] = sum(r[k] > 0.5 for r in rows)
        summary.append(row)
    with open(os.path.join(OUT, 'exp1_summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    # ---- checks
    stored = {}
    with open(os.path.join('results', 'robustness_sharp.csv'), newline='') as f:
        for r in csv.DictReader(f):
            if r['fall_rule'] in ('on', 'none') and r['factor'] == 'nominal':
                stored[(r['task'], int(r['seed']), int(r['episode']))] = float(r['return'])
    compared = identical = 0
    for (task, seed), rolls in returns.items():
        for r in rolls:
            if (task, seed, r['episode']) in stored:
                compared += 1
                identical += r['ret'] == stored[(task, seed, r['episode'])]
    worst = max(c['replay_max_abs_diff'] for _, _, c in checks)
    warnings = sum(c['warnings'] for _, _, c in checks)
    fpr_a = [r['fpr_A_step'] for r in per_agent]
    lines = [f'agents analysed: {len(paths)}',
             f'1. nominal returns identical to results/robustness_sharp.csv: {identical} of {compared} episodes '
             f'{"PASS" if compared and identical == compared else "FAIL"}',
             f'2. probes under the source physics reproduce the recorded next observation: max |diff| {worst:.3g} '
             f'{"PASS" if worst == 0 else "FAIL"}',
             f'3. MuJoCo simulation warnings during rollouts: {warnings} {"PASS" if warnings == 0 else "NOTE"}',
             f'4. false-positive rate on held-out nominal transitions (designed 5%): median {np.median(fpr_a):.1%}, '
             f'range {min(fpr_a):.1%} to {max(fpr_a):.1%}']
    with open(os.path.join(OUT, 'exp1_checks.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    # ---- tables
    def rows_for(task, factor, variant):
        return [s for s in summary if s['task'] == task and s['factor'] == factor and s['variant'] == variant]

    def cases():
        for task in TASKS:
            for factor in FACTORS:
                for variant in (['fix', 'raw'] if task == 'Gym-Humanoid-v4' and factor == 'mass' else ['raw']):
                    label = SHORT[task] + (f' ({variant})' if task == 'Gym-Humanoid-v4' and factor == 'mass' else '')
                    yield label, factor, rows_for(task, factor, variant)

    levels = sorted({s['level'] for s in summary})
    head = ['Task', 'Factor'] + [f'×{lv:g}' for lv in levels]
    md = ['# Experiment 1: do prediction residuals identify physics changes?', '',
          f'Written by exp1_residuals/analyze.py from {len(paths)} agents. Medians over the agents of a task. '
          'Windows are 20 consecutive steps. Cells: A nominal states, nominal step; B the same states, changed step; '
          'Cs states from the changed-physics rollout, nominal step; D the same states, changed step; '
          'Cn states from action-noise rollouts on nominal physics, nominal step.', '']

    def block(title, note, key, fmt):
        md.extend([f'## {title}', '', note, ''])
        md.extend(table(head, [[label, factor] + [fmt(next(s[key] for s in rows if s['level'] == lv)) for lv in levels]
                               for label, factor, rows in cases()]))
        md.append('')

    two = lambda v: f'{v:.2f}' if v < 1000 else '>1000'    # noqa: E731
    pct = lambda v: f'{v:.0%}'    # noqa: E731
    block('Table 1a. Residual on familiar states under changed physics (B / A)',
          'Median residual of B divided by median residual of A. 1.00 means the physics change is invisible in one step.',
          'ratio_B', two)
    block('Table 1b. Residual on shift-induced states under nominal physics (Cs / A)',
          'Novelty alone: the states a physics change leads to, stepped with nominal physics.', 'ratio_Cs', two)
    block('Table 1c. Residual in the changed-physics rollout (D / A)',
          'What a deployed agent sees: changed physics and the states it leads to.', 'ratio_D', two)
    block('Table 2a. AUROC, physics change on familiar states (B vs A), windows',
          'Same states and actions; only the transition function differs. 0.50 is chance.', 'auroc_B_vs_A_window', two)
    block('Table 2b. AUROC, physics change on unfamiliar states (D vs Cs), windows',
          'Same states and actions from the changed-physics rollout; only the transition function differs.',
          'auroc_D_vs_Cs_window', two)
    block('Table 2c. AUROC, novelty alone (Cs vs A), windows',
          'Physics nominal in both; only the states differ. Above 0.50 means novelty raises the residual.',
          'auroc_Cs_vs_A_window', two)
    block('Table 2d. AUROC, changed-physics rollout against nominal rollout (D vs A), windows',
          'The unmatched comparison used in earlier phases: physics and states both differ.', 'auroc_D_vs_A_window', two)
    block('Table 2e. The same comparison (D vs A) using the state-novelty score alone, windows',
          'If this is as high as Table 2d, novelty explains the detection.', 'auroc_ood_D_vs_A_window', two)
    block('Table 2f. AUROC per transition, physics change on familiar states (B vs A)', 'As Table 2a, single steps.',
          'auroc_B_vs_A_step', two)
    block('Table 3a. Detection rate on familiar states under changed physics (B), windows',
          'Share of windows above the 5% threshold.', 'tpr_B_window', pct)
    block('Table 3b. Detection rate in the changed-physics rollout (D), windows', '', 'tpr_D_window', pct)
    block('Table 3c. False-positive rate on shift-induced states under nominal physics (Cs), windows',
          'Nominal physics, so every alarm is false.', 'fpr_Cs_window', pct)
    block('Table 4. Residual beyond novelty: AUROC of the residual divided by its novelty baseline, all changed-step '
          'probes against all nominal-step probes, windows',
          'The baseline is the median residual of nominal-physics probes at the same novelty score.',
          'auroc_resid_changed_vs_nominal_window', two)

    md.extend(['## Table 5. Novelty with no physics change (action-noise rollouts, nominal physics)', '',
               'Per task, median over agents. False-positive rates are shares of windows above the 5% threshold.', ''])
    lines = []
    for task in TASKS:
        rows = [r for r in per_agent if r['task'] == task and r['variant'] == 'raw' and r['factor'] == 'friction'
                and r['level'] == levels[0]]   # these columns do not depend on factor or level
        lines.append([SHORT[task], pct(med(rows, 'fpr_A_window')), two(med(rows, 'ood_A')),
                      two(med(rows, 'ood_Cn0.1')), two(med(rows, 'ratio_Cn0.1')), pct(med(rows, 'fpr_Cn0.1_window')),
                      two(med(rows, 'ood_Cn0.3')), two(med(rows, 'ratio_Cn0.3')), pct(med(rows, 'fpr_Cn0.3_window')),
                      two(med(rows, 'rho_d_ood_nominal_physics'))])
    md.extend(table(['Task', 'FPR, A', 'novelty, A', 'novelty, noise 0.1', 'residual / A', 'FPR',
                     'novelty, noise 0.3', 'residual / A', 'FPR', 'Spearman(residual, novelty), nominal physics'], lines))
    md.append('')
    with open(os.path.join(OUT, 'exp1_tables.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')
    print('wrote', os.path.join(OUT, 'exp1_tables.md'))
    figure(per_agent, levels)


def figure(per_agent, levels):
    import make_proposal_figures as base
    from make_proposal_figures import AXIS, FACTOR_TITLE, INK, INK_MUTED, INK_SECONDARY, SURFACE, WIDTH
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    base.OUTDIR = os.path.join('figures', 'proposal_v3')
    base.setup_style()
    plt = base.plt
    series = [('auroc_B_vs_A_window', '#2a78d6', 'o', '-', 'physics change, familiar states (B vs A)'),
              ('auroc_D_vs_Cs_window', '#eb6834', 's', '-', 'physics change, unfamiliar states (D vs Cs)'),
              ('auroc_Cs_vs_A_window', INK_MUTED, '^', (0, (4, 2)), 'state novelty alone, nominal physics (Cs vs A)')]
    fig, axes = plt.subplots(len(TASKS), len(FACTORS), figsize=(WIDTH, 6.8), sharex=True, sharey=True)
    for i, task in enumerate(TASKS):
        for j, factor in enumerate(FACTORS):
            ax = axes[i][j]
            base.style_axis(ax)
            variant = 'fix' if task == 'Gym-Humanoid-v4' and factor == 'mass' else 'raw'
            rows = [r for r in per_agent if r['task'] == task and r['factor'] == factor and r['variant'] == variant]
            ax.axhline(0.5, color=INK_SECONDARY, linewidth=0.8, linestyle=(0, (2, 2)), zorder=2)
            ax.axvline(1, color=AXIS, linewidth=0.8, zorder=1)
            for key, color, marker, style, _ in series:
                for side in (lambda lv: lv < 1, lambda lv: lv > 1):
                    xs = [lv for lv in levels if side(lv)]
                    vals = [[r[key] for r in rows if r['level'] == lv and not np.isnan(r[key])] for lv in xs]
                    ax.fill_between(xs, [np.quantile(v, 0.25) for v in vals], [np.quantile(v, 0.75) for v in vals],
                                    color=color, alpha=0.13, linewidth=0, zorder=2)
                    ax.plot(xs, [np.median(v) for v in vals], color=color, linewidth=1.5, linestyle=style, marker=marker,
                            markersize=3.6, markeredgecolor=SURFACE, markeredgewidth=0.5, zorder=3)
            ax.set_xscale('log')
            ax.set_xlim(0.45, 2.2)
            ax.set_ylim(0.38, 1.03)
            ax.xaxis.set_major_locator(FixedLocator([0.5, 0.75, 1, 1.5, 2]))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'×{v:g}'))
            ax.yaxis.set_major_locator(FixedLocator([0.5, 0.75, 1.0]))
            if i == 0:
                base.panel_title(ax, FACTOR_TITLE[factor])
            if j == 0:
                ax.set_ylabel(SHORT[task], color=INK, fontweight='bold')
    fig.supylabel('AUROC over 20-step windows (0.5 = chance)', fontsize=8, color=INK_SECONDARY, x=0.005)
    fig.supxlabel('Multiplier on the nominal value (log scale)', fontsize=8, color=INK_SECONDARY)
    key = [Line2D([], [], color=c, linewidth=1.5, linestyle=s, marker=m, markersize=4, markeredgecolor=SURFACE,
                  markeredgewidth=0.5, label=label) for _, c, m, s, label in series]
    fig.legend(handles=key, loc='upper center', ncol=1, frameon=False, labelcolor=INK_SECONDARY, handletextpad=0.6)
    fig.tight_layout(rect=(0.01, 0, 1, 0.915), w_pad=1.0, h_pad=0.9)
    base.save(fig, 'fig_exp1_auroc')


if __name__ == '__main__':
    main()
