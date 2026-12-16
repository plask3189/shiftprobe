"""Experiment 3 analysis: four context encoders (2 x 2: input x pairing) and controls, on held-out physics.

Reads exp3_context/out/data/*.npz (collect.py) and exp3_context/out/runs/*.npz (train.py). Encoders are
frozen; nothing here feeds back into training.

Two hypotheses, reported separately.

H1, transition-effect representation quality
    nat_auc_mild   natural-rollout detection at the mildest held-out levels (x0.85, x1.18); primary.
    nat_auc        natural-rollout detection, all held-out levels: AUROC of held-out-physics windows against
                   held-out nominal windows; score = distance to the centroid of nominal TRAINING windows.
    cf_auc         counterfactual matched-transition detection: the same score on nominal windows whose
                   steps were each replayed under the held-out physics. These are not contiguous
                   changed-physics trajectories.
    factor_acc     which factor changed: logistic probe fitted on training-physics embeddings, accuracy
                   on held-out single-factor settings (chance 1/3).
    compound_top2  share of compound-setting windows whose two highest factor scores are the two
                   changed factors (chance 1/3).
    level_r2_*     how much it changed: ridge probe for log level per factor; R^2 on interpolation and
                   on extrapolation levels.
    effect_r2      ridge probe from the embedding to the first 10 principal components of the effect
                   signature (PCA and probe fitted on training settings); R^2 on held-out settings.
                   effect_r2_compound: compound settings only.

H2, state-novelty invariance (identical nominal physics)
    nov_auc        AUROC of action-noise (sd 0.3) windows against familiar windows, same centroid score.
                   0.5 = the embedding does not move with state novelty.
    nov_probe_auc  the same separation by a logistic probe fitted on half the episodes and tested on
                   the other half: an upper estimate of how much novelty information the embedding holds.
    nov_fpr        share of action-noise windows above a 5% threshold calibrated on held-out nominal episodes (two-fold).

factor_acc and level_r2 favour same-physics pairing by construction; effect_r2 favours effect pairing.

Statistics: each metric is computed per pretrained agent and training seed, averaged over training
seeds within the agent, and compared between encoders as paired differences across agents, separately
for each environment. Windows and physics settings are never treated as replicates.

Writes exp3_context/out/exp3_per_agent.csv, exp3_tables.md, exp3_checks.txt and
figures/proposal_v3/fig_exp3_encoders (.pdf, .png).

Usage (from DR.Q/):
    .venv/bin/python -W ignore exp3_context/analyze.py
"""
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import rankdata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.chdir(ROOT)
import common as cm  # noqa: E402

OUT = os.path.join(ROOT, 'exp3_context', 'out')
TASKS = ['Gym-Humanoid-v4', 'Gym-Walker2d-v4', 'Gym-HalfCheetah-v4', 'Gym-Ant-v4']
SHORT = {t: t.replace('Gym-', '').replace('-v4', '') for t in TASKS}
FACTORS = ['mass', 'friction', 'gravity']
MILD_LEVELS = (0.85, 1.18)      # the mildest held-out levels: the primary detection metric uses only these
ARMS = ['A', 'B', 'C', 'D', 'E', 'F']
ARM_LABEL = {'A': 'A raw, same physics', 'B': 'B raw, similar effect', 'C': 'C residual, same physics',
             'D': 'D residual, similar effect', 'E': 'E latent, same physics', 'F': 'F latent, similar effect',
             'rand-raw': 'untrained, raw', 'rand-resid': 'untrained, residual', 'rand-latent': 'untrained, latent',
             'hand-size': 'average residual size', 'hand-dir': 'size of average residual'}
ENCODERS = ARMS + ['rand-raw', 'rand-resid', 'rand-latent', 'hand-size', 'hand-dir']
H1 = ['nat_auc_mild', 'nat_auc', 'nat_auc_interp', 'nat_auc_extrap', 'nat_auc_compound', 'cf_auc', 'factor_acc', 'compound_top2',
      'level_r2_interp', 'level_r2_extrap', 'effect_r2', 'effect_r2_compound']
H2 = ['nov_auc', 'nov_probe_auc', 'nov_fpr', 'nov_auc_0.1']
EXTRA = ['nominal_fpr', 'nat_tpr']
CONTRASTS = [('D - A', lambda v: v['D'] - v['A']), ('D - B', lambda v: v['D'] - v['B']),
             ('D - C', lambda v: v['D'] - v['C']), ('D - F', lambda v: v['D'] - v['F']),
             ('input: residual - raw', lambda v: (v['C'] + v['D'] - v['A'] - v['B']) / 2),
             ('pairing: effect - same', lambda v: (v['B'] + v['D'] - v['A'] - v['C']) / 2)]


def auroc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    ranks = rankdata(np.concatenate([pos, neg]))
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def metrics(emb_tr, emb_ho, emb_cf, tr, ho):
    """All metrics for one frozen encoder of one agent."""
    out = {}
    ref = (tr['setting'] == 0) & (tr['noise'] == 0)
    centroid = emb_tr[ref].mean(axis=0)
    score = lambda e: np.linalg.norm(e - centroid, axis=-1)
    s_tr, s_ho = score(emb_tr), score(emb_ho)
    familiar = (ho['setting'] == 0) & (ho['noise'] == 0)
    # 5% threshold from held-out nominal episodes, two-fold: calibrate on half the episodes, test on the other half.
    fam_eps = np.unique(ho['episode'][familiar])
    folds = [np.isin(ho['episode'], fam_eps[i::2]) & familiar for i in (0, 1)]
    thresholds = [np.quantile(s_ho[f], 0.95) for f in folds]
    fire = lambda sel: float(np.mean([np.mean(s_ho[sel] > t) for t in thresholds]))

    # H1: detection
    by_kind = {'interp': [], 'extrap': [], 'compound': []}
    cf, tpr, mild = [], [], []
    for j in range(1, len(ho['names'])):
        sel = ho['setting'] == j
        if sel.any():
            by_kind[ho['kinds'][j]].append(auroc(s_ho[sel], s_ho[familiar]))
            tpr.append(fire(sel))
            if len(ho['settings'][j]) == 1 and next(iter(ho['settings'][j].values())) in MILD_LEVELS:
                mild.append(by_kind[ho['kinds'][j]][-1])
        k = int(np.flatnonzero(ho['matched_setting'] == j)[0])
        cf.append(auroc(score(emb_cf[k]), score(emb_cf[0])))
    out['nat_auc'] = np.mean(sum(by_kind.values(), []))
    out['nat_auc_mild'] = np.mean(mild) if mild else np.nan
    for kind, values in by_kind.items():
        out[f'nat_auc_{kind}'] = np.mean(values)
    out['cf_auc'] = np.mean(cf)
    out['nat_tpr'] = np.mean(tpr)
    out['nominal_fpr'] = float(np.mean([np.mean(s_ho[folds[1 - i]] > thresholds[i]) for i in (0, 1)]))

    # H1: which factor, how much
    tr_factor = np.array([-1 if not s or len(s) > 1 else FACTORS.index(next(iter(s))) for s in tr['settings']])
    tr_level = np.array([1.0 if not s else next(iter(s.values())) for s in tr['settings']])
    ho_factor = np.array([-1 if len(s) != 1 else FACTORS.index(next(iter(s))) for s in ho['settings']])
    ho_level = np.array([1.0 if len(s) != 1 else next(iter(s.values())) for s in ho['settings']])
    single_tr = tr_factor[tr['setting']] >= 0
    probe = cm.logistic_fit(emb_tr[single_tr], tr_factor[tr['setting'][single_tr]], len(FACTORS))
    single_ho = ho_factor[ho['setting']] >= 0
    out['factor_acc'] = np.mean(probe(emb_ho[single_ho]).argmax(axis=1) == ho_factor[ho['setting'][single_ho]])
    hits = []
    for j, s in enumerate(ho['settings']):
        sel = ho['setting'] == j
        if len(s) == 2 and sel.any():
            top2 = np.argsort(-probe(emb_ho[sel]), axis=1)[:, :2]
            want = sorted(FACTORS.index(f) for f in s)
            hits.append(np.mean([sorted(row) == want for row in top2]))
    out['compound_top2'] = np.mean(hits) if hits else np.nan
    r2 = {'interp': [], 'extrap': []}
    for f in range(len(FACTORS)):
        fit = (tr_factor[tr['setting']] == f) | ref
        y = np.log(tr_level[tr['setting'][fit]])[:, None]
        predict = cm.ridge_fit(emb_tr[fit], y)
        for kind in r2:
            sel = (ho_factor[ho['setting']] == f) & (np.array(ho['kinds'])[ho['setting']] == kind)
            if sel.any():
                r2[kind].append(cm.r2(predict(emb_ho[sel]), np.log(ho_level[ho['setting'][sel]])[:, None], y.mean(axis=0)))
    for kind, values in r2.items():
        out[f'level_r2_{kind}'] = np.mean(values)

    # H1: effect on transitions
    basis = cm.effect_basis(tr['sig'])
    y_tr, y_ho = cm.effect_scores(tr['sig'], basis), cm.effect_scores(ho['sig'], basis)
    greedy_tr = tr['noise'] == 0
    predict = cm.ridge_fit(emb_tr[greedy_tr], y_tr[tr['setting'][greedy_tr]])
    changed = (ho['setting'] > 0)
    mean = y_tr[tr['setting'][greedy_tr]].mean(axis=0)
    out['effect_r2'] = cm.r2(predict(emb_ho[changed]), y_ho[ho['setting'][changed]], mean)
    comp = np.array([k == 'compound' for k in ho['kinds']])[ho['setting']]
    out['effect_r2_compound'] = cm.r2(predict(emb_ho[comp]), y_ho[ho['setting'][comp]], mean) if comp.any() else np.nan

    # H2: novelty under identical nominal physics
    for sd, key in ((0.3, 'nov_auc'), (0.1, 'nov_auc_0.1')):
        noisy = (ho['setting'] == 0) & np.isclose(ho['noise'], sd)
        out[key] = auroc(s_ho[noisy], s_ho[familiar])
    noisy = (ho['setting'] == 0) & np.isclose(ho['noise'], 0.3)
    out['nov_fpr'] = fire(noisy)
    folds = []
    for fold in (0, 1):
        fit = (familiar | noisy) & (ho['episode'] % 2 == fold)
        test = (familiar | noisy) & (ho['episode'] % 2 != fold)
        if len(set(noisy[fit])) == 2 and len(set(noisy[test])) == 2:
            p = cm.logistic_fit(emb_ho[fit], noisy[fit].astype(int), 2)(emb_ho[test])
            folds.append(auroc((p[:, 1] - p[:, 0])[noisy[test]], (p[:, 1] - p[:, 0])[~noisy[test]]))
    out['nov_probe_auc'] = np.mean(folds) if folds else np.nan
    return out


def analyse_agent(path):
    task, seed = os.path.basename(path)[:-4].split('+')
    run = np.load(path)
    data = os.path.join(OUT, 'data', f'{task}+{seed}')
    ztr, zho = np.load(data + '.train.npz'), np.load(data + '.heldout.npz')
    tr = {'setting': ztr['setting'], 'noise': ztr['noise'], 'sig': ztr['sig'], 'names': json.loads(str(ztr['names'])),
          'settings': json.loads(str(ztr['settings']))}
    ho = {'setting': zho['setting'], 'noise': zho['noise'], 'episode': zho['episode'], 'sig': zho['sig'],
          'names': json.loads(str(zho['names'])), 'kinds': json.loads(str(zho['kinds'])),
          'settings': json.loads(str(zho['settings'])), 'matched_setting': zho['matched_setting']}
    leak = set(tr['names'][1:]) & set(ho['names'][1:])
    rows = []
    for enc in ENCODERS:
        if enc.startswith('hand'):
            col = 0 if enc == 'hand-size' else 1
            keys = [None]
            get = lambda key, part: run[f'hand_{part}'][..., col:col + 1]
        else:
            keys = [k[:-6] for k in run.files if k.startswith(enc + '_s') and k.endswith('_train')]
            get = lambda key, part: run[f'{key}_{part}']
        per_seed = [metrics(get(k, 'train'), get(k, 'heldout'), get(k, 'matched'), tr, ho) for k in keys]
        row = {'task': task, 'seed': int(seed), 'encoder': enc, 'train_seeds': len(per_seed)}
        row.update({m: float(np.mean([p[m] for p in per_seed])) for m in per_seed[0]})   # average over training seeds
        if enc in ARMS:
            row['loss_ratio'] = float(np.mean([run[f'{k}_loss'][-1] / run[f'{k}_loss'][0] for k in keys]))
        rows.append(row)
    info = {'task': task, 'seed': int(seed), 'leak': sorted(leak), 'checks': json.loads(str(zho['checks'])),
            'episodes': json.loads(str(zho['episodes'])), 'h': float(run['h']), 'h_mult': float(run['h_mult']),
            'strata': np.bincount(zho['probe_strata']).tolist(), 'noisy_probes': float(zho['probe_noisy'].mean()),
            'n_train': len(tr['setting']), 'n_heldout': len(ho['setting'])}
    return rows, info


def boot_ci(values, n=10000, seed=0):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    meds = np.median(values[rng.integers(0, len(values), size=(n, len(values)))], axis=1)
    return np.quantile(meds, [0.025, 0.975])


def table(header, lines):
    return '\n'.join(['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
                     + ['| ' + ' | '.join(line) + ' |' for line in lines])


def main():
    paths = sorted(glob.glob(os.path.join(OUT, 'runs', '*.npz')))
    rows, infos = [], []
    for path in paths:
        r, info = analyse_agent(path)
        rows += r
        infos.append(info)
    fields = ['task', 'seed', 'encoder', 'train_seeds'] + H1 + H2 + EXTRA + ['loss_ratio']
    with open(os.path.join(OUT, 'exp3_per_agent.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, restval='')
        w.writeheader()
        w.writerows(rows)

    tasks = [t for t in TASKS if any(r['task'] == t for r in rows)]
    md = ['# Experiment 3: context encoders on held-out physics\n',
          'Values are medians over pretrained agents (each agent first averaged over training seeds). '
          'Differences are paired within agent; brackets are bootstrap 95% intervals of the median over agents; '
          '"wins" counts agents with a positive difference. Environments are never pooled.\n']
    for task in tasks:
        agents = sorted({r['seed'] for r in rows if r['task'] == task})
        value = {(r['encoder'], r['seed']): r for r in rows if r['task'] == task}
        md.append(f'## {SHORT[task]} ({len(agents)} agents, {value[("A", agents[0])]["train_seeds"]} training seed(s) per arm)\n')
        for title, names in (('H1: transition-effect representation quality (higher is better)', H1),
                             ('H2: state-novelty invariance under nominal physics (closer to 0.5 / lower is better)', H2)):
            lines = [[ARM_LABEL[e]] + [f'{np.median([value[(e, a)][m] for a in agents]):.2f}' for m in names]
                     for e in ENCODERS]
            md += [f'### {title}\n', table(['encoder'] + names, lines), '']
            lines = []
            for label, fn in CONTRASTS:
                cells = []
                for m in names:
                    diff = np.array([fn({e: value[(e, a)][m] for e in ARMS}) for a in agents])
                    lo, hi = boot_ci(diff)
                    cells.append(f'{np.median(diff):+.2f} [{lo:+.2f}, {hi:+.2f}] {int((diff > 0).sum())}/{len(diff)}')
                lines.append([label] + cells)
            md += ['Paired differences: median [95% interval] wins\n', table(['contrast'] + names, lines), '']
    with open(os.path.join(OUT, 'exp3_tables.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')

    # ---- checks
    stored = {}
    with open(os.path.join('results', 'robustness_sharp.csv'), newline='') as f:
        for r in csv.DictReader(f):
            if r['fall_rule'] in ('on', 'none') and r['factor'] == 'nominal':
                stored[(r['task'], int(r['seed']), int(r['episode']))] = float(r['return'])
    compared = identical = 0
    for info in infos:
        for ep in info['episodes']:
            if ep['group'] == 'train' and ep['setting'] == 'nominal' and (info['task'], info['seed'], ep['episode']) in stored:
                compared += 1
                identical += ep['ret'] == stored[(info['task'], info['seed'], ep['episode'])]
    worst = max(i['checks']['replay_max_abs_diff'] for i in infos)
    warnings = sum(i['checks']['warnings'] for i in infos)
    leaks = sum(len(i['leak']) for i in infos)
    lines = [f'agents analysed: {len(infos)}',
             f'1. nominal returns identical to results/robustness_sharp.csv: {identical} of {compared} episodes '
             f'{"PASS" if compared and identical == compared else "FAIL"}',
             f'2. replayed transitions reproduce the recorded next observation: max |diff| {worst:.3g} '
             f'{"PASS" if worst == 0 else "FAIL"}',
             f'3. MuJoCo simulation warnings: {warnings} {"PASS" if warnings == 0 else "NOTE"}',
             f'4. held-out settings present among training settings: {leaks} {"PASS" if leaks == 0 else "FAIL"}']
    for task in tasks:
        sub = [i for i in infos if i['task'] == task]
        arm = lambda e, m: np.median([r[m] for r in rows if r['task'] == task and r['encoder'] == e])
        lines.append(f'{SHORT[task]}: windows train {np.median([i["n_train"] for i in sub]):.0f}, held-out '
                     f'{np.median([i["n_heldout"] for i in sub]):.0f}; h multiplier x{sub[0]["h_mult"]:g} '
                     f'(h median {np.median([i["h"] for i in sub]):.3f}); probes per stratum, first agent {sub[0]["strata"]}, '
                     f'noisy-action share {sub[0]["noisy_probes"]:.2f}; final/initial loss '
                     + ', '.join(f'{e} {arm(e, "loss_ratio"):.2f}' for e in ARMS)
                     + f'; held-out nominal FPR at the 5% threshold, arm D {arm("D", "nominal_fpr"):.2f}')
    with open(os.path.join(OUT, 'exp3_checks.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    figure(rows, tasks)


def figure(rows, tasks):
    import make_proposal_figures as base
    from make_proposal_figures import INK, INK_MUTED, INK_SECONDARY, NAME, SURFACE, WIDTH
    from matplotlib.lines import Line2D
    base.OUTDIR = os.path.join('figures', 'proposal_v3')
    base.setup_style()
    plt = base.plt
    color = {'raw': '#2a78d6', 'resid': '#eb6834', 'latent': INK_MUTED}
    arm_input = {'A': 'raw', 'B': 'raw', 'C': 'resid', 'D': 'resid', 'E': 'latent', 'F': 'latent'}
    LABEL_OFFSET = {'A': (5, 4), 'C': (5, -9), 'E': (-10, 4), 'B': (-10, 5), 'D': (5, 5), 'F': (5, -9)}
    arm_marker = {'A': 'o', 'C': 'o', 'E': 'o', 'B': 's', 'D': 's', 'F': 's'}
    fig, axes = plt.subplots(1, len(tasks), figsize=(WIDTH, 2.9), sharex=True, sharey=True, squeeze=False)
    for ax, task in zip(axes[0], tasks):
        base.style_axis(ax, grid_axis='both')
        ax.set_title(NAME[task], loc='left', color=INK, fontweight='bold', pad=5)
        ax.axvline(0.5, color=INK_SECONDARY, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
        ax.axhline(0.5, color=INK_SECONDARY, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
        for arm in ARMS:
            sub = [r for r in rows if r['task'] == task and r['encoder'] == arm]
            x, y = [r['nov_auc'] for r in sub], [r['nat_auc_mild'] for r in sub]
            c = color[arm_input[arm]]
            ax.scatter(x, y, s=7, marker=arm_marker[arm], color=c, alpha=0.35, linewidths=0, zorder=2)
            ax.scatter([np.median(x)], [np.median(y)], s=44, marker=arm_marker[arm], color=c, edgecolor=SURFACE,
                       linewidths=0.9, zorder=4)
            ax.annotate(arm, xy=(np.median(x), np.median(y)), xytext=LABEL_OFFSET[arm], textcoords='offset points',
                        color=INK_SECONDARY, fontsize=7, zorder=5)
        ax.set_xlim(0.3, 1.03)
        ax.set_ylim(0.45, 1.03)
    axes[0][0].set_ylabel('Physics sensitivity\n(AUROC, mildest held-out physics vs nominal)', color=INK_SECONDARY)
    fig.supxlabel('Novelty sensitivity (AUROC, action noise vs familiar, nominal physics); 0.5 = invariant',
                  fontsize=8, color=INK_SECONDARY)
    key = [Line2D([], [], linestyle='', marker='o', markersize=6, color=color[k], label=label)
           for k, label in (('raw', 'raw experience'), ('resid', 'prediction residual'), ('latent', 'pretrained latent'))]
    key += [Line2D([], [], linestyle='', marker='o', markersize=6, color=INK_SECONDARY, label='same physics'),
            Line2D([], [], linestyle='', marker='s', markersize=6, color=INK_SECONDARY, label='similar effect'),
            Line2D([], [], linestyle='', marker='o', markersize=3, color=INK_SECONDARY, alpha=0.4, label='one agent')]
    fig.legend(handles=key, loc='upper center', ncol=6, frameon=False, labelcolor=INK_SECONDARY, fontsize=6.8,
               handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=0.8)
    base.save(fig, 'fig_exp3_encoders')


if __name__ == '__main__':
    main()
