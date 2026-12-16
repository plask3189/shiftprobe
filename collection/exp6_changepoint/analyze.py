"""Experiment 6 analysis: alarms on the recorded window summaries. Rules: PREREG.md.

Reads exp6_changepoint/out/data/*.npz (collect.py). Writes exp6_per_agent.csv, exp6_tables.md, exp6_checks.txt.

Usage (from DR.Q/):
    .venv/bin/python -W ignore exp6_changepoint/analyze.py [--data exp6_changepoint/out/smoke]
"""
import argparse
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
_spec = importlib.util.spec_from_file_location('exp3_analyze', os.path.join(ROOT, 'exp3_context', 'analyze.py'))
a3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a3)

WINDOW, HORIZON, REF = 20, 100, (20, 40)
ALARMS = ['current', 'current_hold', 'sliding', 'frozen', 'both']
LABEL = {'current': 'current', 'current_hold': 'current + hold', 'sliding': 'sliding (never frozen)',
         'frozen': 'frozen reference', 'both': 'both'}
SUMMARIES = ['D', 'C', 'P']
FALSE = ['none', 'stumble', 'strong_stumble', 'jitter', 'noisy_none']
FIRST = WINDOW - 1          # e[j] summarises steps j..j+19, i.e. it is the summary at step j + 19


def run_length_alarm(above, m):
    """Steps at which `above` has been true for m steps in a row (first such step of each run of alarms: all)."""
    run = np.zeros(len(above), dtype=int)
    for t in range(len(above)):
        run[t] = (run[t - 1] + 1 if t else 1) if above[t] else 0
    return np.flatnonzero(run >= m)


def sliding_distance(e):
    """d[j] = distance from e[j] to the average of e[j-20] and e[j-40]; nan where the reference is incomplete."""
    d = np.full(len(e), np.nan)
    if len(e) > REF[1]:
        ref = 0.5 * (e[REF[1] - REF[0]:-REF[0]] + e[:-REF[1]])
        d[REF[1]:] = np.linalg.norm(e[REF[1]:] - ref, axis=1)
    return d


def frozen_alarms(e, thr, m):
    """Indices j at which the frozen-reference alarm is raised."""
    alarms, frozen, count = [], None, 0
    for j in range(REF[1], len(e)):
        if frozen is None:
            ref = 0.5 * (e[j - REF[0]] + e[j - REF[1]])
            if np.linalg.norm(e[j] - ref) > thr:
                frozen, count = ref, 1
        elif np.linalg.norm(e[j] - frozen) > thr:
            count += 1
        else:
            frozen, count = None, 0
        if frozen is not None and count >= m:
            alarms.append(j)
            frozen, count = None, 0
    return np.array(alarms, dtype=int)


def first_in_span(idx, t0, steps):
    """First alarm at a step in [t0, t0 + HORIZON): returned as steps since t0 (1 = the event step), or None."""
    step = np.asarray(idx) + FIRST
    hit = step[(step >= t0) & (step < t0 + HORIZON)]
    return int(hit[0] - t0 + 1) if len(hit) else None


def calibrate(stat_fn, grid, n_allowed):
    """Smallest threshold in grid (ascending) such that it and every larger one give at most n_allowed alarms."""
    best = grid[-1]
    for thr in grid[::-1]:
        if stat_fn(thr) > n_allowed:
            break
        best = thr
    return best


def analyse_agent(path, m_hold):
    task, seed = os.path.basename(path)[:-4].split('+')
    z = np.load(path)
    meta = json.loads(str(z['meta']))
    valid = [i for i, m in enumerate(meta) if m['steps'] >= m['t0'] + WINDOW and f'eD_{i}' in z.files]
    rows = []
    for s in SUMMARIES:
        e = {i: z[f'e{s}_{i}'].astype(np.float64) for i in valid}
        cur = {i: np.linalg.norm(e[i] - z[f'centroid_{s}'], axis=1) for i in valid}
        sld = {i: sliding_distance(e[i]) for i in valid}
        cal = [i for i in valid if meta[i]['condition'] == 'calibration']
        allowed = int(np.floor(0.10 * len(cal)))
        t0 = {i: meta[i]['t0'] for i in valid}
        span = lambda i: slice(max(t0[i] - FIRST, 0), t0[i] - FIRST + HORIZON)

        def fired(kind, i, thr):
            if kind == 'current':
                idx = np.flatnonzero(cur[i] > thr)
            elif kind == 'current_hold':
                idx = run_length_alarm(cur[i] > thr, m_hold)
            elif kind == 'sliding':
                idx = np.flatnonzero(np.nan_to_num(sld[i], nan=-np.inf) > thr)
            else:
                idx = frozen_alarms(e[i], thr, m_hold)
            return first_in_span(idx, t0[i], meta[i]['steps'])

        thr = {}
        for kind, scores in (('current', cur), ('current_hold', cur), ('sliding', sld), ('frozen', sld)):
            pooled = np.concatenate([scores[i][np.isfinite(scores[i])] for i in cal])
            grid = np.unique(np.concatenate([np.quantile(pooled, np.linspace(0.0, 1.0, 401)), [pooled.max() * 1.0001]]))
            thr[kind] = calibrate(lambda v, k=kind: sum(fired(k, i, v) is not None for i in cal), grid, allowed)
        delay = {k: {i: fired(k, i, thr[k]) for i in valid} for k in thr}
        delay['both'] = {i: (max(delay['frozen'][i], delay['current_hold'][i])
                             if delay['frozen'][i] is not None and delay['current_hold'][i] is not None else None) for i in valid}
        for kind in ALARMS:
            row = {'task': task, 'seed': int(seed), 'summary': s, 'alarm': kind, 'hold': m_hold,
                   'threshold': thr.get(kind, np.nan)}
            groups = {c: [i for i in valid if meta[i]['condition'] == c] for c in FALSE + ['calibration', 'switch', 'noisy_switch']}
            for c, idx in groups.items():
                row[f'rate_{c}'] = float(np.mean([delay[kind][i] is not None for i in idx])) if idx else np.nan
                row[f'n_{c}'] = len(idx)
            for c in ('switch', 'noisy_switch'):
                for name in sorted({meta[i]['setting'] for i in groups[c]}):
                    sub = [i for i in groups[c] if meta[i]['setting'] == name]
                    row[f'rate_{c}_{name}'] = float(np.mean([delay[kind][i] is not None for i in sub]))
            hits = [delay[kind][i] for i in groups['switch'] if delay[kind][i] is not None]
            row['delay_switch'] = float(np.median(hits)) if hits else np.nan
            rows.append(row)
    return rows, json.loads(str(z['checks'])), meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default=os.path.join(ROOT, 'exp6_changepoint', 'out'))
    args = parser.parse_args()
    paths = sorted(glob.glob(os.path.join(args.data, 'data', '*.npz')))
    rows, checks, metas = {40: [], 20: []}, {}, {}
    for path in paths:
        for m in rows:
            r, c, meta = analyse_agent(path, m)
            rows[m] += r
        checks[os.path.basename(path)[:-4]] = c
        metas[os.path.basename(path)[:-4]] = meta
    cols = sorted({k for r in rows[40] + rows[20] for k in r}, key=lambda k: (k not in ('task', 'seed', 'summary', 'alarm', 'hold'), k))
    with open(os.path.join(args.data, 'exp6_per_agent.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows[40] + rows[20])

    worst_switch = max(max(c['switch_x1_max_abs_diff'].values()) for c in checks.values())
    worst_enc = max(max(c['encoder_max_abs_diff'].values()) for c in checks.values())
    with open(os.path.join(args.data, 'exp6_checks.txt'), 'w') as f:
        f.write(f'agents: {len(paths)} of 40\n'
                f'check 1, mid-episode switch to x1.0 reproduces the unswitched episode: worst max |diff| {worst_switch:.3g} '
                f'-> {"PASS" if worst_switch == 0 else "FAIL"}\n'
                f'check 2, saved encoders reproduce Experiment 5b embeddings: worst max |diff| {worst_enc:.3g} '
                f'-> {"PASS" if worst_enc < 1e-5 else "FAIL"}\n')

    tasks = [t for t in a3.TASKS if any(r['task'] == t for r in rows[40])]
    md = ['# Experiment 6: before-versus-after alarms with a frozen reference\n',
          'Share of episodes with an alarm in the 100 steps from the event; medians over agents. Rules: PREREG.md. '
          'Thresholds calibrated to 10% on separate nominal episodes. Hold M = 40 unless stated.\n']
    verdict = {q: [] for q in ('q1', 'q1s', 'q2', 'q2s', 'q3', 'q4', 'q4s')}
    for task in tasks:
        def get(s, alarm, col, m=40):
            sub = sorted((r for r in rows[m] if r['task'] == task and r['summary'] == s and r['alarm'] == alarm), key=lambda r: r['seed'])
            return np.array([r.get(col, np.nan) for r in sub], dtype=float)

        n_agents = len(get('D', 'current', 'rate_none'))
        md.append(f'## {a3.SHORT[task]} ({n_agents} agents)\n')
        for s in SUMMARIES:
            head = ['alarm', 'none', 'stumble', 'strong stumble', 'jitter', 'switch (detected)', 'steps to alarm',
                    'noisy none', 'noisy switch (detected)']
            lines = []
            for alarm in ALARMS:
                cells = [f'{np.nanmedian(get(s, alarm, f"rate_{c}")):.2f}' for c in ('none', 'stumble', 'strong_stumble', 'jitter', 'switch')]
                cells.append(f'{np.nanmedian(get(s, alarm, "delay_switch")):.0f}' if np.isfinite(get(s, alarm, 'delay_switch')).any() else '-')
                cells += [f'{np.nanmedian(get(s, alarm, f"rate_{c}")):.2f}' for c in ('noisy_none', 'noisy_switch')]
                lines.append([LABEL[alarm]] + cells)
            md += [f'Summary {s}\n', a3.table(head, lines), '']
        names = sorted({k[len('rate_switch_'):] for r in rows[40] if r['task'] == task for k in r if k.startswith('rate_switch_')})
        lines = [[LABEL[alarm]] + [f'{np.nanmedian(get("D", alarm, f"rate_switch_{n}")):.2f}' for n in names] for alarm in ALARMS]
        md += ['Detection by switch, summary D\n', a3.table(['alarm'] + names, lines), '']
        lines = [[LABEL[alarm]] + [f'{np.nanmedian(get("D", alarm, f"rate_{c}", 20)):.2f}' for c in ('none', 'stumble', 'strong_stumble', 'jitter', 'switch', 'noisy_none', 'noisy_switch')]
                 for alarm in ('current_hold', 'frozen', 'both')]
        md += ['Hold M = 20, summary D (no rule)\n', a3.table(['alarm', 'none', 'stumble', 'strong stumble', 'jitter', 'switch', 'noisy none', 'noisy switch'], lines), '']
        md.append(f'Episodes reaching t0 + 20, median per agent: '
                  + ', '.join(f'{c} {np.nanmedian(get("D", "current", f"n_{c}")):.0f}' for c in FALSE + ['switch', 'noisy_switch']) + '\n')

        def contrast(a, b, col):
            d = get('D', a, col) - get('D', b, col)
            d = d[np.isfinite(d)]
            lo, hi = a3.boot_ci(d)
            return np.median(d), lo, hi, f'{np.median(d):+.2f} [{lo:+.2f}, {hi:+.2f}] {int((d < 0).sum())}/{len(d)} lower'

        lines = []
        for q, base, col in (('q1', 'current', 'rate_stumble'), ('q1s', 'current', 'rate_strong_stumble'),
                             ('q2', 'current_hold', 'rate_stumble'), ('q2s', 'current_hold', 'rate_strong_stumble')):
            med, lo, hi, text = contrast('frozen', base, col)
            tpr_f, tpr_b = np.nanmedian(get('D', 'frozen', 'rate_switch')), np.nanmedian(get('D', base, 'rate_switch'))
            ok = bool(med < 0 and hi < 0 and tpr_f >= tpr_b - 0.10)
            verdict[q].append(ok)
            lines.append([f'frozen - {LABEL[base]}, {col[5:]}', text, f'{tpr_f:.2f} vs {tpr_b:.2f}', 'yes' if ok else 'no'])
        md += ['Questions 1 and 2 (summary D): false alarms on stumbles, frozen minus comparison; detection of switches\n',
               a3.table(['contrast', 'median [95% interval]', 'switch detection, frozen vs comparison', 'holds'], lines), '']
        fa = np.nanmedian(get('D', 'frozen', 'rate_jitter'))
        verdict['q3'].append(bool(fa <= 0.20))
        md.append(f'Question 3: frozen alarm under lasting jitter, median false-alarm rate {fa:.2f} -> {"quiet" if fa <= 0.20 else "not quiet"}\n')
        lines = []
        enough = np.nanmedian(get('D', 'current', 'n_noisy_none')) >= 10
        for q, alarm in (('q4', 'frozen'), ('q4s', 'sliding')):
            med, lo, hi, text = contrast(alarm, 'current', 'rate_noisy_none')
            tpr = np.nanmedian(get('D', alarm, 'rate_noisy_switch'))
            ok = bool(enough and med < 0 and hi < 0 and tpr >= 0.50)
            verdict[q].append(ok)
            lines.append([f'{LABEL[alarm]} - current, noisy none', text, f'{tpr:.2f}', 'yes' if ok else 'no'])
        md += ['Question 4 (summary D): noisy baseline\n',
               a3.table(['contrast', 'median [95% interval]', 'noisy switch detection', 'holds'], lines), '']

    n = len(tasks)
    summary = ['## Verdicts (pre-registered rules, summary D)\n',
               f'- Question 1, frozen separates stumbles from physics changes better than the current alarm: {sum(verdict["q1"])} of {n} tasks '
               f'(strong stumble: {sum(verdict["q1s"])} of {n}) -> {"YES" if sum(verdict["q1"]) >= 3 else "NO"}',
               f'- Question 2, the frozen reference adds to persistence alone: {sum(verdict["q2"])} of {n} tasks '
               f'(strong stumble: {sum(verdict["q2s"])} of {n}) -> {"YES" if sum(verdict["q2"]) >= 3 else "NO"}',
               f'- Question 3, quiet under lasting jitter: {sum(verdict["q3"])} of {n} tasks -> {"YES" if sum(verdict["q3"]) >= 3 else "NO"}',
               f'- Question 4, own history helps under a noisy baseline: frozen {sum(verdict["q4"])} of {n} tasks -> '
               f'{"YES" if sum(verdict["q4"]) >= 3 else "NO"}; sliding {sum(verdict["q4s"])} of {n} -> {"YES" if sum(verdict["q4s"]) >= 3 else "NO"}', '']
    md[2:2] = summary
    if len(paths) < 40:
        md.append(f'\n**Incomplete: {len(paths)} of 40 agents. Provisional.**')
    with open(os.path.join(args.data, 'exp6_tables.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')
    print(open(os.path.join(args.data, 'exp6_checks.txt')).read())
    print('\n'.join(summary))


if __name__ == '__main__':
    main()
