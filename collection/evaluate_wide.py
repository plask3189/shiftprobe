"""Phase 5: widen the physics range of the robustness measurement to x0.25 to x5.

Measurement only, on the same 40 pretrained agents, with the loading, acting
and perturbation code of the earlier phases. Mass, friction and gravity now
share one grid:

    x0.25, 0.35, 0.5, 0.75, [0.8 to 1.2 in steps of 0.05], 1.25, 1.5, 2, 3, 4, 5

Only the levels not already on disk are run (NEW_LEVELS), 30 episodes each with
the same evaluation seeds, once with the fall rule as shipped and, for Ant,
Humanoid and Walker2d, once with it off. Each episode records what Phase 3
records (return, steps, falls, simulator warnings) and, with the fall rule as
shipped, what Phase 4 records (the latent prediction error). The prediction
error in Sigma units uses each agent's mu and sigma from Phase 4
(results/latent_probe_states/).

Nothing from Phases 2 to 4 is rerun or overwritten.

Usage:
    python evaluate_wide.py --workers 6 --resume
    # rerun settings that are already stored, to check the code path:
    python evaluate_wide.py --tasks Gym-Walker2d-v4 --seeds 0 --only mass:2 friction:0.25 --out /tmp/check.csv
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import time

import numpy as np

import evaluate_robustness as er
import evaluate_sharpened as es
import latent_probe as lp

WIDE_GRID = [0.25, 0.35, 0.5, 0.75] + es.FINE + [1.25, 1.5, 2.0, 3.0, 4.0, 5.0]
NEW_LEVELS = {f: [lv for lv in WIDE_GRID if lv not in set(es.FINE) | set(es.COARSE[f])] for f in es.FACTORS}
ERROR_COLUMNS = lp.CSV_COLUMNS[lp.CSV_COLUMNS.index('terminated'):]
CSV_COLUMNS = es.CSV_COLUMNS + ERROR_COLUMNS


def evaluate_job(job):
    task, seed, fall_rule, settings, episodes, weights_dir, states_dir = job
    import torch
    torch.set_num_threads(1)
    DRQ, env_preprocessing = er.import_repo()
    stats = np.load(os.path.join(states_dir, f'{task}+{seed}.npz'), allow_pickle=False)
    mu, sigma = stats['mu'], stats['sigma']
    rows, records, log, total_steps, total_elapsed = [], [], [], 0, 0.0
    for factor, level in settings:
        _, _, eps, elapsed, record = lp.run_setting(env_preprocessing, DRQ, weights_dir, task, seed, factor, level,
                                                    episodes, fall_rule='off' if fall_rule == 'off' else 'on')
        for ep in eps:
            summary = lp.summarise(ep, mu, sigma)  # episode, return, steps, terminated, error columns
            errors = summary[3:] if fall_rule != 'off' else [summary[3]] + [''] * (len(ERROR_COLUMNS) - 1)
            rows.append([task, seed, fall_rule, factor, level, ep['episode'], summary[1], ep['steps'], ep['fell'],
                         ep['first_unhealthy_step'], ep['unhealthy_steps'], ep['sim_warnings']] + errors)
        records.append({'task': task, 'seed': seed, 'fall_rule': fall_rule, 'factor': factor, 'level': level,
                        'record': record})
        steps = sum(ep['steps'] for ep in eps)
        total_steps += steps
        total_elapsed += elapsed
        fells = [ep['fell'] for ep in eps if ep['fell'] != '']
        log.append(f'{task} seed {seed:>2} rule {fall_rule:<4} {factor:>8} {level:<5g} '
                   f'return {np.mean([ep["return"] for ep in eps]):9.1f}  steps {steps / len(eps):6.1f}  '
                   f'fell {sum(fells) if fells else 0:>3}/{len(eps)}  '
                   f'warnings {sum(ep["sim_warnings"] for ep in eps)}  '
                   f'error {np.mean([np.linalg.norm(ep["e"], axis=1).mean() for ep in eps]):8.4f}  '
                   f'{steps / elapsed:6.0f} steps/s')
    return {'rows': rows, 'records': records, 'log': log, 'steps': total_steps, 'elapsed': total_elapsed}


def stored_returns_both_rules(results_dir):
    """{(task, seed, rule, factor, level, episode): return} for everything Phases 2 and 3 stored."""
    stored = {key[:2] + ('on',) + key[2:]: value for key, value in lp.stored_returns(results_dir).items()}
    with open(os.path.join(results_dir, 'robustness_sharp.csv'), newline='') as f:
        for r in csv.DictReader(f):
            if r['fall_rule'] == 'off':
                stored[(r['task'], int(r['seed']), 'off', r['factor'], round(float(r['level']), 4),
                        int(r['episode']))] = float(r['return'])
    return stored


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tasks', nargs='+', default=es.ALL_TASKS)
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(0, 100, 10)))
    parser.add_argument('--fall_rules', nargs='+', default=['on', 'off'], choices=['on', 'off'])
    parser.add_argument('--only', nargs='+', default=None, metavar='FACTOR:LEVEL',
                        help='Run these settings instead of the new levels, e.g. mass:2 friction:0.25.')
    parser.add_argument('--episodes', type=int, default=30)
    parser.add_argument('--weights_dir', default=os.path.join(er.REPO_ROOT, 'weights'))
    parser.add_argument('--states_dir', default=os.path.join(er.REPO_ROOT, 'results', 'latent_probe_states'))
    parser.add_argument('--out', default=os.path.join(er.REPO_ROOT, 'results', 'robustness_wide.csv'))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--resume', action='store_true',
                        help='Keep finished jobs already in --out and run only the missing ones.')
    args = parser.parse_args()

    if args.only:
        settings = [(item.split(':')[0], float(item.split(':')[1])) for item in args.only]
    else:
        settings = [(factor, level) for factor in es.FACTORS for level in NEW_LEVELS[factor]]
    # Fall-rule-on jobs first, so partial results are usable.
    jobs = []
    for rule in args.fall_rules:
        for task in args.tasks:
            if rule == 'off' and task not in es.TASKS_WITH_FALL_RULE:
                continue
            label = rule if task in es.TASKS_WITH_FALL_RULE else 'none'
            for seed in args.seeds:
                jobs.append((task, seed, label, settings, args.episodes, args.weights_dir, args.states_dir))
    expected = args.episodes * len(settings)
    params_path = os.path.splitext(args.out)[0] + '_params.jsonl'
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    kept_rows = []
    if args.resume and os.path.exists(args.out):
        with open(args.out, newline='') as f:
            existing = list(csv.reader(f))[1:]
        by_job = {}
        for row in existing:
            by_job.setdefault((row[0], int(row[1]), row[2]), []).append(row)
        remaining = []
        for job in jobs:
            key = (job[0], job[1], job[2])
            if len(by_job.get(key, [])) == expected:
                kept_rows.extend(by_job[key])
            else:
                remaining.append(job)
        print(f'Resuming: {len(jobs) - len(remaining)} finished job(s) kept, {len(remaining)} to run', flush=True)
        jobs = remaining
    elif os.path.exists(params_path):
        os.remove(params_path)
    print(f'{len(jobs)} job(s); {len(settings)} settings, {args.episodes} episodes each', flush=True)

    total_steps, total_elapsed, done = 0, 0.0, 0
    wall_start = time.perf_counter()
    with open(args.out, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(kept_rows)
        f.flush()

        def handle(res):
            nonlocal total_steps, total_elapsed, done
            writer.writerows(res['rows'])
            f.flush()
            with open(params_path, 'a') as pf:
                for record in res['records']:
                    pf.write(json.dumps(record) + '\n')
            print('\n'.join(res['log']), flush=True)
            total_steps += res['steps']
            total_elapsed += res['elapsed']
            done += 1
            print(f'--- job {done}/{len(jobs)} finished at {time.strftime("%H:%M:%S")}, '
                  f'{time.perf_counter() - wall_start:.0f} s of running time ---', flush=True)

        if args.workers > 1:
            with mp.get_context('spawn').Pool(args.workers) as pool:
                for res in pool.imap_unordered(evaluate_job, jobs):
                    handle(res)
        else:
            for job in jobs:
                handle(evaluate_job(job))

    rule_order = ['on', 'none', 'off']
    with open(args.out, newline='') as f:
        rows = list(csv.reader(f))
    factor_order = list(es.FACTORS) + ['tilt']  # tilt: side slope in degrees (evaluate_robustness.apply_physics)
    body = sorted(rows[1:], key=lambda r: (r[0], int(r[1]), rule_order.index(r[2]), factor_order.index(r[3]),
                                           float(r[4]), int(r[5])))
    with open(args.out, 'w', newline='') as f:
        csv.writer(f).writerows([rows[0]] + body)

    # Any setting that Phases 2 and 3 already stored must come out identical.
    stored = stored_returns_both_rules(os.path.join(er.REPO_ROOT, 'results'))
    compared = identical = 0
    for r in body:
        key = (r[0], int(r[1]), 'off' if r[2] == 'off' else 'on', r[3], round(float(r[4]), 4), int(r[5]))
        if key in stored:
            compared += 1
            identical += float(r[6]) == stored[key]
    if compared:
        print(f'\nReturns identical to the stored Phase 2/3 returns: {identical} of {compared} episodes '
              f'{"PASS" if identical == compared else "FAIL"}')
    else:
        print('\nNo setting in this run was already stored, so there are no returns to compare.')
    if total_elapsed:
        print(f'Total: {total_steps} steps, {total_steps / total_elapsed:.0f} steps/s per process, '
              f'{time.perf_counter() - wall_start:.1f} s of running time')


if __name__ == '__main__':
    main()
