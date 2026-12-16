"""Phase 3: sharpen the robustness measurement of the pretrained DR.Q agents.

Measurement only, same loading and perturbation code as evaluate_robustness.py.
Adds, for the physics factors (mass, friction, gravity):
    * finer levels from x0.8 to x1.2 in steps of 0.05
    * 100 unmodified episodes per agent as the nominal baseline
    * a repeat with the environment's fall rule turned off
      (terminate_when_unhealthy=False), covering the fine levels and the
      coarse Phase 2 levels
    * per-episode records of whether and when the agent left the healthy range

The fall rule is switched off by registering a variant environment id
(e.g. Walker2dNoFall-v4) with the extra keyword, so the repo's wrapper is used
unchanged and no file under DRQ/ is edited.

Usage:
    python evaluate_sharpened.py --workers 6 --out results/robustness_sharp.csv
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import time

import numpy as np

import evaluate_robustness as er

FINE = [0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2]
COARSE = {  # Phase 2 levels
    'mass': [0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
    'friction': [0.25, 0.5, 1.0, 1.5, 2.0],
    'gravity': [0.75, 1.0, 1.25],
}
FACTORS = list(COARSE)
TASKS_WITH_FALL_RULE = ['Gym-Humanoid-v4', 'Gym-Walker2d-v4', 'Gym-Ant-v4']
ALL_TASKS = ['Gym-Humanoid-v4', 'Gym-HalfCheetah-v4', 'Gym-Walker2d-v4', 'Gym-Ant-v4']
CSV_COLUMNS = ['task', 'seed', 'fall_rule', 'factor', 'level', 'episode', 'return', 'steps',
               'fell', 'first_unhealthy_step', 'unhealthy_steps', 'sim_warnings']


def levels_for(fall_rule, factor):
    if fall_rule == 'off':
        return sorted(set(FINE) | set(COARSE[factor]))
    return FINE  # coarse levels with the rule on already exist in results/robustness.csv


def env_name_for(task, fall_rule):
    """Return the name to give the repo wrapper, registering the no-fall variant if needed."""
    if fall_rule != 'off':
        return task
    import gymnasium as gym
    base = task.replace('Gym-', '')
    variant = base.replace('-v4', 'NoFall-v4')
    if variant not in gym.registry:
        spec = gym.spec(base)
        gym.register(id=variant, entry_point=spec.entry_point,
                     max_episode_steps=spec.max_episode_steps,
                     kwargs={**spec.kwargs, 'terminate_when_unhealthy': False})
    return 'Gym-' + variant


def run_setting(env_preprocessing, DRQ, weights_dir, task, seed, fall_rule, factor, level, episodes):
    import mujoco
    env = env_preprocessing.Env(env_name_for(task, fall_rule), seed + er.EVAL_SEED_OFFSET, eval_env=True)
    agent = er.load_agent(DRQ, env, weights_dir, task, seed)
    record = er.apply_physics(env, factor, level)
    model, data = er.mj_handles(env)
    unwrapped = env.env.env.unwrapped
    has_health = hasattr(unwrapped, 'is_healthy')
    if fall_rule == 'off':
        assert unwrapped._terminate_when_unhealthy is False
    n_warning_types = int(mujoco.mjtWarning.mjNWARNING)

    def warning_count():
        return sum(int(data.warning[i].number) for i in range(n_warning_types))

    rows = []
    start = time.perf_counter()
    for ep in range(episodes):
        state, terminated, truncated = env.reset(), False, False
        warnings_at_start = warning_count()
        first_unhealthy, unhealthy_steps = None, 0
        while not (terminated or truncated):
            action = agent.select_action(np.array(state), use_exploration=False)
            state, _, terminated, truncated = env.step(action)
            if has_health and not unwrapped.is_healthy:
                unhealthy_steps += 1
                if first_unhealthy is None:
                    first_unhealthy = env.ep_timesteps
        rows.append({
            'episode': ep, 'return': float(env.ep_total_reward), 'steps': int(env.ep_timesteps),
            'fell': int(first_unhealthy is not None) if has_health else '',
            'first_unhealthy_step': first_unhealthy if first_unhealthy is not None else '',
            'unhealthy_steps': unhealthy_steps if has_health else '',
            'sim_warnings': warning_count() - warnings_at_start,
            'terminated': bool(terminated),
        })
    elapsed = time.perf_counter() - start
    return {'task': task, 'seed': seed, 'fall_rule': fall_rule, 'factor': factor, 'level': level,
            'rows': rows, 'elapsed': elapsed, 'record': record}


def evaluate_job(job):
    task, seed, fall_rule, episodes, nominal_episodes, weights_dir = job
    import torch
    torch.set_num_threads(1)
    DRQ, env_preprocessing = er.import_repo()
    common = (env_preprocessing, DRQ, weights_dir, task, seed, fall_rule)

    results = [run_setting(*common, 'nominal', 1.0, nominal_episodes)]
    nominal_returns = [r['return'] for r in results[0]['rows']]
    checks = []
    for factor in FACTORS:
        for level in levels_for(fall_rule, factor):
            res = run_setting(*common, factor, level, episodes)
            results.append(res)
            if level == 1.0:
                returns = [r['return'] for r in res['rows']]
                checks.append({'task': task, 'seed': seed, 'fall_rule': fall_rule, 'factor': factor,
                               'identical': returns == nominal_returns[:len(returns)]})
    return results, checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tasks', nargs='+', default=ALL_TASKS)
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(0, 100, 10)))
    parser.add_argument('--fall_rules', nargs='+', default=['on', 'off'], choices=['on', 'off'])
    parser.add_argument('--episodes', type=int, default=30)
    parser.add_argument('--nominal_episodes', type=int, default=100)
    parser.add_argument('--weights_dir', default=os.path.join(er.REPO_ROOT, 'weights'))
    parser.add_argument('--out', default=os.path.join(er.REPO_ROOT, 'results', 'robustness_sharp.csv'))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--resume', action='store_true',
                        help='Keep finished jobs already in --out and run only the missing ones.')
    args = parser.parse_args()

    # Fall-rule-on jobs first, so partial results are usable.
    jobs = []
    for rule in args.fall_rules:
        for task in args.tasks:
            if rule == 'off' and task not in TASKS_WITH_FALL_RULE:
                continue
            label = rule if task in TASKS_WITH_FALL_RULE else 'none'
            for seed in args.seeds:
                jobs.append((task, seed, label, args.episodes, args.nominal_episodes, args.weights_dir))
    params_path = os.path.splitext(args.out)[0] + '_params.jsonl'

    # Resume: a job is finished if all of its episodes are in the CSV.
    kept_rows = []
    if args.resume and os.path.exists(args.out):
        with open(args.out, newline='') as f:
            existing = list(csv.reader(f))[1:]
        by_job = {}
        for row in existing:
            by_job.setdefault((row[0], int(row[1]), row[2]), []).append(row)
        remaining = []
        for job in jobs:
            task, seed, label = job[0], job[1], job[2]
            expected = args.nominal_episodes + args.episodes * sum(len(levels_for(label, fa)) for fa in FACTORS)
            if len(by_job.get((task, seed, label), [])) == expected:
                kept_rows.extend(by_job[(task, seed, label)])
            else:
                remaining.append(job)
        print(f'Resuming: {len(jobs) - len(remaining)} finished job(s) kept, {len(remaining)} to run', flush=True)
        jobs = remaining
    elif os.path.exists(params_path):
        os.remove(params_path)
    print(f'{len(jobs)} job(s); {args.episodes} episodes per setting, {args.nominal_episodes} nominal', flush=True)

    all_checks = []
    total_steps, total_elapsed, done = 0, 0.0, 0
    wall_start = time.perf_counter()

    with open(args.out, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(kept_rows)
        f.flush()

        def handle(output):
            nonlocal total_steps, total_elapsed, done
            results, checks = output
            for res in results:
                for r in res['rows']:
                    writer.writerow([res['task'], res['seed'], res['fall_rule'], res['factor'], res['level'],
                                     r['episode'], repr(r['return']), r['steps'], r['fell'],
                                     r['first_unhealthy_step'], r['unhealthy_steps'], r['sim_warnings']])
                steps = sum(r['steps'] for r in res['rows'])
                total_steps += steps
                total_elapsed += res['elapsed']
                returns = [r['return'] for r in res['rows']]
                fells = [r['fell'] for r in res['rows'] if r['fell'] != '']
                print(f"{res['task']} seed {res['seed']:>2} rule {res['fall_rule']:<4} {res['factor']:>8} "
                      f"{res['level']:<5g} mean {np.mean(returns):9.1f}  mean steps "
                      f"{np.mean([r['steps'] for r in res['rows']]):6.1f}  "
                      f"fell {sum(fells) if fells else 0:>3}/{len(returns)}  "
                      f"warnings {sum(r['sim_warnings'] for r in res['rows'])}  "
                      f"{steps / res['elapsed']:6.0f} steps/s", flush=True)
            with open(params_path, 'a') as pf:
                for res in results:
                    pf.write(json.dumps({k: res[k] for k in ('task', 'seed', 'fall_rule', 'factor', 'level', 'record')}) + '\n')
            f.flush()
            all_checks.extend(checks)
            done += 1
            print(f'--- job {done}/{len(jobs)} finished at {time.strftime("%H:%M:%S")}, '
                  f'{time.perf_counter() - wall_start:.0f} s of running time ---', flush=True)

        if args.workers > 1:
            with mp.get_context('spawn').Pool(args.workers) as pool:
                for output in pool.imap_unordered(evaluate_job, jobs):
                    handle(output)
        else:
            for job in jobs:
                handle(evaluate_job(job))

    with open(args.out, newline='') as f:
        rows = list(csv.reader(f))
    order = ['nominal'] + FACTORS
    body = sorted(rows[1:], key=lambda r: (r[0], int(r[1]), r[2], order.index(r[3]), float(r[4]), int(r[5])))
    with open(args.out, 'w', newline='') as f:
        csv.writer(f).writerows([rows[0]] + body)

    failed = [c for c in all_checks if not c['identical']]
    print(f'\nLevel x1.0 reproduces the first {args.episodes} nominal episodes: '
          f'{len(all_checks) - len(failed)} of {len(all_checks)} PASS')
    for c in failed:
        print('  FAIL', c)
    print(f'Total env steps: {total_steps}')
    if total_elapsed:
        print(f'Episode time summed over workers: {total_elapsed:.1f} s -> {total_steps / total_elapsed:.0f} steps/s per process')
    print(f'Running time: {time.perf_counter() - wall_start:.1f} s with {args.workers} worker(s)')
    print(f'Wrote {args.out} and {params_path}')
    if failed:
        raise SystemExit('FAILED: a x1.0 level did not reproduce the nominal run.')


if __name__ == '__main__':
    main()
