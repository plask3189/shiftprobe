"""Phase 4, measurement 1: latent prediction error of the pretrained DR.Q agents
under changed physics. Frozen networks only; nothing is trained.

For every transition (s, a, s') the agent experiences, this records the error
of the agent's own latent predictor, in the form DR.Q's encoder loss uses
(DRQ/DRQ.py, train loop):

    predicted  z_hat = encoder.model_all(encoder.zs(s), a / max_action)[1]
    target     z_bar = encoder_target.zs(s')
    error      e     = z_bar - z_hat            (512 numbers per transition)

Settings are the Chapter 3 physics settings with the fall rule on: mass,
friction and gravity at the fine and the coarse levels, 30 episodes each, plus
100 unmodified (nominal) episodes. Evaluation seeds and the acting code path
are those of evaluate_sharpened.py, so every episode is the same episode whose
return is already stored; verify_returns() checks that they match exactly.
Level x1.0 is not rerun: it is the first 30 nominal episodes.

Per agent it also writes what measurement 2 (value_sensitivity.py) needs:
    * mu, sigma: mean and standard deviation of e per embedding dimension over
      all nominal transitions (the diagonal Sigma of the proposal's Eq. 2)
    * a sample of nominal states (every STATE_STRIDE-th step) with the
      discounted return that followed each of them

Usage:
    python latent_probe.py --workers 6 --resume
"""
import argparse
import csv
import multiprocessing as mp
import os
import time

import numpy as np

import evaluate_robustness as er
import evaluate_sharpened as es

LEVELS = {f: [lv for lv in sorted(set(es.FINE) | set(es.COARSE[f])) if lv != 1.0] for f in es.FACTORS}
TARGET_NETWORKS = ('encoder_target', 'policy_target', 'value_target')
PREFALL_DROP = 50   # steps dropped from the end of an episode that terminated early
STATE_STRIDE = 20   # every 20th nominal step is kept for measurement 2
GAMMA = 0.99        # DR.Q's discount, for the return-to-go saved with each kept state
CSV_COLUMNS = ['task', 'seed', 'factor', 'level', 'episode', 'return', 'steps', 'terminated',
               'err_mean', 'err_sq_mean', 'err_prefall_mean', 'prefall_steps',
               'err_sigma_mean', 'err_sigma_prefall_mean', 'err_shuffled_mean', 'err_vs_online_mean',
               'encoder_gap_mean']
SIGMA_COLUMNS = ['task', 'seed', 'dim', 'mu', 'sigma']


def load_targets(agent, weights_dir, task, seed):
    """Load the three target networks into an agent built by er.load_agent."""
    import torch
    folder = os.path.join(weights_dir, f'DRQ+{task}+{seed}')
    for name in TARGET_NETWORKS:
        state_dict = torch.load(os.path.join(folder, f'{name}.pt'), weights_only=True, map_location='cpu')
        module = getattr(agent, name)
        expected = {k: tuple(v.shape) for k, v in module.state_dict().items()}
        found = {k: tuple(v.shape) for k, v in state_dict.items()}
        if expected != found:
            wrong = {k: (expected.get(k), found.get(k)) for k in set(expected) | set(found)
                     if expected.get(k) != found.get(k)}
            raise SystemExit(f'STATE DICT MISMATCH for {folder}/{name}.pt against the default architecture '
                             f'(expected, found): {wrong}')
        module.load_state_dict(state_dict, strict=True)
        module.eval()
    return agent


def transition_errors(agent, states, actions, max_action, normalise_action=True):
    """e = z_bar - z_hat for each transition of one episode, and two diagnostics.

    states has one more row than actions. Returns (e, shuffled_norm, online_norm,
    encoder_gap): shuffled_norm is the error against the target of a different
    step of the same episode; online_norm is the error against the online
    encoder's embedding of s' instead of the target encoder's; encoder_gap is the
    distance between those two embeddings of s'. The online encoder is always
    250 gradient steps ahead of its target copy (DRQ.py, train), so the gap is
    not small; the predictor is trained toward the target copy and should be
    closer to it.
    """
    import torch
    with torch.no_grad():
        s = torch.from_numpy(states[:-1])
        s_next = torch.from_numpy(states[1:])
        a = torch.from_numpy(actions / max_action if normalise_action else actions)
        _, predicted, _ = agent.encoder.model_all(agent.encoder.zs(s), a)
        target = agent.encoder_target.zs(s_next)
        e = target - predicted
        shuffled = (torch.roll(target, shifts=max(1, len(actions) // 2), dims=0) - predicted).norm(dim=1)
        online = agent.encoder.zs(s_next)
        online_norm = (online - predicted).norm(dim=1)
        gap = (online - target).norm(dim=1)
    return e.numpy(), shuffled.numpy(), online_norm.numpy(), gap.numpy()


def run_setting(env_preprocessing, DRQ, weights_dir, task, seed, factor, level, episodes, fall_rule='on'):
    """Roll out one setting. Acting is the loop of evaluate_sharpened.run_setting.

    fall_rule='off' uses the no-fall variant environment of evaluate_sharpened.
    Each episode also records what evaluate_sharpened records: whether and when
    the agent left the healthy range, and MuJoCo simulation warnings. Returns
    (agent, max_action, episodes, elapsed, before/after record of the physics change).
    """
    import mujoco
    env = env_preprocessing.Env(es.env_name_for(task, fall_rule), seed + er.EVAL_SEED_OFFSET, eval_env=True)
    agent = load_targets(er.load_agent(DRQ, env, weights_dir, task, seed), weights_dir, task, seed)
    record = er.apply_physics(env, factor, level)
    _, data = er.mj_handles(env)
    unwrapped = env.env.env.unwrapped
    has_health = hasattr(unwrapped, 'is_healthy')
    if fall_rule == 'off':
        assert unwrapped._terminate_when_unhealthy is False
    n_warning_types = int(mujoco.mjtWarning.mjNWARNING)

    def warning_count():
        return sum(int(data.warning[i].number) for i in range(n_warning_types))

    out = []
    start = time.perf_counter()
    for ep in range(episodes):
        state, terminated, truncated = env.reset(), False, False
        states, actions, rewards = [np.asarray(state, dtype=np.float32)], [], []
        warnings_at_start = warning_count()
        first_unhealthy, unhealthy_steps = None, 0
        while not (terminated or truncated):
            action = agent.select_action(np.array(state), use_exploration=False)
            state, reward, terminated, truncated = env.step(action)
            states.append(np.asarray(state, dtype=np.float32))
            actions.append(np.asarray(action, dtype=np.float32))
            rewards.append(float(reward))
            if has_health and not unwrapped.is_healthy:
                unhealthy_steps += 1
                if first_unhealthy is None:
                    first_unhealthy = env.ep_timesteps
        states, actions = np.stack(states), np.stack(actions)
        e, shuffled, online_norm, gap = transition_errors(agent, states, actions, env.max_action)
        out.append({'episode': ep, 'return': float(env.ep_total_reward), 'steps': int(env.ep_timesteps),
                    'terminated': bool(terminated), 'e': e, 'shuffled': shuffled, 'online_norm': online_norm, 'gap': gap,
                    'states': states, 'actions': actions, 'rewards': np.array(rewards),
                    'fell': int(first_unhealthy is not None) if has_health else '',
                    'first_unhealthy_step': first_unhealthy if first_unhealthy is not None else '',
                    'unhealthy_steps': unhealthy_steps if has_health else '',
                    'sim_warnings': warning_count() - warnings_at_start})
    return agent, env.max_action, out, time.perf_counter() - start, record


def summarise(ep, mu, sigma):
    """One CSV row's worth of numbers for one episode."""
    e = ep['e']
    norm = np.linalg.norm(e, axis=1)
    in_sigma_units = np.sqrt((((e - mu) / sigma) ** 2).mean(axis=1))
    keep = len(norm) - PREFALL_DROP if ep['terminated'] else len(norm)
    keep = max(keep, 0)
    blank = ''
    return [ep['episode'], repr(ep['return']), ep['steps'], int(ep['terminated']),
            f'{norm.mean():.8g}', f'{(e.astype(np.float64) ** 2).mean():.8g}',
            f'{norm[:keep].mean():.8g}' if keep else blank, keep,
            f'{in_sigma_units.mean():.8g}', f'{in_sigma_units[:keep].mean():.8g}' if keep else blank,
            f'{ep["shuffled"].mean():.8g}', f'{ep["online_norm"].mean():.8g}', f'{ep["gap"].mean():.8g}']


def probe_agent(job):
    task, seed, factors, episodes, nominal_episodes, weights_dir, states_dir, check_actions = job
    import torch
    torch.set_num_threads(1)
    DRQ, env_preprocessing = er.import_repo()
    common = (env_preprocessing, DRQ, weights_dir, task, seed)
    log, rows, total_steps, total_elapsed = [], [], 0, 0.0

    # Nominal episodes: the diagonal Sigma, the kept states, then the rows.
    agent, max_action, nominal, elapsed, _ = run_setting(*common, 'nominal', 1.0, nominal_episodes)
    n = sum(len(ep['e']) for ep in nominal)
    total = sum(ep['e'].sum(axis=0, dtype=np.float64) for ep in nominal)
    total_sq = sum((ep['e'].astype(np.float64) ** 2).sum(axis=0) for ep in nominal)
    mu = total / n
    sigma = np.sqrt(np.maximum(total_sq / n - mu ** 2, 1e-16))
    sigma_unit_ms = sum((((ep['e'] - mu) / sigma) ** 2).mean(axis=1).sum() for ep in nominal) / n

    kept = {'state': [], 'episode': [], 'step': [], 'return_to_go': [], 'episode_steps': [], 'terminated': []}
    for ep in nominal:
        rewards, steps = ep['rewards'], ep['steps']
        to_go = np.zeros(steps)
        running = 0.0
        for t in range(steps - 1, -1, -1):
            running = rewards[t] + GAMMA * running
            to_go[t] = running
        for t in range(ep['episode'] % STATE_STRIDE, steps, STATE_STRIDE):
            kept['state'].append(ep['states'][t])
            kept['episode'].append(ep['episode'])
            kept['step'].append(t)
            kept['return_to_go'].append(to_go[t])
            kept['episode_steps'].append(steps)
            kept['terminated'].append(ep['terminated'])
    os.makedirs(states_dir, exist_ok=True)
    np.savez_compressed(os.path.join(states_dir, f'{task}+{seed}.npz'),
                        mu=mu, sigma=sigma, n_transitions=n, max_action=max_action,
                        **{k: np.array(v) for k, v in kept.items()})

    action_check = None
    if check_actions:  # error with the action as the encoder was trained on it, and with the raw action
        pairs = []
        for ep in nominal[:5]:
            raw, _, _, _ = transition_errors(agent, ep['states'], ep['actions'], max_action, normalise_action=False)
            pairs.append((np.linalg.norm(ep['e'], axis=1).mean(), np.linalg.norm(raw, axis=1).mean()))
        action_check = {'max_action': max_action, 'err_normalised_action': float(np.mean([p[0] for p in pairs])),
                        'err_raw_action': float(np.mean([p[1] for p in pairs]))}

    def record(factor, level, eps, elapsed):
        nonlocal total_steps, total_elapsed
        for ep in eps:
            rows.append([task, seed, factor, level] + summarise(ep, mu, sigma))
        steps = sum(ep['steps'] for ep in eps)
        total_steps += steps
        total_elapsed += elapsed
        err = np.mean([np.linalg.norm(ep['e'], axis=1).mean() for ep in eps])
        log.append(f'{task} seed {seed:>2} {factor:>8} {level:<5g} return {np.mean([ep["return"] for ep in eps]):9.1f}  '
                   f'steps {np.mean([ep["steps"] for ep in eps]):6.1f}  ended early '
                   f'{sum(ep["terminated"] for ep in eps):>3}/{len(eps)}  error {err:8.4f}  '
                   f'{steps / elapsed:6.0f} steps/s')

    record('nominal', 1.0, nominal, elapsed)
    del nominal
    for factor in factors:
        for level in LEVELS[factor]:
            _, _, eps, elapsed, _ = run_setting(*common, factor, level, episodes)
            record(factor, level, eps, elapsed)
    return {'task': task, 'seed': seed, 'rows': rows, 'mu': mu, 'sigma': sigma, 'log': log,
            'steps': total_steps, 'elapsed': total_elapsed, 'sigma_unit_ms': float(sigma_unit_ms),
            'action_check': action_check}


def stored_returns(results_dir):
    """Returns already on disk from Phases 2 and 3, fall rule on: {(task, seed, factor, level, episode): return}."""
    stored = {}
    with open(os.path.join(results_dir, 'robustness.csv'), newline='') as f:
        for r in csv.DictReader(f):
            if r['factor'] in es.FACTORS:
                stored[(r['task'], int(r['seed']), r['factor'], round(float(r['level']), 4), int(r['episode']))] = float(r['return'])
    with open(os.path.join(results_dir, 'robustness_sharp.csv'), newline='') as f:
        for r in csv.DictReader(f):
            if r['fall_rule'] in ('on', 'none'):  # these overwrite Phase 2's x1.0 rows with identical values
                stored[(r['task'], int(r['seed']), r['factor'], round(float(r['level']), 4), int(r['episode']))] = float(r['return'])
    return stored


def verify_returns(probe_csv, results_dir):
    """Compare every probe episode's return with the stored one. Returns (n_compared, n_identical, mismatches)."""
    stored = stored_returns(results_dir)
    compared, identical, mismatches = 0, 0, []
    with open(probe_csv, newline='') as f:
        for r in csv.DictReader(f):
            key = (r['task'], int(r['seed']), r['factor'], round(float(r['level']), 4), int(r['episode']))
            if key not in stored:
                mismatches.append((key, 'no stored episode'))
                continue
            compared += 1
            if float(r['return']) == stored[key]:
                identical += 1
            else:
                mismatches.append((key, float(r['return']), stored[key]))
    return compared, identical, mismatches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tasks', nargs='+', default=es.ALL_TASKS)
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(0, 100, 10)))
    parser.add_argument('--factors', nargs='*', default=es.FACTORS, choices=es.FACTORS)
    parser.add_argument('--episodes', type=int, default=30)
    parser.add_argument('--nominal_episodes', type=int, default=100)
    parser.add_argument('--weights_dir', default=os.path.join(er.REPO_ROOT, 'weights'))
    parser.add_argument('--out', default=os.path.join(er.REPO_ROOT, 'results', 'latent_probe.csv'))
    parser.add_argument('--states_dir', default=None,
                        help='Where the per-agent .npz files go (default: <out without .csv>_states).')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--resume', action='store_true',
                        help='Keep finished agents already in --out and run only the missing ones.')
    parser.add_argument('--check_actions', action='store_true',
                        help='Also report the nominal error with the action left unnormalised (wiring check).')
    args = parser.parse_args()
    stem = os.path.splitext(args.out)[0]
    states_dir = args.states_dir or stem + '_states'
    sigma_path = stem + '_sigma.csv'
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    jobs = [(task, seed, args.factors, args.episodes, args.nominal_episodes, args.weights_dir, states_dir,
             args.check_actions) for task in args.tasks for seed in args.seeds]
    expected = args.nominal_episodes + args.episodes * sum(len(LEVELS[f]) for f in args.factors)

    kept_rows, kept_sigma = [], []
    if args.resume and os.path.exists(args.out):
        with open(args.out, newline='') as f:
            existing = list(csv.reader(f))[1:]
        by_agent = {}
        for row in existing:
            by_agent.setdefault((row[0], int(row[1])), []).append(row)
        sigma_by_agent = {}
        if os.path.exists(sigma_path):
            with open(sigma_path, newline='') as f:
                for row in list(csv.reader(f))[1:]:
                    sigma_by_agent.setdefault((row[0], int(row[1])), []).append(row)
        remaining = []
        for job in jobs:
            key = (job[0], job[1])
            finished = (len(by_agent.get(key, [])) == expected and key in sigma_by_agent
                        and os.path.exists(os.path.join(states_dir, f'{key[0]}+{key[1]}.npz')))
            if finished:
                kept_rows.extend(by_agent[key])
                kept_sigma.extend(sigma_by_agent[key])
            else:
                remaining.append(job)
        print(f'Resuming: {len(jobs) - len(remaining)} finished agent(s) kept, {len(remaining)} to run', flush=True)
        jobs = remaining
    print(f'{len(jobs)} agent(s); {args.episodes} episodes per setting, {args.nominal_episodes} nominal, '
          f'{expected} episodes per agent', flush=True)

    total_steps, total_elapsed, done = 0, 0.0, 0
    wall_start = time.perf_counter()
    with open(args.out, 'w', newline='') as f, open(sigma_path, 'w', newline='') as sf:
        writer, sigma_writer = csv.writer(f), csv.writer(sf)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(kept_rows)
        sigma_writer.writerow(SIGMA_COLUMNS)
        sigma_writer.writerows(kept_sigma)
        f.flush()
        sf.flush()

        def handle(res):
            nonlocal total_steps, total_elapsed, done
            writer.writerows(res['rows'])
            for d in range(len(res['mu'])):
                sigma_writer.writerow([res['task'], res['seed'], d, f'{res["mu"][d]:.8g}', f'{res["sigma"][d]:.8g}'])
            f.flush()
            sf.flush()
            print('\n'.join(res['log']), flush=True)
            total_steps += res['steps']
            total_elapsed += res['elapsed']
            done += 1
            print(f'    nominal error in Sigma units, mean square over transitions: {res["sigma_unit_ms"]:.6f}')
            if res['action_check']:
                print(f'    action wiring check: {res["action_check"]}')
            print(f'--- agent {done}/{len(jobs)} finished at {time.strftime("%H:%M:%S")}, '
                  f'{time.perf_counter() - wall_start:.0f} s of running time ---', flush=True)

        if args.workers > 1:
            with mp.get_context('spawn').Pool(args.workers) as pool:
                for res in pool.imap_unordered(probe_agent, jobs):
                    handle(res)
        else:
            for job in jobs:
                handle(probe_agent(job))

    order = ['nominal'] + es.FACTORS
    with open(args.out, newline='') as f:
        rows = list(csv.reader(f))
    body = sorted(rows[1:], key=lambda r: (r[0], int(r[1]), order.index(r[2]), float(r[3]), int(r[4])))
    with open(args.out, 'w', newline='') as f:
        csv.writer(f).writerows([rows[0]] + body)
    with open(sigma_path, newline='') as f:
        rows = list(csv.reader(f))
    body = sorted(rows[1:], key=lambda r: (r[0], int(r[1]), int(r[2])))
    with open(sigma_path, 'w', newline='') as f:
        csv.writer(f).writerows([rows[0]] + body)

    compared, identical, mismatches = verify_returns(args.out, os.path.join(er.REPO_ROOT, 'results'))
    print(f'\nReturns identical to the stored Phase 2/3 returns: {identical} of {compared} episodes '
          f'{"PASS" if not mismatches else "FAIL"}')
    for m in mismatches[:20]:
        print('  MISMATCH', m)
    if total_elapsed:
        print(f'Total: {total_steps} steps, {total_steps / total_elapsed:.0f} steps/s per process, '
              f'{time.perf_counter() - wall_start:.1f} s of running time')


if __name__ == '__main__':
    main()
