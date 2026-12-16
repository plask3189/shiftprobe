"""Experiment 1: do prediction residuals identify physics changes, beyond state novelty?

Frozen pretrained DR.Q agents (1M steps on nominal physics). Nothing is trained.

Every measurement is a one-step matched probe. A probe takes a simulator state x and an action a that
were recorded in some rollout (the "state source"), restores x in an environment with physics P (the
"step physics"), applies a for one environment step, and reads the next observation s'. The residual is
the agent's own latent prediction error, as in latent_probe.py:

    e = encoder_target.zs(s') - encoder.model_all(encoder.zs(s), a / max_action)[1]

Restoring x reproduces a recorded transition bit for bit when P is the source's own physics (checked
for every agent), so two probes of the same (x, a) under two physics differ only through the
transition function. This gives the 2 x 2 design:

                         step physics nominal          step physics changed
    familiar states      A  nominal-rollout states     B  the same states and actions
    unfamiliar states    C  see below                  D  the same states and actions

State sources:
    nominal    greedy rollouts on nominal physics. Episodes 0-9 calibrate (per-dimension mean and
               standard deviation of e, the detection threshold, the reference set of the novelty
               score); episodes 10-19 are the familiar test states.
    noise      rollouts on NOMINAL physics with Gaussian action noise (sd 0.1 and 0.3 of the action
               range). The states are unfamiliar for a reason that is not a physics change. The probed
               action is the greedy action at the visited state, so the action itself is on-policy.
    shifted    greedy rollouts on the changed physics P: the states a physics change leads to. Probed
               under nominal physics (C) and under P itself (D, the natural transitions).

Probes are drawn as segments of 20 consecutive steps so that results can be reported per transition and
per 20-step window. The same segments are probed under every physics.

Per probe this stores the residual in calibration units, d = ||(e - mu) / sigma|| / sqrt(512), the raw
norm ||e||, and a state-novelty score: the mean distance from encoder.zs(s) to its 10 nearest
calibration states, divided by the median of that score over the calibration states themselves.

Humanoid's observation contains mass-dependent inertias and contact forces (ideas_probe/quick_checks.
fix_obs). For Humanoid under changed mass every quantity is stored twice: 'raw' (observations as an
agent living in physics P would see them) and 'fix' (those features divided by the mass factor of the
physics they were rendered in, so only the dynamics differ). The agent always acts on raw observations.

Writes exp1_residuals/out/probes/<task>+<seed>.npz, one per agent, and a log. Resumable.

Usage (from DR.Q/):
    .venv/bin/python -W ignore exp1_residuals/run.py --workers 6 --resume
    .venv/bin/python -W ignore exp1_residuals/run.py --smoke
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import evaluate_robustness as er  # noqa: E402
import evaluate_sharpened as es  # noqa: E402
import latent_probe as lp  # noqa: E402

OUT = os.path.join(ROOT, 'exp1_residuals', 'out')
FACTORS = ['mass', 'friction', 'gravity']
FACTOR_CODE = {'nominal': 0, 'mass': 1, 'friction': 2, 'gravity': 3}
LEVELS = [0.5, 0.75, 0.9, 1.1, 1.25, 1.5, 2.0]
NOISE = [0.1, 0.3]                      # sd of the action noise, as a share of max_action
SOURCE_CODE = {'nominal_test': 0, 'noise_0.1': 1, 'noise_0.3': 2, 'shifted': 3}
N_NOMINAL, N_CAL, N_NOISE, N_SHIFT = 20, 10, 5, 5      # episodes
SEG_LEN = 20
N_SEG = {'nominal_test': 50, 'noise': 25, 'shifted': 50}
KNN = 10
HUMANOID = 'Gym-Humanoid-v4'
MASS_SLICES = (slice(45, 185), slice(292, 376))        # cinert and cfrc_ext in the Humanoid-v4 observation


def scale_mass_features(obs, factor):
    """Multiply Humanoid's mass-dependent observation features by factor (the inverse of fix_obs)."""
    obs = np.array(obs, dtype=np.float64)
    for sl in MASS_SLICES:
        obs[..., sl] *= factor
    return obs


def rollout(env, agent, episodes, spec, noise_sd=0.0, rng=None):
    """Roll out, recording observations, actions, greedy actions and the simulator state before each step."""
    import mujoco
    model, data = er.mj_handles(env)
    n_state = mujoco.mj_stateSize(model, spec)
    n_warning_types = int(mujoco.mjtWarning.mjNWARNING)
    out = []
    for _ in range(episodes):
        warnings_before = sum(int(data.warning[i].number) for i in range(n_warning_types))
        state, terminated, truncated = env.reset(), False, False
        obs, acts, greedy, snaps = [np.asarray(state, dtype=np.float64)], [], [], []
        while not (terminated or truncated):
            x = np.empty(n_state)
            mujoco.mj_getState(model, data, x, spec)
            g = np.asarray(agent.select_action(np.array(state), use_exploration=False), dtype=np.float64)
            a = g
            if noise_sd:
                a = np.clip(g + rng.normal(0.0, noise_sd * env.max_action, size=g.shape), -env.max_action,
                            env.max_action)
            state, _, terminated, truncated = env.step(a.astype(np.float32))
            snaps.append(x)
            greedy.append(g)
            acts.append(a)
            obs.append(np.asarray(state, dtype=np.float64))
        out.append({'obs': np.stack(obs), 'act': np.stack(acts), 'greedy': np.stack(greedy), 'snap': np.stack(snaps),
                    'ret': float(env.ep_total_reward), 'steps': int(env.ep_timesteps), 'terminated': bool(terminated),
                    'warnings': sum(int(data.warning[i].number) for i in range(n_warning_types)) - warnings_before})
    return out


def pick_segments(episodes, n_seg, rng):
    """Up to n_seg segments of SEG_LEN consecutive steps: arrays (episode, step, segment id)."""
    starts = [(i, s) for i, ep in enumerate(episodes) for s in range(max(1, len(ep['act']) - SEG_LEN + 1))]
    chosen = [starts[j] for j in rng.choice(len(starts), size=min(n_seg, len(starts)), replace=False)]
    ep_idx, step_idx, seg_idx = [], [], []
    for seg, (i, s) in enumerate(sorted(chosen)):
        for t in range(s, min(s + SEG_LEN, len(episodes[i]['act']))):
            ep_idx.append(i)
            step_idx.append(t)
            seg_idx.append(seg)
    return np.array(ep_idx), np.array(step_idx), np.array(seg_idx)


def probe(env, spec, snaps, actions):
    """Restore each simulator state in env, apply the action for one step, return the next observations."""
    import mujoco
    model, data = er.mj_handles(env)
    unwrapped = env.env.env.unwrapped
    nxt = []
    for x, a in zip(snaps, actions):
        mujoco.mj_setState(model, data, x, spec)
        o, *_ = unwrapped.step(a.astype(np.float32))
        nxt.append(np.asarray(o, dtype=np.float64))
    return np.stack(nxt)


def embed(agent, s, a_norm, s_next):
    """(e, zs): the latent prediction error of each transition and the online embedding of s."""
    import torch
    with torch.no_grad():
        zs = agent.encoder.zs(torch.from_numpy(s.astype(np.float32)))
        _, predicted, _ = agent.encoder.model_all(zs, torch.from_numpy(a_norm.astype(np.float32)))
        e = agent.encoder_target.zs(torch.from_numpy(s_next.astype(np.float32))) - predicted
    return e.numpy().astype(np.float64), zs.numpy()


def knn_score(query, reference, exclude_self=False):
    """Mean distance from each query row to its KNN nearest reference rows."""
    import torch
    ref = torch.from_numpy(reference).double()   # float64: in float32 cdist rounds small distances to zero
    k = KNN + 1 if exclude_self else KNN
    out = []
    for i in range(0, len(query), 2048):
        dist = torch.cdist(torch.from_numpy(query[i:i + 2048]).double(), ref)
        nearest = dist.topk(k, largest=False).values
        out.append((nearest[:, 1:] if exclude_self else nearest).mean(dim=1))
    return torch.cat(out).numpy().astype(np.float64)


def run_agent(job):
    task, seed, levels, counts, parent = job
    import mujoco
    import torch
    torch.set_num_threads(1)
    start = time.perf_counter()
    DRQ, env_preprocessing = er.import_repo()
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    rng = np.random.default_rng(seed + 12345)
    humanoid = task == HUMANOID

    def make_env():
        return env_preprocessing.Env(task, seed + er.EVAL_SEED_OFFSET, eval_env=True)

    env = make_env()
    agent = lp.load_targets(er.load_agent(DRQ, env, os.path.join(ROOT, 'weights'), task, seed),
                            os.path.join(ROOT, 'weights'), task, seed)
    max_action = env.max_action
    env_nominal_probe = make_env()
    env_nominal_probe.reset()

    # ---- nominal rollouts: calibration and familiar test states
    nominal = rollout(env, agent, counts['nominal'], spec)
    cal, test = nominal[:counts['cal']], nominal[counts['cal']:]
    cal_s = np.concatenate([ep['obs'][:-1] for ep in cal])
    cal_a = np.concatenate([ep['act'] for ep in cal])
    cal_next = np.concatenate([ep['obs'][1:] for ep in cal])
    e_cal, z_cal = embed(agent, cal_s, cal_a / max_action, cal_next)
    mu, sigma = e_cal.mean(axis=0), np.maximum(e_cal.std(axis=0), 1e-8)

    def units(e):
        return np.sqrt((((e - mu) / sigma) ** 2).mean(axis=1))

    if len(z_cal) > 10000:
        z_cal = z_cal[rng.choice(len(z_cal), 10000, replace=False)]
    ood_cal = knn_score(z_cal, z_cal, exclude_self=True)
    ood_unit = float(np.median(ood_cal))

    # ---- state sources on nominal physics with action noise
    sources = {'nominal_test': (test, 1.0)}        # name -> (episodes, mass factor the observations were rendered in)
    for sd in NOISE:
        sources[f'noise_{sd:g}'] = (rollout(env, agent, counts['noise'], spec, noise_sd=sd, rng=rng), 1.0)
    segments = {name: pick_segments(eps, counts['seg']['nominal_test' if name == 'nominal_test' else 'noise'], rng)
                for name, (eps, _) in sources.items()}

    rows = {k: [] for k in ('source', 'src_factor', 'src_level', 'step_factor', 'step_level', 'episode', 'step', 'seg',
                            'd', 'enorm', 'ood', 'd_fix', 'ood_fix')}
    checks = {'replay_max_abs_diff': 0.0, 'warnings': sum(ep['warnings'] for ep in nominal)}
    rollouts = [{'source': 'nominal', 'factor': 'nominal', 'level': 1.0, 'episode': i, 'ret': ep['ret'],
                 'steps': ep['steps'], 'terminated': ep['terminated']} for i, ep in enumerate(nominal)]
    for name, (eps, _) in sources.items():
        if name != 'nominal_test':
            checks['warnings'] += sum(ep['warnings'] for ep in eps)
            rollouts += [{'source': name, 'factor': 'nominal', 'level': 1.0, 'episode': i, 'ret': ep['ret'],
                          'steps': ep['steps'], 'terminated': ep['terminated']} for i, ep in enumerate(eps)]

    def measure(name, eps, seg, src_factor, src_level, src_mass, probe_env, step_factor, step_level):
        """Probe one source's segments under one step physics and append the rows."""
        ep_idx, step_idx, seg_idx = seg
        s = np.stack([eps[i]['obs'][t] for i, t in zip(ep_idx, step_idx)])
        a = np.stack([eps[i]['greedy'][t] for i, t in zip(ep_idx, step_idx)])
        snaps = np.stack([eps[i]['snap'][t] for i, t in zip(ep_idx, step_idx)])
        s_next = probe(probe_env, spec, snaps, a)
        if step_factor == src_factor and step_level == src_level and not name.startswith('noise'):
            recorded = np.stack([eps[i]['obs'][t + 1] for i, t in zip(ep_idx, step_idx)])
            checks['replay_max_abs_diff'] = max(checks['replay_max_abs_diff'], float(np.abs(s_next - recorded).max()))
        step_mass = step_level if step_factor == 'mass' else 1.0
        s_in = s
        if humanoid and step_mass != src_mass:   # render s as an agent living in the step physics would see it
            s_in = scale_mass_features(s, step_mass / src_mass)
        e, z = embed(agent, s_in, a / max_action, s_next)
        d, ood = units(e), knn_score(z, z_cal) / ood_unit
        if humanoid and (step_mass != 1.0 or src_mass != 1.0):
            e_fix, z_fix = embed(agent, scale_mass_features(s, 1.0 / src_mass), a / max_action,
                                 scale_mass_features(s_next, 1.0 / step_mass))
            d_fix, ood_fix = units(e_fix), knn_score(z_fix, z_cal) / ood_unit
        else:
            d_fix, ood_fix = d, ood
        n = len(d)
        rows['source'].append(np.full(n, SOURCE_CODE['shifted' if name == 'shifted' else name]))
        rows['src_factor'].append(np.full(n, FACTOR_CODE[src_factor]))
        rows['src_level'].append(np.full(n, src_level))
        rows['step_factor'].append(np.full(n, FACTOR_CODE[step_factor]))
        rows['step_level'].append(np.full(n, step_level))
        rows['episode'].append(ep_idx)
        rows['step'].append(step_idx)
        rows['seg'].append(seg_idx)
        rows['d'].append(d)
        rows['enorm'].append(np.linalg.norm(e, axis=1))
        rows['ood'].append(ood)
        rows['d_fix'].append(d_fix)
        rows['ood_fix'].append(ood_fix)

    # ---- nominal step physics on the nominal-physics sources (cells A and C-noise)
    for name, (eps, src_mass) in sources.items():
        measure(name, eps, segments[name], 'nominal', 1.0, src_mass, env_nominal_probe, 'nominal', 1.0)

    # ---- each changed physics
    for factor in FACTORS:
        for level in levels:
            if parent not in (os.getpid(), os.getppid()):
                os._exit(1)   # the launcher was stopped: stop too, so --resume never races an orphan
            env_p = make_env()
            er.apply_physics(env_p, factor, level)
            shifted = rollout(env_p, agent, counts['shift'], spec)
            checks['warnings'] += sum(ep['warnings'] for ep in shifted)
            rollouts += [{'source': 'shifted', 'factor': factor, 'level': level, 'episode': i, 'ret': ep['ret'],
                          'steps': ep['steps'], 'terminated': ep['terminated']} for i, ep in enumerate(shifted)]
            seg = pick_segments(shifted, counts['seg']['shifted'], rng)
            src_mass = level if factor == 'mass' else 1.0
            for name, (eps, m) in sources.items():                                        # cells B and D-noise
                measure(name, eps, segments[name], 'nominal', 1.0, m, env_p, factor, level)
            measure('shifted', shifted, seg, factor, level, src_mass, env_p, factor, level)            # cell D
            measure('shifted', shifted, seg, factor, level, src_mass, env_nominal_probe, 'nominal', 1.0)  # cell C

    os.makedirs(os.path.join(OUT, 'probes'), exist_ok=True)
    path = os.path.join(OUT, 'probes', f'{task}+{seed}.npz')
    np.savez_compressed(path + '.tmp.npz', mu=mu, sigma=sigma, d_cal=units(e_cal), ood_cal=ood_cal / ood_unit,
                        ood_unit=ood_unit, max_action=max_action, rollouts=json.dumps(rollouts),
                        checks=json.dumps(checks), **{k: np.concatenate(v) for k, v in rows.items()})
    os.replace(path + '.tmp.npz', path)
    n_rows = sum(len(v) for v in rows['d'])
    return (f'{task} seed {seed:>2}: {n_rows} probes, nominal return {np.mean([ep["ret"] for ep in nominal]):.0f}, '
            f'replay max |diff| {checks["replay_max_abs_diff"]:.3g}, sim warnings {checks["warnings"]}, '
            f'{time.perf_counter() - start:.0f} s')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tasks', nargs='+', default=es.ALL_TASKS)
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(0, 100, 10)))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--resume', action='store_true', help='Skip agents whose .npz already exists.')
    parser.add_argument('--smoke', action='store_true', help='One seed, two levels, few episodes; writes to out/smoke.')
    args = parser.parse_args()
    global OUT
    levels = LEVELS
    counts = {'nominal': N_NOMINAL, 'cal': N_CAL, 'noise': N_NOISE, 'shift': N_SHIFT, 'seg': N_SEG}
    if args.smoke:
        OUT = os.path.join(OUT, 'smoke')
        args.seeds, levels = args.seeds[:1], [0.75, 1.25]
        counts = {'nominal': 4, 'cal': 2, 'noise': 1, 'shift': 1,
                  'seg': {'nominal_test': 5, 'noise': 5, 'shifted': 5}}
    os.makedirs(OUT, exist_ok=True)
    jobs = [(task, seed, levels, counts, os.getpid()) for task in args.tasks for seed in args.seeds]
    if args.resume:
        jobs = [j for j in jobs if not os.path.exists(os.path.join(OUT, 'probes', f'{j[0]}+{j[1]}.npz'))]
    log = open(os.path.join(OUT, 'run.log'), 'a')

    def say(text):
        print(text, flush=True)
        log.write(text + '\n')
        log.flush()

    say(f'--- {time.strftime("%Y-%m-%d %H:%M:%S")}: {len(jobs)} agent(s), levels {levels}, {args.workers} worker(s)')
    start, done = time.perf_counter(), 0
    if args.workers > 1:
        with mp.get_context('spawn').Pool(args.workers, initializer=set_out, initargs=(OUT,)) as pool:
            for line in pool.imap_unordered(run_agent, jobs):
                done += 1
                say(f'[{done}/{len(jobs)}, {time.perf_counter() - start:.0f} s] {line}')
    else:
        for job in jobs:
            done += 1
            say(f'[{done}/{len(jobs)}, {time.perf_counter() - start:.0f} s] {run_agent(job)}')
    say(f'--- finished in {time.perf_counter() - start:.0f} s')


def set_out(path):
    global OUT
    OUT = path


if __name__ == '__main__':
    main()
