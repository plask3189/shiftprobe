"""Experiment 2: do residual histories say more about changed physics than single residuals?

Frozen pretrained DR.Q agents, as in exp1_residuals/run.py, whose rollout, probe and embedding code is
reused. Nothing is trained. Two kinds of measurement per agent:

1. Matched probes in blocks. The 2 x 2 design of Experiment 1 (state source x step physics), with the
   20-step probe segments cut into non-overlapping blocks of k = 1, 5, 10 and 20 consecutive steps.
   With z_t = (e_t - mu) / sigma the residual of step t in calibration units, each block stores two
   summaries of its history:
       size       mean over the block of d_t = sqrt(mean_j z_tj^2)    (how large the errors are)
       direction  sqrt(mean_j (mean_t z_tj)^2)                         (how large the AVERAGE error is:
                  errors that keep pointing the same way survive the averaging, noise cancels)
   At k = 1 the two are the same number.

2. Traces. For every full episode (nominal, action noise on nominal physics, changed physics) the
   residual of every natural transition, and the two summaries over the trailing k steps. These give
   online detection times and the residual in the steps before a fall (terminated = the task's own
   termination rule; HalfCheetah has none).

For Humanoid under changed mass, each quantity is stored raw and 'fix' (mass-dependent observation
features divided by the mass factor of the physics they were rendered in), as in Experiment 1.

Writes exp2_histories/out/data/<task>+<seed>.npz, one per agent, and a log. Resumable.

Usage (from DR.Q/):
    .venv/bin/python -W ignore exp2_histories/run.py --workers 6 --resume
    .venv/bin/python -W ignore exp2_histories/run.py --smoke
"""
import argparse
import importlib.util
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

_spec = importlib.util.spec_from_file_location('exp1_run', os.path.join(ROOT, 'exp1_residuals', 'run.py'))
x1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(x1)

OUT = os.path.join(ROOT, 'exp2_histories', 'out')
FACTORS, FACTOR_CODE, LEVELS = x1.FACTORS, x1.FACTOR_CODE, x1.LEVELS
NOISE = [0.1, 0.3, 0.5]                 # sd of the action noise, as a share of max_action
SOURCE_CODE = {'nominal_test': 0, 'noise_0.1': 1, 'noise_0.3': 2, 'noise_0.5': 4, 'shifted': 3}
N_NOMINAL, N_CAL, N_NOISE, N_SHIFT = 20, 10, 10, 10    # episodes
N_SEG = {'nominal_test': 50, 'noise': 25, 'shifted': 50}
KS = [1, 5, 10, 20]
SEG_LEN = x1.SEG_LEN


def size_and_direction(z):
    """Per-step size d_t of standardised residuals z (T x dim)."""
    return np.sqrt((z ** 2).mean(axis=1))


def trailing(z, d, k):
    """Trailing-k summaries at every step (nan for the first k - 1 steps): (size, direction)."""
    T = len(d)
    size, direction = np.full(T, np.nan), np.full(T, np.nan)
    if T >= k:
        cz = np.vstack([np.zeros((1, z.shape[1])), np.cumsum(z, axis=0)])
        cd = np.concatenate([[0.0], np.cumsum(d)])
        size[k - 1:] = (cd[k:] - cd[:-k]) / k
        direction[k - 1:] = np.sqrt((((cz[k:] - cz[:-k]) / k) ** 2).mean(axis=1))
    return size, direction


def run_agent(job):
    task, seed, levels, counts, parent = job
    import mujoco
    import torch
    torch.set_num_threads(1)
    start = time.perf_counter()
    DRQ, env_preprocessing = er.import_repo()
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    rng = np.random.default_rng(seed + 12345)
    humanoid = task == x1.HUMANOID

    def make_env():
        return env_preprocessing.Env(task, seed + er.EVAL_SEED_OFFSET, eval_env=True)

    env = make_env()
    agent = lp.load_targets(er.load_agent(DRQ, env, os.path.join(ROOT, 'weights'), task, seed),
                            os.path.join(ROOT, 'weights'), task, seed)
    max_action = env.max_action
    env_nominal_probe = make_env()
    env_nominal_probe.reset()

    nominal = x1.rollout(env, agent, counts['nominal'], spec)
    cal, test = nominal[:counts['cal']], nominal[counts['cal']:]
    e_cal, _ = x1.embed(agent, np.concatenate([ep['obs'][:-1] for ep in cal]),
                        np.concatenate([ep['act'] for ep in cal]) / max_action,
                        np.concatenate([ep['obs'][1:] for ep in cal]))
    mu, sigma = e_cal.mean(axis=0), np.maximum(e_cal.std(axis=0), 1e-8)

    def standardise(s, a, s_next):
        e, _ = x1.embed(agent, s, a / max_action, s_next)
        return (e - mu) / sigma

    # ---------------------------------------------------------------- traces
    tr = {k: [] for k in ['d', 'd_fix'] + [f'{stat}{k}{v}' for stat in ('size', 'dir') for k in KS[1:]
                                           for v in ('', '_fix')]}
    episodes, checks = [], {'replay_max_abs_diff': 0.0, 'warnings': 0}

    def trace(eps, source, factor, level):
        src_mass = level if factor == 'mass' else 1.0
        for i, ep in enumerate(eps):
            checks['warnings'] += ep['warnings']
            variants = {'': standardise(ep['obs'][:-1], ep['act'], ep['obs'][1:])}
            if humanoid and src_mass != 1.0:
                variants['_fix'] = standardise(x1.scale_mass_features(ep['obs'][:-1], 1.0 / src_mass), ep['act'],
                                               x1.scale_mass_features(ep['obs'][1:], 1.0 / src_mass))
            else:
                variants['_fix'] = variants['']
            for v, z in variants.items():
                d = size_and_direction(z)
                tr['d' + v].append(d)
                for k in KS[1:]:
                    size, direction = trailing(z, d, k)
                    tr[f'size{k}{v}'].append(size)
                    tr[f'dir{k}{v}'].append(direction)
            episodes.append({'source': source, 'factor': factor, 'level': level, 'episode': i, 'ret': ep['ret'],
                             'steps': ep['steps'], 'terminated': ep['terminated']})

    trace(cal, 'nominal_cal', 'nominal', 1.0)
    trace(test, 'nominal_test', 'nominal', 1.0)
    sources = {'nominal_test': test}
    for sd in NOISE:
        sources[f'noise_{sd:g}'] = x1.rollout(env, agent, counts['noise'], spec, noise_sd=sd, rng=rng)
        trace(sources[f'noise_{sd:g}'], f'noise_{sd:g}', 'nominal', 1.0)
    segments = {name: x1.pick_segments(eps, counts['seg']['nominal_test' if name == 'nominal_test' else 'noise'], rng)
                for name, eps in sources.items()}

    # ---------------------------------------------------------------- matched probes in blocks
    rows = {k: [] for k in ('source', 'src_factor', 'src_level', 'step_factor', 'step_level', 'seg', 'k', 'block',
                            'size', 'dir', 'size_fix', 'dir_fix')}

    def measure(name, eps, seg, src_factor, src_level, src_mass, probe_env, step_factor, step_level):
        ep_idx, step_idx, seg_idx = seg
        s = np.stack([eps[i]['obs'][t] for i, t in zip(ep_idx, step_idx)])
        a = np.stack([eps[i]['greedy'][t] for i, t in zip(ep_idx, step_idx)])
        snaps = np.stack([eps[i]['snap'][t] for i, t in zip(ep_idx, step_idx)])
        s_next = x1.probe(probe_env, spec, snaps, a)
        if step_factor == src_factor and step_level == src_level and not name.startswith('noise'):
            recorded = np.stack([eps[i]['obs'][t + 1] for i, t in zip(ep_idx, step_idx)])
            checks['replay_max_abs_diff'] = max(checks['replay_max_abs_diff'], float(np.abs(s_next - recorded).max()))
        step_mass = step_level if step_factor == 'mass' else 1.0
        s_in = s
        if humanoid and step_mass != src_mass:
            s_in = x1.scale_mass_features(s, step_mass / src_mass)
        z = standardise(s_in, a, s_next)
        if humanoid and (step_mass != 1.0 or src_mass != 1.0):
            z_fix = standardise(x1.scale_mass_features(s, 1.0 / src_mass), a,
                                x1.scale_mass_features(s_next, 1.0 / step_mass))
        else:
            z_fix = z
        out = {k: [] for k in ('seg', 'k', 'block', 'size', 'dir', 'size_fix', 'dir_fix')}
        for seg_id in np.unique(seg_idx):
            sel = np.flatnonzero(seg_idx == seg_id)          # consecutive steps of one episode
            for k in KS:
                for b in range(len(sel) // k):
                    block = sel[b * k:(b + 1) * k]
                    out['seg'].append(seg_id)
                    out['k'].append(k)
                    out['block'].append(b)
                    for v, zz in (('', z), ('_fix', z_fix)):
                        out['size' + v].append(size_and_direction(zz[block]).mean())
                        out['dir' + v].append(np.sqrt((zz[block].mean(axis=0) ** 2).mean()))
        n = len(out['seg'])
        rows['source'].append(np.full(n, SOURCE_CODE[name]))
        rows['src_factor'].append(np.full(n, FACTOR_CODE[src_factor]))
        rows['src_level'].append(np.full(n, src_level))
        rows['step_factor'].append(np.full(n, FACTOR_CODE[step_factor]))
        rows['step_level'].append(np.full(n, step_level))
        for key, values in out.items():
            rows[key].append(np.array(values))

    for name, eps in sources.items():
        measure(name, eps, segments[name], 'nominal', 1.0, 1.0, env_nominal_probe, 'nominal', 1.0)

    for factor in FACTORS:
        for level in levels:
            if parent not in (os.getpid(), os.getppid()):
                os._exit(1)   # the launcher was stopped: stop too, so --resume never races an orphan
            env_p = make_env()
            er.apply_physics(env_p, factor, level)
            shifted = x1.rollout(env_p, agent, counts['shift'], spec)
            trace(shifted, 'shifted', factor, level)
            seg = x1.pick_segments(shifted, counts['seg']['shifted'], rng)
            src_mass = level if factor == 'mass' else 1.0
            for name, eps in sources.items():
                measure(name, eps, segments[name], 'nominal', 1.0, 1.0, env_p, factor, level)
            measure('shifted', shifted, seg, factor, level, src_mass, env_p, factor, level)
            measure('shifted', shifted, seg, factor, level, src_mass, env_nominal_probe, 'nominal', 1.0)

    os.makedirs(os.path.join(OUT, 'data'), exist_ok=True)
    path = os.path.join(OUT, 'data', f'{task}+{seed}.npz')
    np.savez_compressed(path + '.tmp.npz', episodes=json.dumps(episodes), checks=json.dumps(checks),
                        **{k: np.concatenate(v) for k, v in rows.items()},
                        **{'tr_' + k: np.concatenate(v).astype(np.float32) for k, v in tr.items()})
    os.replace(path + '.tmp.npz', path)
    falls = sum(ep['terminated'] for ep in episodes)
    return (f'{task} seed {seed:>2}: {len(episodes)} episodes ({falls} terminated), '
            f'{sum(len(v) for v in rows["k"])} blocks, nominal return {np.mean([ep["ret"] for ep in nominal]):.0f}, '
            f'replay max |diff| {checks["replay_max_abs_diff"]:.3g}, sim warnings {checks["warnings"]}, '
            f'{time.perf_counter() - start:.0f} s')


def set_out(path):
    global OUT
    OUT = path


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
        counts = {'nominal': 4, 'cal': 2, 'noise': 2, 'shift': 2, 'seg': {'nominal_test': 5, 'noise': 5, 'shifted': 5}}
    os.makedirs(OUT, exist_ok=True)
    jobs = [(task, seed, levels, counts, os.getpid()) for task in args.tasks for seed in args.seeds]
    if args.resume:
        jobs = [j for j in jobs if not os.path.exists(os.path.join(OUT, 'data', f'{j[0]}+{j[1]}.npz'))]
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


if __name__ == '__main__':
    main()
