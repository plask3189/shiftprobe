"""Experiment 6, step 1: rollouts with an event at step t0, and per-step window summaries. Rules: PREREG.md.

Frozen pretrained agents; nothing is trained. Per agent this writes exp6_changepoint/out/data/<task>+<seed>.npz with,
for every episode, the summary of the last 20 residuals at each step under three summaries (D, C: encoders
saved by Experiment 5b; P: 32 principal components of nominal training residuals), the centroids of the nominal
training windows, the before/after record of every physics change, and the checks of PREREG.md.

Usage (from DR.Q/):
    .venv/bin/python -W ignore exp6_changepoint/collect.py --workers 3 --resume
    .venv/bin/python -W ignore exp6_changepoint/collect.py --smoke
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
sys.path.insert(0, os.path.join(ROOT, 'exp3_context'))
sys.path.insert(0, os.path.join(ROOT, 'exp5_temporal'))
os.chdir(ROOT)
import evaluate_robustness as er  # noqa: E402
import evaluate_sharpened as es  # noqa: E402
import train as x3  # noqa: E402     (exp3_context/train.py)
import anytime as x5  # noqa: E402   (exp5_temporal/anytime.py)

_spec = importlib.util.spec_from_file_location('exp1_run', os.path.join(ROOT, 'exp1_residuals', 'run.py'))
x1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(x1)

DATA3 = os.path.join(ROOT, 'exp3_context', 'out', 'data')
MODELS5 = os.path.join(ROOT, 'exp5_temporal', 'out', 'anytime', 'models')
RUNS5 = os.path.join(ROOT, 'exp5_temporal', 'out', 'anytime', 'runs')
OUT = os.path.join(ROOT, 'exp6_changepoint', 'out')
SEED_OFFSET = 6000
WINDOW, HORIZON, T0_RANGE, T0_RANGE_NOISY = 20, 100, (150, 251), (60, 101)
SWITCHES = [{f: l} for f in ('mass', 'friction', 'gravity') for l in (0.72, 1.38)]
ENCODERS = {'D': 'Dmt_s0', 'C': 'Cmt_s0'}
N_PCS = 32


def name_of(setting):
    return ','.join(f'{f}={l:g}' for f, l in sorted(setting.items()))


def conditions(counts):
    """List of (condition, setting or None, baseline noise sd, event, episodes)."""
    out = [('calibration', None, 0.0, None, counts['base']), ('none', None, 0.0, None, counts['base']),
           ('stumble', None, 0.0, 'stumble', counts['base']), ('strong_stumble', None, 0.0, 'strong', counts['base']),
           ('jitter', None, 0.0, 'jitter', counts['base'])]
    out += [('switch', s, 0.0, 'switch', counts['switch']) for s in SWITCHES]
    out += [('noisy_none', None, 0.3, None, counts['base'])]
    out += [('noisy_switch', s, 0.3, 'switch', counts['noisy_switch']) for s in SWITCHES]
    return out


class Physics:
    """Change the physics of a running simulator and put it back, keeping the simulator state."""

    def __init__(self, env):
        import mujoco
        self.mujoco, self.env = mujoco, env
        self.model, self.data = er.mj_handles(env)
        self.spec = mujoco.mjtState.mjSTATE_INTEGRATION
        m = self.model
        self.nominal = (m.body_mass.copy(), m.body_inertia.copy(), m.geom_friction.copy(), m.opt.gravity.copy())

    def _keep_state(self, change):
        mj = self.mujoco
        x = np.empty(mj.mj_stateSize(self.model, self.spec))
        mj.mj_getState(self.model, self.data, x, self.spec)
        out = change()
        mj.mj_setState(self.model, self.data, x, self.spec)
        mj.mj_forward(self.model, self.data)
        return out

    def apply(self, setting):
        return self._keep_state(lambda: {f: er.apply_physics(self.env, f, l) for f, l in sorted(setting.items())})

    def restore(self):
        def change():
            m = self.model
            m.body_mass[:], m.body_inertia[:], m.geom_friction[:], m.opt.gravity[:] = self.nominal
            self.mujoco.mj_setConst(m, self.data)
        self._keep_state(change)


def run_episode(env, agent, physics, t0, noise_sd, event, setting, rng, humanoid, max_steps=None):
    """One episode with an event at step t0. Returns observations (mass leak removed), actions, flags."""
    physics.restore()
    state, terminated, truncated = env.reset(), False, False
    obs, acts, mass_at = [np.asarray(state, dtype=np.float64)], [], [1.0]
    mass, t = 1.0, 0
    last = t0 + HORIZON if max_steps is None else max_steps
    while not (terminated or truncated) and t < last:
        if t == t0 and event == 'switch':
            physics.apply(setting)
            mass = setting.get('mass', 1.0)
        g = np.asarray(agent.select_action(np.array(state), use_exploration=False), dtype=np.float64)
        sd = noise_sd
        if (event == 'stumble' and t0 <= t < t0 + 5) or (event == 'jitter' and t >= t0):
            sd = 0.3
        a = g
        if event == 'strong' and t0 <= t < t0 + 5:
            a = rng.uniform(-env.max_action, env.max_action, size=g.shape)
        elif sd:
            a = np.clip(g + rng.normal(0.0, sd * env.max_action, size=g.shape), -env.max_action, env.max_action)
        state, _, terminated, truncated = env.step(a.astype(np.float32))
        acts.append(a)
        obs.append(np.asarray(state, dtype=np.float64))
        mass_at.append(mass)
        t += 1
    obs = np.stack(obs)
    if humanoid:
        for i, m in enumerate(mass_at):
            if m != 1.0:
                obs[i] = x1.scale_mass_features(obs[i], 1.0 / m)
    return obs, np.stack(acts), bool(terminated), float(env.ep_total_reward)


def load_encoders(task, seed, in_dim):
    import torch
    saved = torch.load(os.path.join(MODELS5, f'{task}+{seed}.pt'), weights_only=True, map_location='cpu')
    out = {}
    for key, name in ENCODERS.items():
        assert saved[name]['kind'] == 'resid' and saved[name]['in_dim'] == in_dim
        enc = x5.make_anytime_encoder(in_dim, 0, 'mean')
        enc.load_state_dict(saved[name]['state'])
        out[key] = enc.eval()
    return out


def summarise(encoders, pcs, windows):
    """windows (N, 20, 512) standardised residuals -> dict summary -> (N, 32)."""
    import torch
    out = {}
    with torch.no_grad():
        xt = torch.from_numpy(windows)
        for key, enc in encoders.items():
            out[key] = np.concatenate([enc(xt[i:i + 2048], [WINDOW])[0].numpy() for i in range(0, len(xt), 2048)]) \
                if len(xt) else np.zeros((0, 32), np.float32)
    out['P'] = (windows.mean(axis=1) @ pcs.T).astype(np.float32)
    return out


def run_agent(job):
    task, seed, counts, out_dir, parent = job
    import torch
    torch.set_num_threads(1)
    start = time.perf_counter()
    humanoid = task == x1.HUMANOID
    agent, z, names, max_action, norm, x, setting_tr = x3.prepare(task, seed, DATA3)
    resid_tr = x['resid']
    reference = (setting_tr == 0) & (z['noise'] == 0)
    flat = resid_tr[reference].reshape(-1, resid_tr.shape[2]).astype(np.float64)
    pcs = np.linalg.svd(flat - flat.mean(axis=0), full_matrices=False)[2][:N_PCS].astype(np.float32)
    encoders = load_encoders(task, seed, resid_tr.shape[2])
    centroid = {k: v.mean(axis=0) for k, v in summarise(encoders, pcs, resid_tr[reference]).items()}

    # check 2: the saved D encoder reproduces Experiment 5b's stored held-out embeddings
    zh = np.load(os.path.join(DATA3, f'{task}+{seed}.heldout.npz'))
    xh = x3.standardise(x3.features(agent, zh['s'], zh['a'], zh['s2'], max_action)['resid'], norm['resid'])
    stored = np.load(os.path.join(RUNS5, f'{task}+{seed}.npz'))
    emb_h = summarise(encoders, pcs, xh)
    checks = {'encoder_max_abs_diff': {k: float(np.abs(emb_h[k] - stored[f'{ENCODERS[k][:-3]}_k20_s0_heldout']).max())
                                       for k in ENCODERS}}

    DRQ, env_preprocessing = er.import_repo()
    make_env = lambda: env_preprocessing.Env(task, seed + er.EVAL_SEED_OFFSET + SEED_OFFSET, eval_env=True)

    # check 1: a mid-episode switch to x1.0 reproduces the unswitched episode from the same seed
    rng = np.random.default_rng(0)
    env = make_env()
    base = run_episode(env, agent, Physics(env), 150, 0.0, None, None, rng, humanoid)[0]
    diffs = {}
    for factor in ('mass', 'friction', 'gravity'):
        env = make_env()
        again = run_episode(env, agent, Physics(env), 150, 0.0, 'switch', {factor: 1.0}, rng, humanoid)[0]
        diffs[factor] = float(np.abs(again - base).max()) if again.shape == base.shape else float('inf')
    checks['switch_x1_max_abs_diff'] = diffs

    env = make_env()
    physics = Physics(env)
    rng = np.random.default_rng(seed + 60606)
    records, meta, out = {}, [], {}
    for cond, setting, noise_sd, event, n in conditions(counts):
        if parent not in (os.getpid(), os.getppid()):
            os._exit(1)
        for ep in range(n):
            t0 = int(rng.integers(*(T0_RANGE_NOISY if noise_sd else T0_RANGE)))
            if event == 'switch' and name_of(setting) not in records:      # log the change once, from nominal
                physics.restore()
                env.reset()
                records[name_of(setting)] = physics.apply(setting)
            obs, act, terminated, ret = run_episode(env, agent, physics, t0, noise_sd, event, setting, rng, humanoid)
            T = len(act)
            i = len(meta)
            meta.append({'condition': cond, 'setting': name_of(setting) if setting else '', 't0': t0, 'steps': T,
                         'terminated': terminated, 'ret': ret})
            if T < WINDOW:
                continue
            f = x3.features(agent, obs[None, :-1], act[None], obs[None, 1:], max_action)['resid']
            r = x3.standardise(f, norm['resid'])[0]                                       # (T, 512)
            windows = np.lib.stride_tricks.sliding_window_view(r, WINDOW, axis=0).transpose(0, 2, 1)   # ends at step 19..T-1
            for k, v in summarise(encoders, pcs, np.ascontiguousarray(windows)).items():
                out[f'e{k}_{i}'] = v
    physics.restore()

    os.makedirs(os.path.join(out_dir, 'data'), exist_ok=True)
    path = os.path.join(out_dir, 'data', f'{task}+{seed}.npz')
    np.savez_compressed(path + '.tmp.npz', meta=json.dumps(meta), checks=json.dumps(checks), records=json.dumps(records),
                        **{f'centroid_{k}': v for k, v in centroid.items()}, **out)
    os.replace(path + '.tmp.npz', path)
    short = sum(m['steps'] < m['t0'] + WINDOW for m in meta)
    return (f'{task} seed {seed:>2}: {len(meta)} episodes ({short} ended before t0 + 20), switch x1.0 max |diff| '
            f'{max(diffs.values()):.3g}, encoder max |diff| ' + ', '.join(f'{k} {v:.2e}' for k, v in checks['encoder_max_abs_diff'].items())
            + f', {time.perf_counter() - start:.0f} s')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tasks', nargs='+', default=es.ALL_TASKS)
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(0, 100, 10)))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='One seed per task, few episodes; writes to out/smoke.')
    args = parser.parse_args()
    out_dir = OUT
    counts = {'base': 20, 'switch': 10, 'noisy_switch': 5}
    if args.smoke:
        out_dir = os.path.join(OUT, 'smoke')
        args.seeds = args.seeds[:1]
        counts = {'base': 3, 'switch': 1, 'noisy_switch': 1}
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(t, s, counts, out_dir, os.getpid()) for s in args.seeds for t in args.tasks
            if os.path.exists(os.path.join(MODELS5, f'{t}+{s}.pt'))
            and not (args.resume and os.path.exists(os.path.join(out_dir, 'data', f'{t}+{s}.npz')))]
    log = open(os.path.join(out_dir, 'collect.log'), 'a')

    def say(text):
        print(text, flush=True)
        log.write(text + '\n')
        log.flush()

    say(f'--- {time.strftime("%Y-%m-%d %H:%M:%S")}: {len(jobs)} agent(s), {args.workers} worker(s), counts {counts}')
    start = time.perf_counter()
    pool = mp.get_context('spawn').Pool(args.workers) if args.workers > 1 else None
    results = pool.imap_unordered(run_agent, jobs) if pool else map(run_agent, jobs)
    for i, line in enumerate(results):
        say(f'[{i + 1}/{len(jobs)}, {time.perf_counter() - start:.0f} s] {line}')
    say(f'--- finished in {time.perf_counter() - start:.0f} s')
    if pool:
        pool.close()


if __name__ == '__main__':
    main()
