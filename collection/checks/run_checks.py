"""Checks added in review. Needs weights/ (see README). Writes data/checks/<task>+<seed>.npz, one per agent.

1. Simple, non-learned scores on the released windows, from the agent's own prediction residual:
   size          mean standardized residual size over a window
   mahalanobis   Mahalanobis distance of the residual, averaged over a window; mean and shrunk covariance from
                 nominal training windows without action noise
2. Ant only: mean return under every held-out setting with the torso-height rule switched off (4 episodes, same
   environment seed for all settings, without MuJoCo state carried over between settings).
3. Humanoid only: do the inertia inputs (cinert) depend on gravity or friction when the state is held fixed?

Run from collection/:  python checks/run_checks.py --workers 6
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

COLL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(COLL)
sys.path[:0] = [COLL, os.path.join(COLL, 'exp3_context')]
WINDOWS, OUT = os.path.join(ROOT, 'data', 'windows'), os.path.join(ROOT, 'data', 'checks')
SHRINK = 0.1


def run(job):
    task, seed = job
    import torch
    torch.set_num_threads(1)
    import evaluate_robustness as er
    import evaluate_sharpened as es
    import train as x3
    start = time.perf_counter()
    agent, z, names, max_action, norm, x, setting = x3.prepare(task, seed, WINDOWS)
    h = np.load(os.path.join(WINDOWS, f'{task}+{seed}.heldout.npz'))
    m, sd = norm['resid']
    ref = (z['setting'] == 0) & (z['noise'] == 0)
    flat = x['resid'][ref].reshape(-1, x['resid'].shape[2]).astype(np.float64)
    mu, cov = flat.mean(0), np.cov(flat.T)
    cov = (1 - SHRINK) * cov + SHRINK * np.trace(cov) / len(cov) * np.eye(len(cov))
    white = np.linalg.cholesky(np.linalg.inv(cov))

    def scores(s, a, s2):
        r = x3.standardise(x3.features(agent, s, a, s2, max_action)['resid'], (m, sd))
        return x3.hand_summaries(r)[:, 0], np.linalg.norm((r - mu) @ white, axis=2).mean(axis=1)

    out = {}
    held = scores(h['s'], h['a'], h['s2'])
    matched = [scores(h['matched_s'], h['matched_a'], s2) for s2 in h['matched_s2']]
    for i, name in enumerate(('size', 'mahalanobis')):
        out[f'{name}_heldout'], out[f'{name}_matched'] = held[i], np.stack([q[i] for q in matched])
    DRQ, pre = er.import_repo()
    if task == 'Gym-Ant-v4':
        ret = []
        for st in json.loads(str(h['settings'])):
            env = pre.Env(es.env_name_for(task, 'off'), seed + er.EVAL_SEED_OFFSET, eval_env=True)
            for f, l in sorted(st.items()):
                er.apply_physics(env, f, l)
            row = []
            for _ in range(4):
                state, done = env.reset(), False
                while not done:
                    state, _, term, trunc = env.step(agent.select_action(np.array(state), use_exploration=False))
                    done = term or trunc
                row.append(env.ep_total_reward)
            ret.append(row)
        out['ant_returns_without_rule'] = np.array(ret)
    if task == 'Gym-Humanoid-v4':
        import mujoco
        env = pre.Env(task, seed + er.EVAL_SEED_OFFSET, eval_env=True)
        state, rows = env.reset(), []
        model, data = er.mj_handles(env)
        states = []
        for _ in range(200):
            states.append((data.qpos.copy(), data.qvel.copy()))
            state, _, term, trunc = env.step(agent.select_action(np.array(state), use_exploration=False))
            if term or trunc:
                break
        base = None
        for st in ({}, {'gravity': 2.0}, {'friction': 2.0}, {'mass': 2.0}):
            e2 = pre.Env(task, seed + er.EVAL_SEED_OFFSET, eval_env=True)
            e2.reset()
            for f, l in st.items():
                er.apply_physics(e2, f, l)
            mo, da = er.mj_handles(e2)
            v = []
            for q, qd in states:
                da.qpos[:], da.qvel[:] = q, qd
                mujoco.mj_forward(mo, da)
                v.append(da.cinert.ravel().copy() / st.get('mass', 1.0))
            v = np.stack(v)
            base = v if base is None else base
            rows.append(np.abs(v - base).max() / np.abs(base).max())
        out['cinert_rel_change_gravity_friction_mass'] = np.array(rows[1:])
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, f'{task}+{seed}.npz'), **out)
    return f'{task} {seed}: {time.perf_counter() - start:.0f} s'


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--workers', type=int, default=6)
    args = p.parse_args()
    jobs = [(f'Gym-{t}-v4', s) for t in ('Ant', 'Humanoid', 'Walker2d', 'HalfCheetah') for s in range(0, 100, 10)]
    with mp.get_context('spawn').Pool(args.workers) as pool:
        for i, line in enumerate(pool.imap_unordered(run, jobs), 1):
            print(f'[{i}/{len(jobs)}] {line}', flush=True)
