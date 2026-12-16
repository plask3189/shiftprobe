"""Robustness evaluation of the published, pretrained DR.Q agents.

Measurement only: nothing is trained and no algorithm code is changed.
Only encoder.pt and policy.pt are loaded, with torch.load(weights_only=True).
No pickled .npy file is read; Agent.load() and load_experiment() are never called.

One factor is changed at a time on the evaluation environment:
    mass        all body masses (and inertias, i.e. a uniform density change) x level
    friction    sliding friction of every geom x level (see note below)
    gravity     gravity vector x level
    obs_noise   Gaussian noise on the observation the agent sees,
                std = level x per-dimension std measured on the unmodified episodes
    act_noise   Gaussian noise on the normalised action (std = level), then clipped
                to [-1, 1], the same way the repo applies exploration noise

Friction note: MuJoCo uses max(friction of geom A, friction of geom B) for a
contact. Scaling only the floor geom would do nothing whenever the foot has the
larger coefficient, so the sliding coefficient of all geoms is scaled. In these
tasks body geoms only collide with the floor, so this scales the friction of
every ground contact by exactly `level`. The friction MuJoCo actually used in
contacts is recorded as proof.

Usage (Phase 1 smoke test):
    python evaluate_robustness.py --tasks Gym-Walker2d-v4 --seeds 0 --episodes 10 \
        --out results/robustness_phase1.csv
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
import types

import numpy as np

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

FACTOR_LEVELS = {
    'mass': [0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
    'friction': [0.25, 0.5, 1.0, 1.5, 2.0],
    'gravity': [0.75, 1.0, 1.25],
    'obs_noise': [0.0, 0.01, 0.05, 0.1],
    'act_noise': [0.0, 0.05, 0.1, 0.2],
}
NOMINAL_LEVEL = {'mass': 1.0, 'friction': 1.0, 'gravity': 1.0, 'obs_noise': 0.0, 'act_noise': 0.0}
CSV_COLUMNS = ['task', 'seed', 'factor', 'level', 'episode', 'return', 'steps']
EVAL_SEED_OFFSET = 100  # the repo builds its evaluation env with seed + 100


# --------------------------------------------------------------------------
# Loading the repo code and the agent
# --------------------------------------------------------------------------
def import_repo():
    """Import the unmodified repo modules.

    Two shims, both outside the repo's files and neither touching the algorithm:
    * env_preprocessing.py imports humanoid_bench unconditionally. It is not in
      requirements.txt and is not needed for Gym tasks, so an empty placeholder
      module is registered if it is not installed.
    * buffer.ReplayBuffer hard-codes torch.device('cuda') for storage, so
      DRQ.Agent cannot be constructed on a CPU-only Mac. Acting only needs the
      buffer's `state_shape` (and `size` when exploring), so the 1M-transition
      buffer is replaced by a stub exposing those two attributes.
    """
    drq_dir = os.path.join(REPO_ROOT, 'DRQ')
    if drq_dir not in sys.path:
        sys.path.insert(0, drq_dir)
    try:
        import humanoid_bench  # noqa: F401
    except ImportError:
        sys.modules['humanoid_bench'] = types.ModuleType('humanoid_bench')

    import buffer
    import DRQ
    import env_preprocessing

    class ActingOnlyBuffer:
        def __init__(self, obs_shape, action_dim, max_action, pixel_obs, device,
                     history=1, horizon=1, max_size=1e6, batch_size=256,
                     prioritized=True, initial_priority=1, normalize_actions=True):
            # Same computation as buffer.ReplayBuffer.__init__.
            self.state_shape = [obs_shape[0] * history]
            if pixel_obs:
                self.state_shape += [obs_shape[1], obs_shape[2]]
            self.size = 0

    buffer.ReplayBuffer = ActingOnlyBuffer
    return DRQ, env_preprocessing


def load_agent(DRQ, env, weights_dir, task, seed):
    import torch
    device = torch.device('cpu')
    # Default hyperparameters from the code (hp={}).
    agent = DRQ.Agent(env.obs_shape, env.action_dim, env.max_action,
                      env.pixel_obs, env.discrete, device, env.history)
    folder = os.path.join(weights_dir, f'DRQ+{task}+{seed}')
    for name in ('encoder', 'policy'):
        state_dict = torch.load(os.path.join(folder, f'{name}.pt'), weights_only=True, map_location='cpu')
        module = getattr(agent, name)
        expected = {k: tuple(v.shape) for k, v in module.state_dict().items()}
        found = {k: tuple(v.shape) for k, v in state_dict.items()}
        if expected != found:
            missing = sorted(set(expected) - set(found))
            unexpected = sorted(set(found) - set(expected))
            wrong = {k: (expected[k], found[k]) for k in expected if k in found and expected[k] != found[k]}
            raise SystemExit(
                f'STATE DICT MISMATCH for {folder}/{name}.pt against the default architecture.\n'
                f'  missing keys: {missing}\n  unexpected keys: {unexpected}\n'
                f'  shape differences (expected, found): {wrong}')
        module.load_state_dict(state_dict, strict=True)
        module.eval()
    return agent


# --------------------------------------------------------------------------
# Physics perturbations
# --------------------------------------------------------------------------
def mj_handles(env):
    unwrapped = env.env.env.unwrapped  # Env -> GymPreprocessing -> gym env
    return unwrapped.model, unwrapped.data


def apply_physics(env, factor, level):
    """Modify the MuJoCo model in place. Returns a before/after record."""
    import mujoco
    model, data = mj_handles(env)
    record = {}
    if factor == 'mass':
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(model.nbody)]
        before = model.body_mass.copy()
        inertia_before = model.body_inertia.copy()
        model.body_mass[:] = before * level
        model.body_inertia[:] = inertia_before * level
        mujoco.mj_setConst(model, data)  # recompute constants derived from mass
        record = {
            'parameter': 'model.body_mass (body_inertia scaled by the same factor)',
            'bodies': names,
            'before': before.round(6).tolist(),
            'after': model.body_mass.round(6).tolist(),
            'total_mass_before': float(before.sum()),
            'total_mass_after': float(model.body_mass.sum()),
            'inertia_ratio_after_over_before': float(
                model.body_inertia[1:].sum() / inertia_before[1:].sum()),
        }
    elif factor == 'friction':
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(model.ngeom)]
        before = model.geom_friction[:, 0].copy()
        model.geom_friction[:, 0] = before * level
        record = {
            'parameter': 'model.geom_friction[:, 0] (sliding), all geoms',
            'geoms': names,
            'before': before.round(6).tolist(),
            'after': model.geom_friction[:, 0].round(6).tolist(),
        }
    elif factor == 'gravity':
        before = model.opt.gravity.copy()
        model.opt.gravity[:] = before * level
        record = {
            'parameter': 'model.opt.gravity',
            'before': before.tolist(),
            'after': model.opt.gravity.tolist(),
        }
    elif factor == 'tilt':
        # Side slope: level is an angle in degrees. Gravity keeps its size but is rotated about the x axis (the
        # direction of travel), which for the robot is the same as standing on ground that slopes sideways.
        # Positive angles pull towards -y (the robot's right). Planar robots (Walker2d, HalfCheetah) cannot move
        # in y, so for them only the vertical part, |g| cos(angle), has any effect.
        before = model.opt.gravity.copy()
        g, a = float(np.linalg.norm(before)), np.deg2rad(level)
        model.opt.gravity[:] = [0.0, -g * np.sin(a), -g * np.cos(a)]
        record = {
            'parameter': 'model.opt.gravity rotated about the x axis by level degrees (side slope)',
            'before': before.tolist(),
            'after': model.opt.gravity.tolist(),
        }
    return record


# --------------------------------------------------------------------------
# Episodes
# --------------------------------------------------------------------------
def run_setting(env_preprocessing, DRQ, weights_dir, task, seed, factor, level, episodes,
                obs_std=None, collect_obs=False):
    """Run `episodes` episodes of one (factor, level) setting on a fresh env.

    A fresh environment is built for every setting with the same seed, so the
    sequence of initial states is identical across settings and a nominal
    level reproduces the unmodified run exactly.
    """
    env = env_preprocessing.Env(task, seed + EVAL_SEED_OFFSET, eval_env=True)
    agent = load_agent(DRQ, env, weights_dir, task, seed)
    record = apply_physics(env, factor, level)
    model, data = mj_handles(env)

    factor_index = (['nominal'] + list(FACTOR_LEVELS)).index(factor)
    rng = np.random.default_rng([seed, factor_index, int(round(level * 10000))])
    max_action = env.max_action

    returns, lengths, observations = [], [], []
    contact_friction = set()
    floor_contacts, other_contacts, other_contacts_with_friction = 0, 0, 0
    start = time.perf_counter()
    for ep in range(episodes):
        state, terminated, truncated = env.reset(), False, False
        while not (terminated or truncated):
            if collect_obs:
                observations.append(np.array(state, dtype=np.float64))
            agent_state = np.array(state)
            if factor == 'obs_noise' and level > 0:
                agent_state = agent_state + rng.standard_normal(agent_state.shape) * level * obs_std
            action = agent.select_action(agent_state, use_exploration=False)
            if factor == 'act_noise' and level > 0:
                noisy = action / max_action + rng.standard_normal(action.shape) * level
                action = np.clip(noisy, -1, 1) * max_action
            state, _, terminated, truncated = env.step(action)
            if factor == 'friction' and ep == 0:
                for i in range(data.ncon):
                    contact = data.contact[i]
                    if 0 in (int(contact.geom[0]), int(contact.geom[1])):  # geom 0 is the floor
                        floor_contacts += 1
                        contact_friction.add(round(float(contact.friction[0]), 6))
                    else:
                        other_contacts += 1
                        other_contacts_with_friction += int(contact.dim > 1)
        returns.append(float(env.ep_total_reward))
        lengths.append(int(env.ep_timesteps))
    elapsed = time.perf_counter() - start

    if factor == 'friction':
        record['floor_contact_friction_used_by_mujoco_episode0'] = sorted(contact_friction)
        record['episode0_contact_counts'] = {
            'floor': floor_contacts, 'body_body': other_contacts,
            'body_body_with_friction': other_contacts_with_friction}
    out = {
        'task': task, 'seed': seed, 'factor': factor, 'level': level,
        'returns': returns, 'lengths': lengths, 'elapsed': elapsed, 'record': record,
    }
    if collect_obs:
        out['obs_std'] = np.stack(observations).std(axis=0)
    return out


def evaluate_agent(job):
    task, seed, episodes, weights_dir, factors = job
    import torch
    torch.set_num_threads(1)
    DRQ, env_preprocessing = import_repo()
    common = (env_preprocessing, DRQ, weights_dir, task, seed)

    results = []
    nominal = run_setting(*common, 'nominal', 1.0, episodes, collect_obs=True)
    obs_std = nominal['obs_std']
    nominal['record'] = {'obs_std_per_dimension': obs_std.round(6).tolist(),
                         'obs_dimensions_with_zero_std': int((obs_std == 0).sum())}
    results.append(nominal)

    checks = []
    for factor in factors:
        for level in FACTOR_LEVELS[factor]:
            res = run_setting(*common, factor, level, episodes, obs_std=obs_std)
            results.append(res)
            if level == NOMINAL_LEVEL[factor]:
                checks.append({
                    'task': task, 'seed': seed, 'factor': factor, 'level': level,
                    'identical_to_nominal': res['returns'] == nominal['returns'],
                    'max_abs_diff': float(np.max(np.abs(np.array(res['returns']) - np.array(nominal['returns'])))),
                })
    for res in results:
        res.pop('obs_std', None)
    return results, checks


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tasks', nargs='+', required=True)
    parser.add_argument('--seeds', nargs='+', type=int, required=True)
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--factors', nargs='*', default=list(FACTOR_LEVELS),
                        help='Subset of factors; pass no value for the unmodified run only.')
    parser.add_argument('--weights_dir', default=os.path.join(REPO_ROOT, 'weights'))
    parser.add_argument('--out', default=os.path.join(REPO_ROOT, 'results', 'robustness.csv'))
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()

    jobs = [(task, seed, args.episodes, args.weights_dir, args.factors)
            for task in args.tasks for seed in args.seeds]
    print(f'{len(jobs)} agent(s), {args.episodes} episodes per setting, factors: {args.factors}', flush=True)

    params_path = os.path.splitext(args.out)[0] + '_params.json'
    all_records, all_checks = [], []
    total_steps, total_elapsed = 0, 0.0
    wall_start = time.perf_counter()

    with open(args.out, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)

        def handle(output):
            nonlocal total_steps, total_elapsed
            results, checks = output
            for res in results:
                for ep, (ret, length) in enumerate(zip(res['returns'], res['lengths'])):
                    writer.writerow([res['task'], res['seed'], res['factor'], res['level'], ep, repr(ret), length])
                steps = sum(res['lengths'])
                total_steps += steps
                total_elapsed += res['elapsed']
                print(f"{res['task']} seed {res['seed']:>2} {res['factor']:>9} {res['level']:<6g} "
                      f"mean {np.mean(res['returns']):9.1f}  sd {np.std(res['returns'], ddof=1):8.1f}  "
                      f"min {np.min(res['returns']):9.1f}  max {np.max(res['returns']):9.1f}  "
                      f"mean steps {np.mean(res['lengths']):6.1f}  {steps / res['elapsed']:7.0f} steps/s", flush=True)
                if res['record']:
                    text = json.dumps(res['record'])
                    print('    ' + (text if len(text) < 1500 else text[:1500] + ' ...[full record in params json]'), flush=True)
                all_records.append({k: res[k] for k in ('task', 'seed', 'factor', 'level', 'record')})
            f.flush()
            all_checks.extend(checks)

        if args.workers > 1:
            with mp.get_context('spawn').Pool(args.workers) as pool:
                for output in pool.imap_unordered(evaluate_agent, jobs):
                    handle(output)
        else:
            for job in jobs:
                handle(evaluate_agent(job))

    # Workers finish in arbitrary order; rewrite the CSV in a stable order.
    with open(args.out, newline='') as f:
        rows = list(csv.reader(f))
    order = ['nominal'] + list(FACTOR_LEVELS)
    body = sorted(rows[1:], key=lambda r: (r[0], int(r[1]), order.index(r[2]), float(r[3]), int(r[4])))
    with open(args.out, 'w', newline='') as f:
        csv.writer(f).writerows([rows[0]] + body)
    all_records.sort(key=lambda r: (r['task'], r['seed'], order.index(r['factor']), r['level']))
    json.dump(all_records, open(params_path, 'w'), indent=1)
    wall = time.perf_counter() - wall_start

    print('\nNominal-level checks (must be identical to the unmodified run):')
    for c in all_checks:
        print(f"  {c['task']} seed {c['seed']} {c['factor']} level {c['level']}: "
              f"{'PASS' if c['identical_to_nominal'] else 'FAIL'} (max abs diff {c['max_abs_diff']:.3g})")
    print(f'\nTotal env steps: {total_steps}')
    print(f'Episode time summed over workers: {total_elapsed:.1f} s -> {total_steps / total_elapsed:.0f} steps/s per process')
    print(f'Wall time: {wall:.1f} s with {args.workers} worker(s)')
    print(f'Wrote {args.out} and {params_path}')
    if not all(c['identical_to_nominal'] for c in all_checks):
        raise SystemExit('FAILED: a nominal level did not reproduce the unmodified run.')


if __name__ == '__main__':
    main()
