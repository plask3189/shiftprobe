"""Experiment 3, step 1: collect 20-step windows of experience under many physics settings.

Frozen pretrained DR.Q agents; nothing is trained here. Rollout and replay code is reused from
exp1_residuals/run.py. Per agent this writes two files under exp3_context/out/data/:

    <task>+<seed>.train.npz     windows from the 25 training physics settings (nominal; mass, friction,
                                gravity at 8 levels each) plus nominal physics with action noise 0.3
                                (labelled nominal), and the effect signatures of the training settings.
    <task>+<seed>.heldout.npz   windows from physics never used in training: interpolation and
                                extrapolation levels, compound changes, fresh nominal episodes, nominal
                                with action noise 0.1 and 0.3; counterfactual matched transitions; the
                                effect signatures of the held-out settings.

train.py reads only the first file. Everything that could leak held-out physics is kept in the second.

Effect signature of a setting P: a fixed set of nominal-physics (state, action) probes is replayed for
one step under P and under nominal physics; the signature is s'_P - s'_nominal per probe, in units of
the nominal per-dimension standard deviation of s' - s. Probes are stratified by which feet touch the
ground and by stride-phase quartile, with equal numbers per stratum, and half of them use the greedy
action plus Gaussian noise (sd 0.3), so that contact-only effects (friction) are represented.

Counterfactual matched transitions: nominal windows whose steps are each replayed independently under a
held-out setting. They hold states and actions fixed, but they are NOT contiguous changed-physics
trajectories.

Humanoid: every stored observation has its mass-dependent features divided by the mass factor of the
physics it was rendered in (exp1's 'fix'), so mass cannot be read directly from the observation.

Usage (from DR.Q/):
    .venv/bin/python -W ignore exp3_context/collect.py --workers 6 --resume
    .venv/bin/python -W ignore exp3_context/collect.py --smoke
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

OUT = os.path.join(ROOT, 'exp3_context', 'out')
FACTORS = ['mass', 'friction', 'gravity']
TRAIN_LEVELS = [0.5, 0.65, 0.8, 0.9, 1.1, 1.25, 1.5, 2.0]
INTERP_LEVELS = [0.58, 0.72, 0.85, 1.18, 1.38, 1.75]
EXTRAP_LEVELS = [0.4, 2.5]
COMPOUND = [(a, b, la, lb) for a, b in (('mass', 'gravity'), ('mass', 'friction'), ('friction', 'gravity'))
            for la, lb in ((0.75, 1.25), (1.25, 0.75))]
SEG = x1.SEG_LEN
N_PROBES = 400
FEET = {'Gym-Humanoid-v4': ['right_foot', 'left_foot'], 'Gym-Walker2d-v4': ['foot_geom', 'foot_left_geom'],
        'Gym-HalfCheetah-v4': ['bfoot', 'ffoot'],
        'Gym-Ant-v4': ['left_ankle_geom', 'right_ankle_geom', 'third_ankle_geom', 'fourth_ankle_geom']}


def setting_name(setting):
    return 'nominal' if not setting else ','.join(f'{f}={l:g}' for f, l in sorted(setting.items()))


def train_settings():
    return [{}] + [{f: l} for f in FACTORS for l in TRAIN_LEVELS]


def heldout_settings():
    """List of (kind, setting)."""
    out = [('interp', {f: l}) for f in FACTORS for l in INTERP_LEVELS]
    out += [('extrap', {f: l}) for f in FACTORS for l in EXTRAP_LEVELS]
    out += [('compound', {a: la, b: lb}) for a, b, la, lb in COMPOUND]
    return out


def foot_contacts(env, snaps, spec, task):
    """Boolean array (steps, feet): which foot geoms touch the floor in each stored simulator state."""
    import mujoco
    model, data = er.mj_handles(env)
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
    feet = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in FEET[task]]
    out = np.zeros((len(snaps), len(feet)), dtype=bool)
    for t, x in enumerate(snaps):
        mujoco.mj_setState(model, data, x, spec)
        mujoco.mj_forward(model, data)
        for c in data.contact[:data.ncon]:
            pair = (c.geom1, c.geom2)
            if floor in pair:
                other = pair[0] if pair[1] == floor else pair[1]
                if other in feet:
                    out[t, feet.index(other)] = True
    return out


def stride_phase_quartile(contact_ref):
    """Quartile (0-3) of the time since the reference foot's last touchdown, as a share of that stride; -1 outside a stride."""
    q = np.full(len(contact_ref), -1)
    touch = np.flatnonzero(contact_ref[1:] & ~contact_ref[:-1]) + 1
    for a, b in zip(touch, touch[1:]):
        q[a:b] = np.minimum((np.arange(b - a) * 4) // (b - a), 3)
    return q


def choose_probes(strata, n, rng):
    """Pick n indices with equal numbers per stratum (round robin over strata that still have members)."""
    pools = {k: list(rng.permutation(np.flatnonzero(strata == k))) for k in np.unique(strata) if k >= 0}
    chosen = []
    while len(chosen) < n and any(pools.values()):
        for k in sorted(pools):
            if pools[k] and len(chosen) < n:
                chosen.append(pools[k].pop())
    return np.array(sorted(chosen))


def run_agent(job):
    task, seed, counts, parent = job
    import mujoco
    import torch
    torch.set_num_threads(1)
    start = time.perf_counter()
    DRQ, env_preprocessing = er.import_repo()
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    rng = np.random.default_rng(seed + 54321)
    humanoid = task == x1.HUMANOID

    def make_env(setting=None):
        env = env_preprocessing.Env(task, seed + er.EVAL_SEED_OFFSET, eval_env=True)
        for factor, level in sorted((setting or {}).items()):
            er.apply_physics(env, factor, level)
        return env

    def fix(obs, setting):
        """Observation with the mass leak removed (Humanoid only)."""
        mass = (setting or {}).get('mass', 1.0)
        return x1.scale_mass_features(obs, 1.0 / mass) if humanoid and mass != 1.0 else np.asarray(obs, dtype=np.float64)

    env = make_env()
    agent = lp.load_targets(er.load_agent(DRQ, env, os.path.join(ROOT, 'weights'), task, seed),
                            os.path.join(ROOT, 'weights'), task, seed)
    nominal_probe_env = make_env()
    nominal_probe_env.reset()
    checks = {'warnings': 0, 'replay_max_abs_diff': 0.0}
    episode_log = []

    def windows(eps, n, setting, use_greedy=False):
        """Up to n full 20-step windows: (s, a, s2, episode index, first step)."""
        ep_idx, step_idx, seg_idx = x1.pick_segments(eps, n, rng)
        s, a, s2, ep_of, first = [], [], [], [], []
        for seg in np.unique(seg_idx):
            sel = np.flatnonzero(seg_idx == seg)
            if len(sel) < SEG:
                continue
            i, t0 = ep_idx[sel[0]], step_idx[sel[0]]
            s.append(fix(eps[i]['obs'][t0:t0 + SEG], setting))
            a.append(eps[i]['greedy' if use_greedy else 'act'][t0:t0 + SEG])
            s2.append(fix(eps[i]['obs'][t0 + 1:t0 + SEG + 1], setting))
            ep_of.append(i)
            first.append(t0)
        if not s:
            dim_s, dim_a = eps[0]['obs'].shape[1], eps[0]['act'].shape[1]
            return (np.zeros((0, SEG, dim_s)), np.zeros((0, SEG, dim_a)), np.zeros((0, SEG, dim_s)),
                    np.zeros(0, int), np.zeros(0, int))
        return np.stack(s), np.stack(a), np.stack(s2), np.array(ep_of), np.array(first)

    def log(eps, group, name):
        checks['warnings'] += sum(ep['warnings'] for ep in eps)
        episode_log.extend({'group': group, 'setting': name, 'episode': i, 'ret': ep['ret'], 'steps': ep['steps'],
                            'terminated': ep['terminated']} for i, ep in enumerate(eps))

    # ------------------------------------------------------------ nominal physics
    nominal = x1.rollout(env, agent, counts['nominal_train'] + counts['heldout'], spec)
    nom_train, nom_held = nominal[:counts['nominal_train']], nominal[counts['nominal_train']:]
    log(nom_train, 'train', 'nominal')
    log(nom_held, 'heldout', 'nominal')
    noise_train = x1.rollout(env, agent, counts['train'], spec, noise_sd=0.3, rng=rng)
    log(noise_train, 'train', 'nominal+noise0.3')

    # ------------------------------------------------------------ effect-signature probes (nominal states)
    snaps = np.concatenate([ep['snap'] for ep in nom_train])
    greedy = np.concatenate([ep['greedy'] for ep in nom_train])
    strata = []
    offset = 0
    for ep in nom_train:
        contact = foot_contacts(nominal_probe_env, ep['snap'], spec, task)
        config = contact @ (1 << np.arange(contact.shape[1])) if contact.shape[1] <= 2 else contact.sum(axis=1)
        phase = stride_phase_quartile(contact[:, 0])
        strata.append(np.where(phase >= 0, config * 4 + phase, -1))
        offset += len(ep['snap'])
    strata = np.concatenate(strata)
    probe_idx = choose_probes(strata, counts['probes'], rng)
    probe_snaps, probe_strata = snaps[probe_idx], strata[probe_idx]
    probe_actions = greedy[probe_idx].copy()
    noisy = rng.permutation(len(probe_idx))[:len(probe_idx) // 2]
    probe_actions[noisy] = np.clip(probe_actions[noisy] + rng.normal(0.0, 0.3 * env.max_action,
                                                                     size=probe_actions[noisy].shape),
                                   -env.max_action, env.max_action)
    probe_noisy = np.zeros(len(probe_idx), dtype=bool)
    probe_noisy[noisy] = True
    probe_next_nominal = x1.probe(nominal_probe_env, spec, probe_snaps, probe_actions)
    # scale: nominal per-dimension sd of s' - s, floored so that near-constant dimensions do not dominate
    step = np.concatenate([ep['obs'][1:] - ep['obs'][:-1] for ep in nom_train])
    sig_scale = step.std(axis=0)
    sig_scale = np.maximum(sig_scale, 0.1 * np.median(sig_scale[sig_scale > 0]))

    def signature(env_p, setting):
        nxt = fix(x1.probe(env_p, spec, probe_snaps, probe_actions), setting)
        return np.clip((nxt - probe_next_nominal) / sig_scale, -20, 20).astype(np.float32)

    # ------------------------------------------------------------ training physics
    tr = {k: [] for k in ('s', 'a', 's2', 'setting', 'noise', 'episode', 'first')}
    tr_names, tr_sig = [], []

    def add(store, w, setting_id, noise, episode_offset=0):
        s, a, s2, ep_of, first = w
        store['s'].append(s)
        store['a'].append(a)
        store['s2'].append(s2)
        store['setting'].append(np.full(len(s), setting_id))
        store['noise'].append(np.full(len(s), noise))
        store['episode'].append(ep_of + episode_offset)
        store['first'].append(first)

    for sid, setting in enumerate(train_settings()):
        if parent not in (os.getpid(), os.getppid()):
            os._exit(1)
        name = setting_name(setting)
        tr_names.append(name)
        if not setting:
            add(tr, windows(nom_train, 2 * counts['windows_train'], setting), sid, 0.0)
            add(tr, windows(noise_train, counts['windows_train'], setting), sid, 0.3, episode_offset=1000)
            tr_sig.append(np.zeros((len(probe_idx), len(sig_scale)), dtype=np.float32))
            continue
        env_p = make_env(setting)
        eps = x1.rollout(env_p, agent, counts['train'], spec)
        log(eps, 'train', name)
        add(tr, windows(eps, counts['windows_train'], setting), sid, 0.0)
        tr_sig.append(signature(env_p, setting))

    # replay check: recorded nominal transitions are reproduced exactly from their stored simulator states
    ep0 = nom_held[0]
    replay = x1.probe(nominal_probe_env, spec, ep0['snap'][:200], ep0['act'][:200])
    checks['replay_max_abs_diff'] = float(np.abs(replay - ep0['obs'][1:201]).max())

    # ------------------------------------------------------------ held-out physics
    ho = {k: [] for k in ('s', 'a', 's2', 'setting', 'noise', 'episode', 'first')}
    ho_names, ho_kinds, ho_sig, ho_levels = [], [], [], []
    add(ho, windows(nom_held, 2 * counts['windows_heldout'], {}), 0, 0.0)
    ho_names.append('nominal')
    ho_kinds.append('nominal')
    ho_levels.append({})
    ho_sig.append(np.zeros((len(probe_idx), len(sig_scale)), dtype=np.float32))
    for j, sd in enumerate((0.1, 0.3)):
        eps = x1.rollout(env, agent, counts['heldout'], spec, noise_sd=sd, rng=rng)
        log(eps, 'heldout', f'nominal+noise{sd:g}')
        add(ho, windows(eps, counts['windows_heldout'], {}), 0, sd, episode_offset=1000 * (j + 1))
    # nominal windows to be replayed under every held-out setting (greedy actions, so they can be re-applied)
    m_ep, m_step, m_seg = x1.pick_segments(nom_held, counts['windows_heldout'], rng)
    keep = np.isin(m_seg, [g for g in np.unique(m_seg) if (m_seg == g).sum() == SEG])
    m_ep, m_step = m_ep[keep], m_step[keep]
    m_snap = np.stack([nom_held[i]['snap'][t] for i, t in zip(m_ep, m_step)])
    m_act = np.stack([nom_held[i]['act'][t] for i, t in zip(m_ep, m_step)])
    m_s = np.stack([nom_held[i]['obs'][t] for i, t in zip(m_ep, m_step)]).reshape(-1, SEG, len(sig_scale))
    matched = {'s2': [x1.probe(nominal_probe_env, spec, m_snap, m_act).reshape(m_s.shape)], 'setting': [0]}
    recorded = np.stack([nom_held[i]['obs'][t + 1] for i, t in zip(m_ep, m_step)]).reshape(m_s.shape)
    checks['replay_max_abs_diff'] = max(checks['replay_max_abs_diff'], float(np.abs(matched['s2'][0] - recorded).max()))

    for kind, setting in heldout_settings()[:counts['n_heldout_settings']]:
        if parent not in (os.getpid(), os.getppid()):
            os._exit(1)
        sid, name = len(ho_names), setting_name(setting)
        ho_names.append(name)
        ho_kinds.append(kind)
        ho_levels.append(setting)
        env_p = make_env(setting)
        eps = x1.rollout(env_p, agent, counts['heldout'], spec)
        log(eps, 'heldout', name)
        add(ho, windows(eps, counts['windows_heldout'], setting), sid, 0.0)
        ho_sig.append(signature(env_p, setting))
        matched['s2'].append(fix(x1.probe(env_p, spec, m_snap, m_act), setting).reshape(m_s.shape))
        matched['setting'].append(sid)

    os.makedirs(os.path.join(OUT, 'data'), exist_ok=True)
    stem = os.path.join(OUT, 'data', f'{task}+{seed}')
    cat = lambda store: {k: np.concatenate(v).astype(np.float32 if k in ('s', 'a', 's2', 'noise') else np.int32)
                         for k, v in store.items()}
    common = dict(max_action=env.max_action, probe_strata=probe_strata, probe_noisy=probe_noisy)
    np.savez_compressed(stem + '.train.tmp.npz', names=json.dumps(tr_names), sig=np.stack(tr_sig), sig_scale=sig_scale,
                        settings=json.dumps(train_settings()), **common, **cat(tr))
    np.savez_compressed(stem + '.heldout.tmp.npz', names=json.dumps(ho_names), kinds=json.dumps(ho_kinds),
                        settings=json.dumps(ho_levels), sig=np.stack(ho_sig), matched_s=m_s.astype(np.float32),
                        matched_a=m_act.reshape(len(m_s), SEG, -1).astype(np.float32),
                        matched_s2=np.stack(matched['s2']).astype(np.float32),
                        matched_setting=np.array(matched['setting']), episodes=json.dumps(episode_log),
                        checks=json.dumps(checks), **common, **cat(ho))
    os.replace(stem + '.heldout.tmp.npz', stem + '.heldout.npz')
    os.replace(stem + '.train.tmp.npz', stem + '.train.npz')     # written last: its presence marks the agent done
    n_strata = len(np.unique(probe_strata))
    return (f'{task} seed {seed:>2}: {sum(len(v) for v in tr["s"])} training windows, '
            f'{sum(len(v) for v in ho["s"])} held-out windows, {len(probe_idx)} probes in {n_strata} strata, '
            f'nominal return {np.mean([ep["ret"] for ep in nominal]):.0f}, replay max |diff| '
            f'{checks["replay_max_abs_diff"]:.3g}, sim warnings {checks["warnings"]}, {time.perf_counter() - start:.0f} s')


def set_out(path):
    global OUT
    OUT = path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tasks', nargs='+', default=es.ALL_TASKS)
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(0, 100, 10)))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='One seed, small counts; writes to out/smoke.')
    args = parser.parse_args()
    global OUT
    counts = {'nominal_train': 10, 'train': 6, 'heldout': 4, 'windows_train': 60, 'windows_heldout': 40,
              'probes': N_PROBES, 'n_heldout_settings': len(heldout_settings())}
    if args.smoke:
        OUT = os.path.join(OUT, 'smoke')
        args.seeds = args.seeds[:1]
        counts.update(nominal_train=3, train=2, heldout=2, windows_train=20, windows_heldout=10, probes=80)
    os.makedirs(OUT, exist_ok=True)
    jobs = [(task, seed, counts, os.getpid()) for task in args.tasks for seed in args.seeds]
    if args.resume:
        jobs = [j for j in jobs if not os.path.exists(os.path.join(OUT, 'data', f'{j[0]}+{j[1]}.train.npz'))]
    log = open(os.path.join(OUT, 'collect.log'), 'a')

    def say(text):
        print(text, flush=True)
        log.write(text + '\n')
        log.flush()

    say(f'--- {time.strftime("%Y-%m-%d %H:%M:%S")}: {len(jobs)} agent(s), {args.workers} worker(s)')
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
