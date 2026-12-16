"""Experiment 3, step 2: train the context encoders and embed the held-out windows.

Arms (the 2 x 2 is A-D; E and F are the pretrained-feature control):

    arm  input                                              positives
    A    raw       [s, a, s' - s]                           same physics setting
    B    raw                                                similar effect on transitions
    C    residual  target_zs(s') - predicted latent         same physics setting
    D    residual                                           similar effect on transitions
    E    latent    [zs(s), a, target_zs(s') - zs(s)]        same physics setting
    F    latent                                             similar effect on transitions

Identical for every arm: encoder (common.make_encoder, only the input width differs), Adam 3e-4,
3,000 steps, the batch schedule (16 settings x 16 windows, nominal always present), and the seeds.

Loss: soft-target contrastive. For anchor i the target over the other windows of the batch is
q_ij proportional to w(setting_i, setting_j); loss = cross-entropy(q_i, softmax(cos_ij / 0.1)).
    same physics    w = 1 if the settings are equal, else 0
    similar effect  w = exp(-D^2 / 2 h^2), D = RMS distance between effect signatures,
                    h = (multiplier) x median nearest-neighbour distance among the training settings

Held-out integrity. Training (fit_agent) opens only <agent>.train.npz. Input standardisation, the
residual's mu and sigma, the signature distances and h all come from that file. The held-out file is
opened by embed_heldout(), after every encoder of the agent is trained and frozen, and only to push
windows through the frozen encoders.

Bandwidth validation (--validate_h): 5 of the 25 TRAINING settings are withheld, the effect-pairing
arms are trained on the other 20 with each multiplier in {0.5, 1, 2}, and each is scored by how well a
ridge probe on the embedding predicts the effect signature of the withheld training settings. No
held-out physics is involved. Choice per environment is written to out/h_choice.json.

Writes exp3_context/out/runs/<task>+<seed>.npz (embeddings, labels are in the data files) and logs.

Usage (from DR.Q/):
    .venv/bin/python -W ignore exp3_context/train.py --validate_h --tasks Gym-Humanoid-v4 --seeds 0 10 20 --workers 6
    .venv/bin/python -W ignore exp3_context/train.py --train_seeds 3 --workers 6 --resume
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.chdir(ROOT)
import common as cm  # noqa: E402
import evaluate_robustness as er  # noqa: E402
import evaluate_sharpened as es  # noqa: E402
import latent_probe as lp  # noqa: E402

OUT = os.path.join(ROOT, 'exp3_context', 'out')
ARMS = {'A': ('raw', 'same'), 'B': ('raw', 'effect'), 'C': ('resid', 'same'), 'D': ('resid', 'effect'),
        'E': ('latent', 'same'), 'F': ('latent', 'effect')}
INPUTS = ['raw', 'resid', 'latent']
STEPS = int(os.environ.get('EXP3_STEPS', 3000))    # the environment variable is for smoke tests only
LR, N_SETTINGS, N_PER = 3e-4, 16, 16
H_MULTS = [0.5, 1.0, 2.0]
WITHHELD = ['mass=0.65', 'mass=1.5', 'friction=0.8', 'friction=1.5', 'gravity=1.25']   # training settings, for h only
CLIP = 10.0


def load_agent(task, seed):
    DRQ, env_preprocessing = er.import_repo()
    env = env_preprocessing.Env(task, seed + er.EVAL_SEED_OFFSET, eval_env=True)
    return lp.load_targets(er.load_agent(DRQ, env, os.path.join(ROOT, 'weights'), task, seed),
                           os.path.join(ROOT, 'weights'), task, seed)


def features(agent, s, a, s2, max_action):
    """Unstandardised inputs of the three kinds for windows (W, T, .): dict kind -> (W, T, dim) float32."""
    import torch
    W, T = s.shape[:2]
    sf, af, s2f = (torch.from_numpy(v.reshape(W * T, -1).astype(np.float32)) for v in (s, a / max_action, s2))
    out = {'raw': [], 'resid': [], 'latent': []}
    with torch.no_grad():
        for i in range(0, W * T, 8192):
            si, ai, s2i = sf[i:i + 8192], af[i:i + 8192], s2f[i:i + 8192]
            zs = agent.encoder.zs(si)
            predicted = agent.encoder.model_all(zs, ai)[1]
            zt = agent.encoder_target.zs(s2i)
            out['raw'].append(torch.cat([si, ai, s2i - si], dim=1))
            out['resid'].append(zt - predicted)
            out['latent'].append(torch.cat([zs, ai, zt - zs], dim=1))
    return {k: torch.cat(v).numpy().reshape(W, T, -1) if W else np.zeros((0, T, 1), np.float32) for k, v in out.items()}


def standardise(x, norm):
    mean, std = norm
    return np.clip((x - mean) / std, -CLIP, CLIP).astype(np.float32)


def hand_summaries(resid_std):
    """The history experiment's 20-step summaries of standardised residuals: (average size, size of the average)."""
    size = np.sqrt((resid_std ** 2).mean(axis=2)).mean(axis=1)
    direction = np.sqrt((resid_std.mean(axis=1) ** 2).mean(axis=1))
    return np.stack([size, direction], axis=1)


def batch_schedule(setting, allowed, steps, seed):
    """Index batches (steps, 256): 16 settings (nominal = 0 always) x 16 windows, sampled with replacement."""
    rng = np.random.default_rng(seed)
    by_setting = {k: np.flatnonzero(setting == k) for k in allowed}
    others = [k for k in allowed if k != 0 and len(by_setting[k])]
    out = np.empty((steps, N_SETTINGS * N_PER), dtype=np.int64)
    for t in range(steps):
        chosen = [0] + list(rng.choice(others, size=N_SETTINGS - 1, replace=False))
        out[t] = np.concatenate([rng.choice(by_setting[k], size=N_PER, replace=True) for k in chosen])
    return out


def pair_weights(pairing, dist, h):
    return np.eye(len(dist)) if pairing == 'same' else np.exp(-dist ** 2 / (2 * h ** 2))


def train_encoder(x, setting, weights, schedule, seed):
    """Train one encoder. Returns (encoder, loss curve sampled every 50 steps)."""
    import torch
    encoder = cm.make_encoder(x.shape[2], seed)
    opt = torch.optim.Adam(encoder.parameters(), lr=LR)
    xt, st = torch.from_numpy(x), torch.from_numpy(setting.astype(np.int64))
    wt = torch.from_numpy(weights.astype(np.float32))
    eye = torch.eye(schedule.shape[1], dtype=torch.bool)
    curve = []
    for t, idx in enumerate(schedule):
        idx = torch.from_numpy(idx)
        assert len(idx) == N_SETTINGS * N_PER and len(torch.unique(st[idx])) == N_SETTINGS
        z = encoder(xt[idx])
        logits = (z @ z.T / cm.TEMPERATURE).masked_fill(eye, -1e9)
        q = wt[st[idx]][:, st[idx]].masked_fill(eye, 0.0)
        q = q / q.sum(dim=1, keepdim=True)
        loss = -(q * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if t % 50 == 0 or t == len(schedule) - 1:
            curve.append(float(loss))
    encoder.eval()
    return encoder, np.array(curve)


def load_training(task, seed, data_dir):
    """Everything training may see: the agent's TRAINING file only."""
    path = os.path.join(data_dir, f'{task}+{seed}.train.npz')
    assert path.endswith('.train.npz')
    z = np.load(path)
    names = json.loads(str(z['names']))
    assert names[0] == 'nominal'
    return z, names


def prepare(task, seed, data_dir):
    import torch
    torch.set_num_threads(1)
    agent = load_agent(task, seed)
    z, names = load_training(task, seed, data_dir)
    max_action = float(z['max_action'])
    feats = features(agent, z['s'], z['a'], z['s2'], max_action)
    setting, noise = z['setting'], z['noise']
    reference = (setting == 0) & (noise == 0)                     # greedy nominal training windows
    norm = {}
    for kind, x in feats.items():
        flat = x[reference].reshape(-1, x.shape[2]).astype(np.float64)
        std = flat.std(axis=0)
        norm[kind] = (flat.mean(axis=0), np.maximum(std, 0.05 * np.median(std[std > 0])))
    x = {kind: standardise(feats[kind], norm[kind]) for kind in feats}
    return agent, z, names, max_action, norm, x, setting


def validate_agent(job):
    task, seed, data_dir, parent = job
    start = time.perf_counter()
    agent, z, names, _, _, x, setting = prepare(task, seed, data_dir)
    held = [names.index(n) for n in WITHHELD]
    kept = [k for k in range(len(names)) if k not in held]
    sig = z['sig']
    dist = cm.signature_distances(sig[kept])
    nn = cm.nearest_neighbour_median(dist)
    full = np.full((len(names), len(names)), np.nan)
    basis = cm.effect_basis(sig[kept])
    target = cm.effect_scores(sig, basis)
    in_kept, in_held = np.isin(setting, kept), np.isin(setting, held)
    schedule = batch_schedule(setting, kept, STEPS, seed * 1000 + 7)
    rows = []
    for mult in H_MULTS:
        full[np.ix_(kept, kept)] = pair_weights('effect', dist, mult * nn)
        w = full[np.ix_(kept, kept)]
        other = (w.sum(axis=1) - 1) / (len(kept) - 1)             # mean weight on a different setting
        for kind in INPUTS:
            if parent not in (os.getpid(), os.getppid()):
                os._exit(1)
            encoder, curve = train_encoder(x[kind], setting, np.nan_to_num(full), schedule, seed * 1000)
            emb = cm.embed_windows(encoder, x[kind])
            predict = cm.ridge_fit(emb[in_kept], target[setting[in_kept]])
            score = cm.r2(predict(emb[in_held]), target[setting[in_held]], target[setting[in_kept]].mean(axis=0))
            rows.append({'task': task, 'seed': seed, 'input': kind, 'h_mult': mult, 'h': mult * nn,
                         'r2_withheld_training_settings': score, 'mean_weight_other_setting': float(other.mean()),
                         'loss_first': curve[0], 'loss_last': curve[-1]})
    q = np.quantile(dist[np.triu_indices(len(dist), 1)], [0.05, 0.25, 0.5, 0.75, 0.95])
    return rows, (f'{task} seed {seed:>2}: signature distance quantiles 5/25/50/75/95% = '
                  + ' '.join(f'{v:.3f}' for v in q) + f', median nearest neighbour {nn:.3f}, '
                  f'{time.perf_counter() - start:.0f} s')


def embed_heldout(task, seed, data_dir, agent, max_action, norm, encoders):
    """Push held-out windows through frozen encoders. Called only after all of this agent's training is done."""
    z = np.load(os.path.join(data_dir, f'{task}+{seed}.heldout.npz'))
    out = {}
    feats = features(agent, z['s'], z['a'], z['s2'], max_action)
    xs = {kind: standardise(feats[kind], norm[kind]) for kind in feats}
    out['hand_heldout'] = hand_summaries(xs['resid'])
    m_s, m_a, m_s2 = z['matched_s'], z['matched_a'], z['matched_s2']
    xm = []
    for j in range(len(m_s2)):
        f = features(agent, m_s, m_a, m_s2[j], max_action)
        xm.append({kind: standardise(f[kind], norm[kind]) for kind in f})
    out['hand_matched'] = np.stack([hand_summaries(v['resid']) for v in xm])
    for key, (kind, encoder) in encoders.items():
        out[f'{key}_heldout'] = cm.embed_windows(encoder, xs[kind])
        out[f'{key}_matched'] = np.stack([cm.embed_windows(encoder, v[kind]) for v in xm])
    return out


def fit_agent(job):
    task, seed, data_dir, run_dir, train_seeds, h_mult, parent = job
    start = time.perf_counter()
    agent, z, names, max_action, norm, x, setting = prepare(task, seed, data_dir)
    dist = cm.signature_distances(z['sig'])
    h = h_mult * cm.nearest_neighbour_median(dist)
    allowed = list(range(len(names)))
    encoders, out, curves = {}, {}, {}
    for ts in range(train_seeds):
        schedule = batch_schedule(setting, allowed, STEPS, seed * 1000 + ts)      # shared by all arms
        for arm, (kind, pairing) in ARMS.items():
            if parent not in (os.getpid(), os.getppid()):
                os._exit(1)
            encoder, curve = train_encoder(x[kind], setting, pair_weights(pairing, dist, h), schedule, seed * 1000 + ts)
            encoders[f'{arm}_s{ts}'] = (kind, encoder)
            curves[f'{arm}_s{ts}'] = curve
    for kind in INPUTS:                                            # untrained references
        encoders[f'rand-{kind}_s0'] = (kind, cm.make_encoder(x[kind].shape[2], seed * 1000).eval())
    for key, (kind, encoder) in encoders.items():
        out[f'{key}_train'] = cm.embed_windows(encoder, x[kind])
        if key in curves:
            out[f'{key}_loss'] = curves[key]
    out['hand_train'] = hand_summaries(x['resid'])
    out.update(embed_heldout(task, seed, data_dir, agent, max_action, norm, encoders))   # training is finished
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, f'{task}+{seed}.npz')
    np.savez_compressed(path + '.tmp.npz', h=h, h_mult=h_mult, train_seeds=train_seeds, **out)
    os.replace(path + '.tmp.npz', path)
    drop = np.mean([c[-1] / c[0] for c in curves.values()])
    return (f'{task} seed {seed:>2}: {len(curves)} encoders, h = {h:.3f} (x{h_mult:g}), final/initial loss {drop:.2f}, '
            f'{time.perf_counter() - start:.0f} s')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tasks', nargs='+', default=es.ALL_TASKS)
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(0, 100, 10)))
    parser.add_argument('--train_seeds', type=int, default=3)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--validate_h', action='store_true')
    parser.add_argument('--out', default=OUT, help='Output root (out/smoke for the smoke test).')
    args = parser.parse_args()
    data_dir, run_dir = os.path.join(args.out, 'data'), os.path.join(args.out, 'runs')
    log = open(os.path.join(args.out, 'train.log'), 'a')

    def say(text):
        print(text, flush=True)
        log.write(text + '\n')
        log.flush()

    agents = [(t, s) for t in args.tasks for s in args.seeds
              if os.path.exists(os.path.join(data_dir, f'{t}+{s}.train.npz'))]
    choice_path = os.path.join(args.out, 'h_choice.json')
    start = time.perf_counter()
    pool = mp.get_context('spawn').Pool(args.workers) if args.workers > 1 else None
    run = (lambda f, jobs: pool.imap_unordered(f, jobs)) if pool else (lambda f, jobs: map(f, jobs))

    if args.validate_h:
        say(f'--- {time.strftime("%Y-%m-%d %H:%M:%S")}: bandwidth validation, {len(agents)} agent(s)')
        rows = []
        for r, line in run(validate_agent, [(t, s, data_dir, os.getpid()) for t, s in agents]):
            rows += r
            say(f'[{time.perf_counter() - start:.0f} s] {line}')
        path = os.path.join(args.out, 'h_validation.csv')
        old = list(csv.DictReader(open(path))) if os.path.exists(path) else []
        old = [r for r in old if (r['task'], int(r['seed'])) not in set(agents)]
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(old + rows)
        choice = json.load(open(choice_path)) if os.path.exists(choice_path) else {}
        for task in args.tasks:
            mean = {m: np.mean([float(r['r2_withheld_training_settings']) for r in rows
                                if r['task'] == task and float(r['h_mult']) == m]) for m in H_MULTS}
            choice[task] = max(mean, key=mean.get)
            say(f'{task}: mean R2 on withheld training settings by multiplier '
                + ', '.join(f'x{m:g}: {v:.3f}' for m, v in mean.items()) + f' -> x{choice[task]:g}')
        json.dump(choice, open(choice_path, 'w'), indent=1)
    else:
        choice = json.load(open(choice_path))
        jobs = [(t, s, data_dir, run_dir, args.train_seeds, choice[t], os.getpid()) for t, s in agents
                if not (args.resume and os.path.exists(os.path.join(run_dir, f'{t}+{s}.npz')))]
        say(f'--- {time.strftime("%Y-%m-%d %H:%M:%S")}: training, {len(jobs)} agent(s), '
            f'{args.train_seeds} seed(s) per arm, {args.workers} worker(s)')
        for i, line in enumerate(run(fit_agent, jobs)):
            say(f'[{i + 1}/{len(jobs)}, {time.perf_counter() - start:.0f} s] {line}')
    say(f'--- finished in {time.perf_counter() - start:.0f} s')
    if pool:
        pool.close()


if __name__ == '__main__':
    main()
