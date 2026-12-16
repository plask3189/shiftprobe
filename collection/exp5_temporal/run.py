"""Experiment 5: order-aware context encoders on residual histories. Arms and rules: PREREG.md.

Reuses Experiment 3's data (exp3_context/out/data), agents, loss, batch schedule, bandwidth and seeds.
Nothing is collected and no agent is trained. The only change is the encoder: the average over the 20
steps is replaced by a GRU read in order (and, as a control, by the same GRU on shuffled steps).

Writes exp5_temporal/out/runs/<task>+<seed>.npz with Experiment 3's key layout, and a log. Resumable.

Usage (from DR.Q/):
    .venv/bin/python -W ignore exp5_temporal/run.py --workers 3 --resume
    EXP3_STEPS=100 .venv/bin/python -W ignore exp5_temporal/run.py --tasks Gym-Ant-v4 --seeds 0 --out exp5_temporal/out/smoke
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
sys.path.insert(0, os.path.join(ROOT, 'exp3_context'))
os.chdir(ROOT)
import common as cm  # noqa: E402
import evaluate_sharpened as es  # noqa: E402
import train as x3  # noqa: E402  (exp3_context/train.py)

DATA = os.path.join(ROOT, 'exp3_context', 'out', 'data')
EXP3_RUNS = os.path.join(ROOT, 'exp3_context', 'out', 'runs')
OUT = os.path.join(ROOT, 'exp5_temporal', 'out')
GRU_DIM = 128
EVAL_PERM_SEED = 12345
# arm -> (input kind, pairing, shuffle steps)
ARMS = {'Cg': ('resid', 'same', False), 'Dg': ('resid', 'effect', False),
        'Cs': ('resid', 'same', True), 'Ds': ('resid', 'effect', True),
        'Cga': ('resact', 'same', False), 'Dga': ('resact', 'effect', False),
        'Eg': ('latent', 'same', False), 'Fg': ('latent', 'effect', False)}


def make_seq_encoder(in_dim, seed):
    import torch
    from torch import nn
    torch.manual_seed(seed)

    class SeqEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.step = nn.Sequential(nn.Linear(in_dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
            self.gru = nn.GRU(256, GRU_DIM, batch_first=True)
            self.head = nn.Sequential(nn.Linear(GRU_DIM, 256), nn.ReLU(), nn.Linear(256, cm.EMB_DIM))

        def forward(self, x):                       # x: (windows, steps, in_dim), steps in time order
            _, last = self.gru(self.step(x))
            return nn.functional.normalize(self.head(last[-1]), dim=1)

    return SeqEncoder()


def permute_steps(x, generator):
    """Independently permute the steps of every window. x: (windows, steps, dim) tensor."""
    import torch
    order = torch.rand(x.shape[0], x.shape[1], generator=generator).argsort(dim=1)
    return torch.gather(x, 1, order[:, :, None].expand(-1, -1, x.shape[2]))


def train_seq_encoder(x, setting, weights, schedule, seed, shuffle):
    """Experiment 3's train_encoder with the order-aware encoder; same loss, optimiser and batches."""
    import torch
    encoder = make_seq_encoder(x.shape[2], seed)
    opt = torch.optim.Adam(encoder.parameters(), lr=x3.LR)
    xt, st = torch.from_numpy(x), torch.from_numpy(setting.astype(np.int64))
    wt = torch.from_numpy(weights.astype(np.float32))
    eye = torch.eye(schedule.shape[1], dtype=torch.bool)
    gen = torch.Generator().manual_seed(seed + 777)
    curve = []
    for t, idx in enumerate(schedule):
        idx = torch.from_numpy(idx)
        xb = permute_steps(xt[idx], gen) if shuffle else xt[idx]
        z = encoder(xb)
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


def embed(encoder, x, shuffle):
    import torch
    gen = torch.Generator().manual_seed(EVAL_PERM_SEED)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 1024):
            xb = torch.from_numpy(x[i:i + 1024])
            out.append(encoder(permute_steps(xb, gen) if shuffle else xb).numpy())
    return np.concatenate(out) if out else np.zeros((0, cm.EMB_DIM), dtype=np.float32)


def inputs(x, act_dim):
    """resid, resact = (residual, action), latent = (z, a, z' - z); all standardised as in Experiment 3."""
    r = x['resid'].shape[-1]
    action = x['latent'][..., r:r + act_dim]
    return {'resid': x['resid'], 'resact': np.concatenate([x['resid'], action], axis=-1).astype(np.float32),
            'latent': x['latent']}


def fit_agent(job):
    task, seed, run_dir, train_seeds, h_mult, parent = job
    start = time.perf_counter()
    agent, z, names, max_action, norm, x, setting = x3.prepare(task, seed, DATA)
    act_dim = z['a'].shape[2]
    xin = inputs(x, act_dim)
    dist = cm.signature_distances(z['sig'])
    h = h_mult * cm.nearest_neighbour_median(dist)
    weights = {p: x3.pair_weights(p, dist, h) for p in ('same', 'effect')}
    allowed = list(range(len(names)))
    encoders, out, curves = {}, {}, {}
    for ts in range(train_seeds):
        schedule = x3.batch_schedule(setting, allowed, x3.STEPS, seed * 1000 + ts)      # Experiment 3's schedule
        if ts == 0:                                              # reproduction check: Experiment 3's D
            encoder, curve = x3.train_encoder(xin['resid'], setting, weights['effect'], schedule, seed * 1000)
            encoders['Dx_s0'] = ('resid', False, encoder)
            curves['Dx_s0'] = curve
        for arm, (kind, pairing, shuffle) in ARMS.items():
            if parent is not None and os.getppid() != parent:   # the launcher was killed
                os._exit(1)
            encoder, curve = train_seq_encoder(xin[kind], setting, weights[pairing], schedule, seed * 1000 + ts, shuffle)
            encoders[f'{arm}_s{ts}'] = (kind, shuffle, encoder)
            curves[f'{arm}_s{ts}'] = curve
    for key, (kind, shuffle, encoder) in encoders.items():
        out[f'{key}_train'] = embed(encoder, xin[kind], shuffle)
        out[f'{key}_loss'] = curves[key]

    # ---- training is finished; only now is the held-out file opened
    zh = np.load(os.path.join(DATA, f'{task}+{seed}.heldout.npz'))
    feats = x3.features(agent, zh['s'], zh['a'], zh['s2'], max_action)
    xh = inputs({kind: x3.standardise(feats[kind], norm[kind]) for kind in feats}, act_dim)
    xm = []
    for j in range(len(zh['matched_s2'])):
        f = x3.features(agent, zh['matched_s'], zh['matched_a'], zh['matched_s2'][j], max_action)
        xm.append(inputs({kind: x3.standardise(f[kind], norm[kind]) for kind in f}, act_dim))
    for key, (kind, shuffle, encoder) in encoders.items():
        out[f'{key}_heldout'] = embed(encoder, xh[kind], shuffle)
        out[f'{key}_matched'] = np.stack([embed(encoder, v[kind], shuffle) for v in xm])
    stored = np.load(os.path.join(EXP3_RUNS, f'{task}+{seed}.npz'))
    repro = float(np.abs(out['Dx_s0_heldout'] - stored['D_s0_heldout']).max())

    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, f'{task}+{seed}.npz')
    np.savez_compressed(path + '.tmp.npz', h=h, h_mult=h_mult, train_seeds=train_seeds, steps=x3.STEPS,
                        repro_max_abs_diff=repro, **out)
    os.replace(path + '.tmp.npz', path)
    return (f'{task} seed {seed:>2}: {len(curves)} encoders, Dx vs stored D max |diff| {repro:.2e}, '
            f'{time.perf_counter() - start:.0f} s')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tasks', nargs='+', default=es.ALL_TASKS)
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(0, 100, 10)))
    parser.add_argument('--train_seeds', type=int, default=2)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--out', default=OUT)
    args = parser.parse_args()
    run_dir = os.path.join(args.out, 'runs')
    os.makedirs(args.out, exist_ok=True)
    log = open(os.path.join(args.out, 'run.log'), 'a')

    def say(text):
        print(text, flush=True)
        log.write(text + '\n')
        log.flush()

    choice = json.load(open(os.path.join(ROOT, 'exp3_context', 'out', 'h_choice.json')))
    parent = os.getpid() if args.workers > 1 else None
    # seeds outermost, so that every task has agents early if the run is interrupted
    jobs = [(t, s, run_dir, args.train_seeds, choice[t], parent) for s in args.seeds for t in args.tasks
            if os.path.exists(os.path.join(DATA, f'{t}+{s}.train.npz')) and os.path.exists(os.path.join(EXP3_RUNS, f'{t}+{s}.npz'))
            and not (args.resume and os.path.exists(os.path.join(run_dir, f'{t}+{s}.npz')))]
    say(f'--- {time.strftime("%Y-%m-%d %H:%M:%S")}: {len(jobs)} agent(s), {args.train_seeds} seed(s) per arm, '
        f'{args.workers} worker(s), {x3.STEPS} steps')
    start = time.perf_counter()
    pool = mp.get_context('spawn').Pool(args.workers) if args.workers > 1 else None
    results = pool.imap_unordered(fit_agent, jobs) if pool else map(fit_agent, jobs)
    for i, line in enumerate(results):
        say(f'[{i + 1}/{len(jobs)}, {time.perf_counter() - start:.0f} s] {line}')
    say(f'--- finished in {time.perf_counter() - start:.0f} s')
    if pool:
        pool.close()


if __name__ == '__main__':
    main()
