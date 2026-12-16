"""Experiment 5b: how many steps of history are needed? Rules: PREREG.md, section "Addendum: history length".

Encoders that are graded after 1, 2, 5, 10 and 20 steps during training, so that their summary after any
of those lengths is a trained answer, and that are saved, so that other lengths can be scored later.
Same data, agents, loss, batch schedule, bandwidth and seeds as Experiment 3; a window of length k is the
first k steps of a 20-step window. Nothing is collected and no agent is trained.

Writes exp5_temporal/out/anytime/runs/<task>+<seed>.npz (embeddings, keys {arm}_k{k}_s{ts}_{train|heldout|matched})
and exp5_temporal/out/anytime/models/<task>+<seed>.pt (state dicts only; load with weights_only=True). Resumable.

Usage (from DR.Q/):
    .venv/bin/python -W ignore exp5_temporal/anytime.py --workers 2 --resume
    EXP3_STEPS=100 .venv/bin/python -W ignore exp5_temporal/anytime.py --tasks Gym-Ant-v4 --seeds 0 --out exp5_temporal/out/anytime_smoke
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
sys.path.insert(0, os.path.join(ROOT, 'exp5_temporal'))
os.chdir(ROOT)
import common as cm  # noqa: E402
import evaluate_sharpened as es  # noqa: E402
import train as x3  # noqa: E402  (exp3_context/train.py)
import run as r5  # noqa: E402    (exp5_temporal/run.py)

DATA = os.path.join(ROOT, 'exp3_context', 'out', 'data')
OUT = os.path.join(ROOT, 'exp5_temporal', 'out', 'anytime')
LENGTHS = [1, 2, 5, 10, 20]
# arm -> (input kind, pairing, pooling)
ARMS = {'Cgt': ('resid', 'same', 'gru'), 'Dgt': ('resid', 'effect', 'gru'),
        'Cgat': ('resact', 'same', 'gru'), 'Dgat': ('resact', 'effect', 'gru'),
        'Cmt': ('resid', 'same', 'mean'), 'Dmt': ('resid', 'effect', 'mean')}


def make_anytime_encoder(in_dim, seed, pooling):
    import torch
    from torch import nn
    torch.manual_seed(seed)

    class Anytime(nn.Module):
        def __init__(self):
            super().__init__()
            self.step = nn.Sequential(nn.Linear(in_dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
            width = 256
            if pooling == 'gru':
                self.gru = nn.GRU(256, r5.GRU_DIM, batch_first=True)
                width = r5.GRU_DIM
            self.head = nn.Sequential(nn.Linear(width, 256), nn.ReLU(), nn.Linear(256, cm.EMB_DIM))

        def forward(self, x, lengths):              # -> (len(lengths), windows, EMB_DIM); summary of the first k steps
            h = self.step(x)
            if pooling == 'gru':
                states = self.gru(h)[0]                                              # state after every step
            else:
                states = h.cumsum(dim=1) / torch.arange(1, h.shape[1] + 1)[None, :, None]   # running average
            picked = states[:, [k - 1 for k in lengths]]                              # (windows, lengths, width)
            return nn.functional.normalize(self.head(picked), dim=2).transpose(0, 1)

    return Anytime()


def train_anytime(x, setting, weights, schedule, seed, pooling):
    import torch
    encoder = make_anytime_encoder(x.shape[2], seed, pooling)
    opt = torch.optim.Adam(encoder.parameters(), lr=x3.LR)
    xt, st = torch.from_numpy(x), torch.from_numpy(setting.astype(np.int64))
    wt = torch.from_numpy(weights.astype(np.float32))
    eye = torch.eye(schedule.shape[1], dtype=torch.bool)
    curve = []
    for t, idx in enumerate(schedule):
        idx = torch.from_numpy(idx)
        q = wt[st[idx]][:, st[idx]].masked_fill(eye, 0.0)
        q = q / q.sum(dim=1, keepdim=True)
        loss = 0.0
        for z in encoder(xt[idx], LENGTHS):                      # Experiment 3's loss at every graded length
            logits = (z @ z.T / cm.TEMPERATURE).masked_fill(eye, -1e9)
            loss = loss + -(q * torch.log_softmax(logits, dim=1)).sum(dim=1).mean() / len(LENGTHS)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if t % 50 == 0 or t == len(schedule) - 1:
            curve.append(float(loss))
    encoder.eval()
    return encoder, np.array(curve)


def embed(encoder, x):
    """(len(LENGTHS), windows, EMB_DIM)"""
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 1024):
            out.append(encoder(torch.from_numpy(x[i:i + 1024]), LENGTHS).numpy())
    return np.concatenate(out, axis=1)


def fit_agent(job):
    import torch
    task, seed, out_dir, train_seeds, h_mult, parent = job
    start = time.perf_counter()
    agent, z, names, max_action, norm, x, setting = x3.prepare(task, seed, DATA)
    act_dim = z['a'].shape[2]
    xin = r5.inputs(x, act_dim)
    dist = cm.signature_distances(z['sig'])
    h = h_mult * cm.nearest_neighbour_median(dist)
    weights = {p: x3.pair_weights(p, dist, h) for p in ('same', 'effect')}
    allowed = list(range(len(names)))
    encoders, out = {}, {}
    for ts in range(train_seeds):
        schedule = x3.batch_schedule(setting, allowed, x3.STEPS, seed * 1000 + ts)      # Experiment 3's schedule
        for arm, (kind, pairing, pooling) in ARMS.items():
            if parent is not None and os.getppid() != parent:   # the launcher was killed
                os._exit(1)
            encoder, curve = train_anytime(xin[kind], setting, weights[pairing], schedule, seed * 1000 + ts, pooling)
            encoders[(arm, ts)] = (kind, encoder)
            out[f'{arm}_s{ts}_loss'] = curve

    def store(split, xs):
        for (arm, ts), (kind, encoder) in encoders.items():
            emb = embed(encoder, xs[kind]) if split != 'matched' else np.stack([embed(encoder, v[kind]) for v in xs], axis=1)
            for i, k in enumerate(LENGTHS):
                out[f'{arm}_k{k}_s{ts}_{split}'] = emb[i]

    store('train', xin)
    # ---- training is finished; only now is the held-out file opened
    zh = np.load(os.path.join(DATA, f'{task}+{seed}.heldout.npz'))
    feats = x3.features(agent, zh['s'], zh['a'], zh['s2'], max_action)
    store('heldout', r5.inputs({kind: x3.standardise(feats[kind], norm[kind]) for kind in feats}, act_dim))
    xm = []
    for j in range(len(zh['matched_s2'])):
        f = x3.features(agent, zh['matched_s'], zh['matched_a'], zh['matched_s2'][j], max_action)
        xm.append(r5.inputs({kind: x3.standardise(f[kind], norm[kind]) for kind in f}, act_dim))
    store('matched', xm)

    for sub in ('runs', 'models'):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    torch.save({f'{arm}_s{ts}': {'kind': kind, 'in_dim': int(xin[kind].shape[2]),
                                 'state': {n: p.clone() for n, p in encoder.state_dict().items()}}
                for (arm, ts), (kind, encoder) in encoders.items()},
               os.path.join(out_dir, 'models', f'{task}+{seed}.pt'))
    path = os.path.join(out_dir, 'runs', f'{task}+{seed}.npz')
    np.savez_compressed(path + '.tmp.npz', h=h, h_mult=h_mult, train_seeds=train_seeds, steps=x3.STEPS,
                        lengths=np.array(LENGTHS), **out)
    os.replace(path + '.tmp.npz', path)
    return f'{task} seed {seed:>2}: {len(encoders)} encoders, {time.perf_counter() - start:.0f} s'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tasks', nargs='+', default=es.ALL_TASKS)
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(0, 100, 10)))
    parser.add_argument('--train_seeds', type=int, default=2)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--out', default=OUT)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log = open(os.path.join(args.out, 'run.log'), 'a')

    def say(text):
        print(text, flush=True)
        log.write(text + '\n')
        log.flush()

    choice = json.load(open(os.path.join(ROOT, 'exp3_context', 'out', 'h_choice.json')))
    parent = os.getpid() if args.workers > 1 else None
    jobs = [(t, s, args.out, args.train_seeds, choice[t], parent) for s in args.seeds for t in args.tasks
            if os.path.exists(os.path.join(DATA, f'{t}+{s}.train.npz'))
            and not (args.resume and os.path.exists(os.path.join(args.out, 'runs', f'{t}+{s}.npz')))]
    say(f'--- {time.strftime("%Y-%m-%d %H:%M:%S")}: {len(jobs)} agent(s), {args.train_seeds} seed(s) per arm, '
        f'{args.workers} worker(s), {x3.STEPS} steps, lengths {LENGTHS}')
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
