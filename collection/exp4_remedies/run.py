"""Experiment 4: remedies for the novelty sensitivity of similar-effect pairing, and a raw-state residual.

Reuses Experiment 3's data (exp3_context/out/data), agents, encoder, loss, batch schedule and seeds;
see PREREG.md for the arms and the decision rules. Nothing is collected and no agent is trained.

Per agent:
  1. Experiment 3's prepare(): standardised raw / residual / latent features of the TRAINING windows.
  2. Two helper ensembles (5 members, bootstrap resamples) fitted on the nominal training windows only
     (greedy and action noise 0.3):
        correction   (zs, a) -> standardised latent residual      mean = nominal model error, spread = u
        raw model    (s, a)  -> standardised s' - s
  3. Inputs:  resid (as Experiment 3), corr = resid - correction mean, unorm = resid / sqrt(1 + u^2),
              rawres = (s' - s) - raw model mean.  corr and rawres are re-standardised on greedy nominal
              training windows.
  4. Arms Dn, Dh, Dc, Du, Rs, Re with two training seeds, and Dx (Experiment 3's D, seed 0) as a check.
  5. Only then the held-out file is opened and pushed through the frozen helpers and encoders.

Writes exp4_remedies/out/runs/<task>+<seed>.npz with Experiment 3's key layout, and a log. Resumable.

Usage (from DR.Q/):
    .venv/bin/python -W ignore exp4_remedies/run.py --workers 6 --resume
    .venv/bin/python -W ignore exp4_remedies/run.py --tasks Gym-Ant-v4 --seeds 0 --out exp4_remedies/out/smoke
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
OUT = os.path.join(ROOT, 'exp4_remedies', 'out')
MEMBERS, HELPER_STEPS, HELPER_BATCH = 5, 1500, 256
NARROW = 0.5
# arm -> (input kind, pairing)
ARMS = {'Dn': ('resid', 'narrow'), 'Dh': ('resid', 'nomhard'), 'Dc': ('corr', 'effect'), 'Du': ('unorm', 'effect'),
        'Rs': ('rawres', 'same'), 'Re': ('rawres', 'effect')}


def fit_ensemble(inp, target, seed):
    """Five MLPs on bootstrap resamples of (inp, target). Returns a function inp -> (mean, spread) over members."""
    import torch
    from torch import nn
    members = []
    xt, yt = torch.from_numpy(inp), torch.from_numpy(target)
    for k in range(MEMBERS):
        torch.manual_seed(seed * 100 + k)
        rng = np.random.default_rng(seed * 100 + k)
        boot = torch.from_numpy(rng.integers(0, len(inp), size=len(inp)))
        net = nn.Sequential(nn.Linear(inp.shape[1], 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                            nn.Linear(256, target.shape[1]))
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(HELPER_STEPS):
            idx = boot[torch.from_numpy(rng.integers(0, len(boot), size=HELPER_BATCH))]
            loss = ((net(xt[idx]) - yt[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        members.append(net.eval())

    def predict(q):
        shape = q.shape[:-1]
        flat = torch.from_numpy(np.ascontiguousarray(q.reshape(-1, q.shape[-1])))
        with torch.no_grad():
            preds = torch.stack([torch.cat([m(flat[i:i + 8192]) for i in range(0, len(flat), 8192)]) for m in members])
        return (preds.mean(dim=0).numpy().reshape(*shape, -1), preds.std(dim=0).numpy().reshape(*shape, -1))

    return predict


class Inputs:
    """Turns Experiment 3's standardised features into this experiment's inputs. Fitted on training windows only."""

    def __init__(self, x, setting, noise, obs_dim, act_dim, seed):
        self.r = x['resid'].shape[2]
        self.obs, self.act = obs_dim, act_dim
        nominal = setting == 0                                   # greedy and noisy nominal windows
        greedy = nominal & (noise == 0)
        flat = lambda v: v.reshape(-1, v.shape[-1])
        self.correction = fit_ensemble(flat(self._ctx(x)[nominal]), flat(x['resid'][nominal]), seed)
        self.rawmodel = fit_ensemble(flat(self._raw_in(x)[nominal]), flat(self._raw_out(x)[nominal]), seed + 50000)
        self.norm = {}
        raw = self._build(x, standardise=False)
        for kind in ('corr', 'rawres'):
            f = flat(raw[kind][greedy]).astype(np.float64)
            std = f.std(axis=0)
            self.norm[kind] = (f.mean(axis=0), np.maximum(std, 0.05 * np.median(std[std > 0])))

    def _ctx(self, x):
        return x['latent'][..., :self.r + self.act]

    def _raw_in(self, x):
        return x['raw'][..., :self.obs + self.act]

    def _raw_out(self, x):
        return x['raw'][..., self.obs + self.act:]

    def _build(self, x, standardise=True):
        mean, spread = self.correction(self._ctx(x))
        raw_mean, _ = self.rawmodel(self._raw_in(x))
        out = {'resid': x['resid'], 'corr': x['resid'] - mean,
               'unorm': (x['resid'] / np.sqrt(1.0 + spread ** 2)).astype(np.float32),
               'rawres': self._raw_out(x) - raw_mean}
        if standardise:
            for kind in ('corr', 'rawres'):
                out[kind] = x3.standardise(out[kind], self.norm[kind])
        return out

    def __call__(self, x):
        return self._build(x)

    def fit_quality(self, x, sel):
        """Share of variance explained on the selected windows: (correction, raw model)."""
        mean, _ = self.correction(self._ctx(x))
        raw_mean, _ = self.rawmodel(self._raw_in(x))
        ev = lambda pred, y: float(1 - ((y[sel] - pred[sel]) ** 2).sum() / ((y[sel] - y[sel].mean(axis=(0, 1))) ** 2).sum())
        return ev(mean, x['resid']), ev(raw_mean, self._raw_out(x))


def weights_for(pairing, dist, h, h_unit):
    if pairing == 'same':
        return np.eye(len(dist))
    if pairing == 'narrow':
        return x3.pair_weights('effect', dist, NARROW * h_unit)
    w = x3.pair_weights('effect', dist, h)
    if pairing == 'nomhard':                                     # nominal (index 0) is positive only with nominal
        w = w.copy()
        w[0, 1:] = 0.0
        w[1:, 0] = 0.0
    return w


def fit_agent(job):
    task, seed, run_dir, train_seeds, h_mult, parent = job
    start = time.perf_counter()
    agent, z, names, max_action, norm, x, setting = x3.prepare(task, seed, DATA)
    obs_dim, act_dim = z['s'].shape[2], z['a'].shape[2]
    inputs = Inputs(x, setting, z['noise'], obs_dim, act_dim, seed)
    xin = inputs(x)
    dist = cm.signature_distances(z['sig'])
    h_unit = cm.nearest_neighbour_median(dist)
    h = h_mult * h_unit
    allowed = list(range(len(names)))
    encoders, out, curves = {}, {}, {}
    for ts in range(train_seeds):
        schedule = x3.batch_schedule(setting, allowed, x3.STEPS, seed * 1000 + ts)      # Experiment 3's schedule
        arms = dict(ARMS, Dx=('resid', 'effect')) if ts == 0 else ARMS
        for arm, (kind, pairing) in arms.items():
            if parent is not None and os.getppid() != parent:   # the launcher was killed
                os._exit(1)
            encoder, curve = x3.train_encoder(xin[kind], setting, weights_for(pairing, dist, h, h_unit), schedule,
                                              seed * 1000 + ts)
            encoders[f'{arm}_s{ts}'] = (kind, encoder)
            curves[f'{arm}_s{ts}'] = curve
    for key, (kind, encoder) in encoders.items():
        out[f'{key}_train'] = cm.embed_windows(encoder, xin[kind])
        out[f'{key}_loss'] = curves[key]

    # ---- training is finished; only now is the held-out file opened
    zh = np.load(os.path.join(DATA, f'{task}+{seed}.heldout.npz'))
    feats = x3.features(agent, zh['s'], zh['a'], zh['s2'], max_action)
    xh_std = {kind: x3.standardise(feats[kind], norm[kind]) for kind in feats}
    xh = inputs(xh_std)
    xm = []
    for j in range(len(zh['matched_s2'])):
        f = x3.features(agent, zh['matched_s'], zh['matched_a'], zh['matched_s2'][j], max_action)
        xm.append(inputs({kind: x3.standardise(f[kind], norm[kind]) for kind in f}))
    for key, (kind, encoder) in encoders.items():
        out[f'{key}_heldout'] = cm.embed_windows(encoder, xh[kind])
        out[f'{key}_matched'] = np.stack([cm.embed_windows(encoder, v[kind]) for v in xm])
    familiar = (zh['setting'] == 0) & (zh['noise'] == 0)
    noisy = (zh['setting'] == 0) & np.isclose(zh['noise'], 0.3)
    ev_fam, ev_noisy = inputs.fit_quality(xh_std, familiar), inputs.fit_quality(xh_std, noisy)
    _, spread = inputs.correction(inputs._ctx(xh_std))
    u = np.sqrt((spread ** 2).mean(axis=(1, 2)))                 # one novelty estimate per held-out window
    stored = np.load(os.path.join(EXP3_RUNS, f'{task}+{seed}.npz'))
    repro = float(np.abs(out['Dx_s0_heldout'] - stored['D_s0_heldout']).max())

    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, f'{task}+{seed}.npz')
    np.savez_compressed(path + '.tmp.npz', h=h, h_mult=h_mult, h_unit=h_unit, train_seeds=train_seeds,
                        helper_ev=np.array([ev_fam, ev_noisy]), u_heldout=u, repro_max_abs_diff=repro, **out)
    os.replace(path + '.tmp.npz', path)
    return (f'{task} seed {seed:>2}: {len(curves)} encoders, Dx vs stored D max |diff| {repro:.2e}, helper fit on '
            f'held-out nominal (correction, raw model): familiar {ev_fam[0]:.2f}, {ev_fam[1]:.2f}; '
            f'noisy {ev_noisy[0]:.2f}, {ev_noisy[1]:.2f}; {time.perf_counter() - start:.0f} s')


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
    jobs = [(t, s, run_dir, args.train_seeds, choice[t], os.getpid() if args.workers > 1 else None) for t in args.tasks for s in args.seeds
            if os.path.exists(os.path.join(DATA, f'{t}+{s}.train.npz')) and os.path.exists(os.path.join(EXP3_RUNS, f'{t}+{s}.npz'))
            and not (args.resume and os.path.exists(os.path.join(run_dir, f'{t}+{s}.npz')))]
    say(f'--- {time.strftime("%Y-%m-%d %H:%M:%S")}: {len(jobs)} agent(s), {args.train_seeds} seed(s) per arm, '
        f'{args.workers} worker(s)')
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
