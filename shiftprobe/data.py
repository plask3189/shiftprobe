"""Loading one agent's windows. A window is 20 consecutive steps of (state, action, next state)."""
import json
import os
from types import SimpleNamespace

import numpy as np

TASKS = ['Humanoid', 'Walker2d', 'HalfCheetah', 'Ant']
SEEDS = list(range(0, 100, 10))
_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _folder(data_dir):
    return data_dir or os.environ.get('SHIFTPROBE_DATA') or os.path.join(_HERE, 'data', 'windows')


def _path(task, seed, part, data_dir):
    return os.path.join(_folder(data_dir), f'Gym-{task}-v4+{seed}.{part}.npz')


def available(data_dir=None):
    """(task, seed) pairs whose two files are present."""
    return [(t, s) for t in TASKS for s in SEEDS if all(os.path.exists(_path(t, s, p, data_dir)) for p in ('train', 'heldout'))]


def load(task, seed, data_dir=None):
    """Return an object with .train, .heldout and .matched.

    train, heldout   s, a, s2     (windows, 20, dim) float32
                     setting      index into .names; 0 is nominal physics
                     noise        sd of the action noise, as a share of the maximum action magnitude
                     episode      source episode, for splitting without leakage
    matched          s, a         (windows, 20, dim), the same for every setting
                     s2           (settings, windows, 20, dim); s2[0] is nominal physics
    heldout.harmful  one flag per setting: this agent's mean return is below half of nominal

    Humanoid states have their mass-dependent features divided by the mass factor.
    """
    for part in ('train', 'heldout'):
        if not os.path.exists(_path(task, seed, part, data_dir)):
            raise FileNotFoundError(f'{_path(task, seed, part, data_dir)} not found. Download the data (see README) or pass '
                                    'data_dir; the folder sample/ holds one agent: load("Walker2d", 0, data_dir="sample").')
    out = SimpleNamespace(task=task, seed=seed)
    for part in ('train', 'heldout'):
        with np.load(_path(task, seed, part, data_dir), allow_pickle=False) as z:
            p = SimpleNamespace(**{k: z[k] for k in ('s', 'a', 's2', 'setting', 'noise', 'episode')})
            p.names, p.settings = json.loads(str(z['names'])), json.loads(str(z['settings']))
            if part == 'heldout':
                p.kinds = json.loads(str(z['kinds']))
                episodes = [e for e in json.loads(str(z['episodes'])) if e['group'] == 'heldout']
                p.returns = np.array([np.mean([e['ret'] for e in episodes if e['setting'] == n]) for n in p.names])
                p.harmful = p.returns < 0.5 * p.returns[0]
                out.matched = SimpleNamespace(s=z['matched_s'], a=z['matched_a'], s2=z['matched_s2'],
                                              setting=z['matched_setting'])
        setattr(out, part, p)
    return out
