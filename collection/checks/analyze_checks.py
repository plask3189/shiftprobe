"""Data checks reported in DATASHEET.md. Run from the repository root: python collection/checks/analyze_checks.py
Reads data/windows and data/checks. Writes data/checks/summary.json."""
import json
import os
import sys

import numpy as np
from scipy.spatial.distance import cdist

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import shiftprobe as sp  # noqa: E402

dist, ant, repeats, starts, cinert = {}, np.zeros(3, int), [], [[], []], []
for task, seed in sp.available():
    ag = sp.load(task, seed)
    h, tr = ag.heldout, ag.train
    c = np.load(os.path.join(ROOT, 'data', 'checks', f'Gym-{task}-v4+{seed}.npz'))
    ref = (tr.setting == 0) & (tr.noise == 0)
    jitter = lambda q: (h.setting == 0) & np.isclose(h.noise, q)
    if task == 'Ant':
        r = c['ant_returns_without_rule'].mean(1)
        new = r < .5 * r[0]
        ant += [h.harmful.sum(), new.sum(), (new & h.harmful).sum()]
    if task == 'Humanoid':
        cinert.append(c['cinert_rel_change_gravity_friction_mass'])
    if task == 'HalfCheetah':      # held-out nominal windows that repeat a training window (largest difference < 1e-4)
        with np.load(os.path.join(ROOT, 'data', 'windows', f'Gym-{task}-v4+{seed}.heldout.npz')) as z:
            first = z['first'][jitter(0)]
        same = np.array([np.abs(tr.s[ref] - w).max(axis=(1, 2)).min() < 1e-4 for w in h.s[jitter(0)]])
        repeats.append(float(same.mean()))
        if same.any():
            starts[0] += first[same].tolist()
            starts[1] += first[~same].tolist()
    # mean distance to the 10 nearest nominal training states, in per-dimension sd units, root-mean-square over dimensions
    R = tr.s[ref].reshape(-1, tr.s.shape[-1])
    mu, sd = R.mean(0), R.std(0)
    sd = np.maximum(sd, .05 * np.median(sd[sd > 0]))
    unit = lambda x: np.clip((x - mu) / sd, -10, 10)
    far = lambda sel: np.median(np.sort(cdist(unit(h.s[sel][:, ::5].reshape(-1, len(mu))), unit(R)), 1)[:, :10].mean(1)) / len(mu) ** .5
    for k, sel in (('nominal', jitter(0)), ('jitter 0.1', jitter(.1)), ('jitter 0.3', jitter(.3)),
                   ('changed physics', h.setting > 0), ('harmful changes', h.harmful[h.setting])):
        if sel.any():
            dist.setdefault(task, {}).setdefault(k, []).append(far(sel))
out = {'ant_harmful_settings': dict(zip(('with_height_rule', 'without', 'both'), ant.tolist())),
       'halfcheetah_share_of_heldout_nominal_windows_repeating_training': repeats,
       'halfcheetah_median_first_step': {'repeated': float(np.median(starts[0])), 'other': float(np.median(starts[1]))},
       'humanoid_cinert_max_relative_change_at_fixed_state': dict(zip(('gravity x2', 'friction x2', 'mass x2, corrected'), np.max(cinert, 0).tolist())),
       'median_distance_from_nominal_training_states': {t: {k: round(float(np.median(v)), 3) for k, v in d.items()} for t, d in dist.items()}}
with open(os.path.join(ROOT, 'data', 'checks', 'summary.json'), 'w') as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1))
