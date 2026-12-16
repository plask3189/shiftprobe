"""Build demo/index.html, from the stored baseline embeddings and demo/media. Needs data/ (see README)."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'examples')]
import shiftprobe as sp  # noqa: E402
from reproduce_baselines import BASELINES  # noqa: E402

RATES = [.01, .02, .03, .05, .075, .10, .15, .20, .25, .30]
curves = {t: {b: [] for b in BASELINES} for t in sp.TASKS}
matched = {}
for task, seed in sp.available():
    ag = sp.load(task, seed)
    h, ref = ag.heldout, (ag.train.setting == 0) & (ag.train.noise == 0)
    familiar, novel = (h.setting == 0) & (h.noise == 0), (h.setting == 0) & np.isclose(h.noise, .3)
    eps = np.unique(h.episode[familiar])
    folds = [familiar & np.isin(h.episode, eps[i::2]) for i in (0, 1)]
    for b, (folder, *_) in BASELINES.items():
        z = np.load(os.path.join(ROOT, 'data', 'baselines', folder, f'Gym-{task}-v4+{seed}.npz'))
        per = []
        for i in (0, 1):
            c = z[f'{b}_s{i}_train'][ref].mean(0)
            s = np.linalg.norm(z[f'{b}_s{i}_heldout'] - c, axis=-1)
            row = []
            for r in RATES:
                th = [np.quantile(s[f], 1 - r) for f in folds]
                fire = lambda sel: np.mean([np.mean(s[sel] > t) for t in th])
                hs = [fire(h.setting == j) for j in np.flatnonzero(h.harmful) if (h.setting == j).any()]
                row.append([fire(novel), np.mean(hs) if hs else np.nan])
            per.append(row)
            if seed == 0 and i == 0 and b in 'ACD' :
                m = np.linalg.norm(z[f'{b}_s0_matched'] - c, axis=-1) / np.mean([np.quantile(s[f], .95) for f in folds])
                matched.setdefault(task, {'names': h.names})[b] = np.round(m, 3).tolist()
        curves[task][b].append(np.mean(per, axis=0))
out = {t: {b: np.round(np.nanmedian(v, axis=0), 4).tolist() for b, v in d.items()} for t, d in curves.items()}
with open(os.path.join(ROOT, 'demo', 'media', 'info.json')) as f:      # written by render_gifs.py
    film = json.load(f)
blob = json.dumps({'film': film, 'rates': RATES, 'curves': out, 'matched': matched,
                   'info': {b: [v[1], v[2], v[3]] for b, v in BASELINES.items()}}, separators=(',', ':'))
with open(os.path.join(ROOT, 'demo', 'template.html')) as f:
    page = f.read()
with open(os.path.join(ROOT, 'demo', 'index.html'), 'w') as f:
    f.write(page.replace('/*DATA*/null', blob))
print('wrote demo/index.html', len(page) + len(blob), 'bytes')
