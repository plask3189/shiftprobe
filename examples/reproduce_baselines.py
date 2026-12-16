"""Recompute the 16 baselines of the paper from their stored embeddings. Needs data/windows and data/baselines."""
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import shiftprobe as sp  # noqa: E402

BASELINES = {'A': ('exp3_context', 'raw', 'same setting', ''), 'B': ('exp3_context', 'raw', 'similar effect', ''),
             'E': ('exp3_context', 'latent transition', 'same setting', ''), 'F': ('exp3_context', 'latent transition', 'similar effect', ''),
             'C': ('exp3_context', 'residual', 'same setting', ''), 'D': ('exp3_context', 'residual', 'similar effect', ''),
             'Dn': ('exp4_remedies', 'residual', 'similar effect', 'narrower pairing'),
             'Dh': ('exp4_remedies', 'residual', 'similar effect', 'nominal as its own class'),
             'Dc': ('exp4_remedies', 'residual', 'similar effect', 'ensemble error correction'),
             'Du': ('exp4_remedies', 'residual', 'similar effect', 'ensemble normalization'),
             'Cg': ('exp5_temporal', 'residual', 'same setting', 'order-aware'), 'Dg': ('exp5_temporal', 'residual', 'similar effect', 'order-aware'),
             'Cga': ('exp5_temporal', 'residual + action', 'same setting', 'order-aware'),
             'Dga': ('exp5_temporal', 'residual + action', 'similar effect', 'order-aware'),
             'Eg': ('exp5_temporal', 'latent transition', 'same setting', 'order-aware'),
             'Fg': ('exp5_temporal', 'latent transition', 'similar effect', 'order-aware')}


def main():
    rows = []
    for task, seed in sp.available():
        agent = sp.load(task, seed)
        runs = {d: np.load(os.path.join(ROOT, 'data', 'baselines', d, f'Gym-{task}-v4+{seed}.npz')) for d in {b[0] for b in BASELINES.values()}}
        for name, (folder, inp, pairing, variant) in BASELINES.items():
            z = runs[folder]
            per = [sp.score_embeddings(agent, z[f'{name}_s{i}_train'], z[f'{name}_s{i}_heldout'], z[f'{name}_s{i}_matched']) for i in (0, 1)]
            rows.append({'task': task, 'seed': seed, 'baseline': name, 'input': inp, 'pairing': pairing, 'variant': variant,
                         **{m: np.mean([p[m] for p in per]) for m in sp.MEASURES}})
    with open(os.path.join(ROOT, 'data', 'baselines', 'per_agent.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ['task,baseline,input,pairing,variant,' + ','.join(sp.MEASURES)]
    for name, b in BASELINES.items():
        for task, m in sp.summarize([r for r in rows if r['baseline'] == name]).items():
            lines.append(','.join([task, name, *b[1:]] + [f'{m[k]:.3f}' for k in sp.MEASURES]))
    with open(os.path.join(ROOT, 'data', 'baselines', 'summary.csv'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
