"""Two simple detectors on the benchmark. Needs only numpy and scipy.

    python examples/quickstart.py                 the one agent in sample/
    python examples/quickstart.py data/windows    every agent in a folder, with medians per task
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import shiftprobe as sp  # noqa: E402


class StateDistance:
    """How unusual are the states? Ignores the dynamics, so matched detection must be at chance."""

    def fit(self, train):
        ref = train.s[(train.setting == 0) & (train.noise == 0)].reshape(-1, train.s.shape[-1])
        self.mean, self.sd = ref.mean(0), ref.std(0) + 1e-3

    def score(self, s, a, s2):
        return np.sqrt((np.clip((s - self.mean) / self.sd, -20, 20) ** 2).mean(axis=(1, 2)))


class LinearResidual:
    """Linear one-step model fitted on nominal windows; score = size of the average standardized error over a window."""

    def features(self, s, a):
        z = np.clip((s - self.mean) / self.sd, -10, 10)
        return np.concatenate([z, a, np.ones_like(a[..., :1])], axis=-1)

    def fit(self, train):
        ref = train.setting == 0
        s, a, s2 = train.s[ref], train.a[ref], train.s2[ref]
        flat = s.reshape(-1, s.shape[-1]).astype(np.float64)
        self.mean, self.sd = flat.mean(0), flat.std(0) + 1e-3
        x = self.features(s, a).reshape(-1, s.shape[-1] + a.shape[-1] + 1).astype(np.float64)
        y = (s2 - s).reshape(-1, s.shape[-1]).astype(np.float64)
        self.w = np.linalg.solve(x.T @ x + 1e-1 * len(x) ** 0.5 * np.eye(x.shape[1]), x.T @ y)
        self.err = (y - x @ self.w).std(0) + 1e-3

    def score(self, s, a, s2):
        e = ((s2 - s) - self.features(s, a) @ self.w) / self.err
        return np.linalg.norm(np.clip(e, -20, 20).mean(axis=1), axis=-1)


if __name__ == '__main__':
    folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'sample')
    agents = sp.available(folder)
    print(f'{len(agents)} agent(s) in {folder}')
    for make in (StateDistance, LinearResidual):
        rows = [{'task': t, **sp.evaluate(sp.load(t, s, folder), make())} for t, s in agents]
        print(f'\n{make.__name__}')
        for task, m in sp.summarize(rows).items():
            print(f'  {task:12s}' + '  '.join(f'{k} {v:.2f}' for k, v in m.items()))
