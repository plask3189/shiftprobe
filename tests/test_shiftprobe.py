"""Run: python -m unittest discover tests. The replay tests are skipped without gymnasium[mujoco]."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'examples')]
import shiftprobe as sp  # noqa: E402
import quickstart as q  # noqa: E402

try:
    import gymnasium as gym
    import mujoco  # noqa: F401
except ImportError:
    gym = None


class Data(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = sp.load('Walker2d', 0, os.path.join(ROOT, 'sample'))

    def test_splits_do_not_overlap(self):
        self.assertFalse(set(self.agent.train.names[1:]) & set(self.agent.heldout.names[1:]))
        self.assertEqual((len(self.agent.train.names), len(self.agent.heldout.names)), (25, 31))

    def test_state_only_detector_is_at_chance_on_matched_windows(self):
        self.assertEqual(sp.evaluate(self.agent, q.StateDistance())['matched_detection'], 0.5)

    def test_oracle_detector_is_perfect(self):
        h, m = self.agent.heldout, self.agent.matched
        s_matched = np.repeat((m.setting > 0).astype(float)[:, None], m.s.shape[0], axis=1)
        r = sp.score.measures(h, (h.setting > 0).astype(float), s_matched, m.setting)
        self.assertEqual([r[k] for k in sp.MEASURES], [1.0, 1.0, 0.0, 0.0, 1.0])

    def test_bad_scores_are_rejected(self):
        h, m = self.agent.heldout, self.agent.matched
        with self.assertRaises(ValueError):
            sp.score.measures(h, np.full(h.setting.shape, np.nan), np.zeros(m.s2.shape[:2]), m.setting)


@unittest.skipIf(gym is None, 'gymnasium[mujoco] not installed')
class Replay(unittest.TestCase):
    def test_replay_is_exact_and_physics_matters(self):
        from shiftprobe import replay as rp
        for task in ('HalfCheetah-v4', 'Humanoid-v4'):
            env, same, heavy = gym.make(task), gym.make(task), gym.make(task)
            for e in (env, same, heavy):
                e.reset(seed=3)
            env.action_space.seed(0)
            rp.set_physics(heavy, {'mass': 1.5})
            states, actions, nxt = [], [], []
            for _ in range(15):
                states.append(rp.save_state(env))
                actions.append(env.action_space.sample())
                nxt.append(env.step(actions[-1])[0])
            self.assertEqual(np.abs(rp.replay(same, states, actions) - nxt).max(), 0)
            self.assertGreater(np.abs(rp.replay(heavy, states, actions) - nxt).max(), 0)


if __name__ == '__main__':
    unittest.main()
