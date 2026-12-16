"""Make your own matched windows in a Gymnasium MuJoCo task, here with random actions. Needs gymnasium[mujoco]."""
import os
import sys

import gymnasium as gym
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shiftprobe import replay as rp  # noqa: E402

TASK = sys.argv[1] if len(sys.argv) > 1 else 'HalfCheetah-v4'
env = gym.make(TASK)
obs, _ = env.reset(seed=0)
env.action_space.seed(0)
states, actions, recorded = [], [], []
for _ in range(20):
    states.append(rp.save_state(env))
    actions.append(env.action_space.sample())
    obs, *_ = env.step(actions[-1])
    recorded.append(obs)

same = gym.make(TASK)
same.reset(seed=1)
print('nominal replay, max difference from the recording:', np.abs(rp.replay(same, states, actions) - recorded).max())
for setting in ({'mass': 1.25}, {'friction': 0.5}, {'gravity': 1.25}):
    other = gym.make(TASK)
    other.reset(seed=1)
    rp.set_physics(other, setting)
    nxt = rp.replay(other, states, actions)
    if TASK.startswith('Humanoid'):
        nxt = rp.remove_humanoid_mass(nxt, setting.get('mass', 1.0))
    print(setting, 'mean change of the next observation:', round(float(np.abs(nxt - recorded).mean()), 5))
