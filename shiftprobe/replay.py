"""Matched windows for any Gymnasium MuJoCo environment: save a state, change the physics, replay the step.

Needs: pip install "gymnasium[mujoco]". Independent of the DR.Q agents.
"""
import numpy as np

HUMANOID_MASS_FEATURES = (slice(45, 185), slice(292, 376))     # cinert and cfrc_ext in Humanoid-v4


def set_physics(env, setting):
    """Scale mass (with inertia), sliding friction of all geoms, or gravity, in place. Use a fresh env per setting.

    MuJoCo takes the larger friction of the two touching geoms, so scaling the floor alone may do nothing.
    """
    import mujoco
    model, data = env.unwrapped.model, env.unwrapped.data
    for factor, level in sorted(setting.items()):
        if factor == 'mass':
            model.body_mass[:] *= level
            model.body_inertia[:] *= level
            mujoco.mj_setConst(model, data)
        elif factor == 'friction':
            model.geom_friction[:, 0] *= level
        elif factor == 'gravity':
            model.opt.gravity[:] *= level
        else:
            raise ValueError(f'unknown factor {factor!r}')


def save_state(env):
    import mujoco
    model, data = env.unwrapped.model, env.unwrapped.data
    x = np.empty(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(model, data, x, mujoco.mjtState.mjSTATE_INTEGRATION)
    return x


def replay(env, states, actions):
    """Restore each saved state in env and apply its action for one step. Returns the next observations."""
    import mujoco
    u, out = env.unwrapped, []
    for x, a in zip(states, actions):
        mujoco.mj_setState(u.model, u.data, x, mujoco.mjtState.mjSTATE_INTEGRATION)
        out.append(np.asarray(u.step(np.asarray(a, dtype=np.float32))[0], dtype=np.float64))
    return np.stack(out)


def remove_humanoid_mass(obs, mass):
    """Divide Humanoid-v4's mass-dependent features by the mass factor the observation was made under."""
    obs = np.array(obs, dtype=np.float64)
    for part in HUMANOID_MASS_FEATURES:
        obs[..., part] /= mass
    return obs
