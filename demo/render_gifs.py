"""Render demo/media/: each robot under normal physics, under action noise, and under changed physics, side by side.

Real rollouts of the published agents, from the same start state in all three panels: the first evaluation episode of
the first agent of each task that completes that episode under normal physics (data/failure_maps/robustness_sharp.csv). The benchmark's termination rule is switched off so that a fall can be seen; the moment at which the rule
would have ended the episode is marked. Nothing is trained.
Needs the weights in collection/weights (see README) and the packages in collection/requirements.lock.txt.
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'demo', 'media')
COLLECTION = os.path.join(ROOT, 'collection')
sys.path.insert(0, COLLECTION)
import evaluate_robustness as er  # noqa: E402
import evaluate_sharpened as es  # noqa: E402

AGENT = {'Humanoid': 0, 'Walker2d': 10, 'HalfCheetah': 0, 'Ant': 0}
SIZE, SECONDS, FPS, COLORS, LEVEL = 256, 5, 15, 64, 1.38
CAMERA = {'Humanoid': (4.2, 100, -10), 'Walker2d': (4.0, 90, -8), 'HalfCheetah': (3.4, 90, -14), 'Ant': (5.0, 120, -28)}
font = ImageFont.load_default(13)


def run(task, setting, noise):
    import mujoco
    name = f'Gym-{task}-v4'
    DRQ, pre = er.import_repo()
    off = 'off' if name in es.TASKS_WITH_FALL_RULE else 'on'
    env = pre.Env(es.env_name_for(name, off), AGENT[task] + er.EVAL_SEED_OFFSET, eval_env=True)
    agent = er.load_agent(DRQ, env, os.path.join(COLLECTION, 'weights'), name, AGENT[task])
    for f, l in setting.items():
        er.apply_physics(env, f, l)
    model, data = er.mj_handles(env)
    u = env.env.env.unwrapped
    for g in range(model.ngeom):       # display only: a larger floor without reflections
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            model.geom_size[g, :2] *= 25
            m = model.geom_matid[g]
            if m >= 0:
                model.mat_texrepeat[m] *= 25
                model.mat_reflectance[m] = 0
    renderer = mujoco.Renderer(model, height=SIZE, width=SIZE)
    cam = mujoco.MjvCamera()
    cam.type, cam.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, model.body('torso').id
    cam.distance, cam.azimuth, cam.elevation = CAMERA[task]
    rng, state = np.random.default_rng(0), env.reset()
    frames, x0, down, steps = [], float(data.qpos[0]), None, 0
    for k in range(SECONDS * FPS):
        while steps * u.dt < k / FPS:
            a = np.asarray(agent.select_action(np.array(state), use_exploration=False), dtype=np.float64)
            if noise:
                a = np.clip(a + rng.normal(0, noise * env.max_action, a.shape), -env.max_action, env.max_action)
            state, *_ = env.step(a.astype(np.float32))
            steps += 1
            if down is None and hasattr(u, 'is_healthy') and not u.is_healthy:
                down = steps
        renderer.update_scene(data, camera=cam)
        img = Image.fromarray(renderer.render().copy())
        d = ImageDraw.Draw(img)
        d.rectangle([0, SIZE - 22, SIZE, SIZE], fill=(25, 25, 25))
        d.text((7, SIZE - 19), f'{k / FPS:.1f} s   {data.qpos[0] - x0:.1f} m', font=font, fill=(255, 255, 255))
        if down:
            d.text((SIZE - 7, SIZE - 19), 'episode would end here' if steps - down < 0.4 / u.dt else 'past the end', font=font,
                   fill=(255, 170, 120), anchor='ra')
        frames.append(np.asarray(img))
    return frames, {'seconds_to_end': None if down is None else round(down * u.dt, 2), 'steps_to_end': down,
                    'metres': round(float(data.qpos[0] - x0), 1)}


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    info = {}
    gap = np.full((SIZE, 6, 3), 255, np.uint8)
    for task in CAMERA:
        normal, noise = run(task, {}, 0), run(task, {}, 0.3)
        info[task] = {'agent': AGENT[task], 'normal': normal[1], 'noise': noise[1]}
        for factor in ('mass', 'friction', 'gravity'):
            changed = run(task, {factor: LEVEL}, 0)
            info[task][factor] = changed[1]
            rows = [Image.fromarray(np.concatenate([a, gap, b, gap, c], axis=1)) for a, b, c in zip(normal[0], noise[0], changed[0])]
            sheet = Image.fromarray(np.concatenate([np.asarray(rows[i]) for i in (0, len(rows) // 2, -1)]))
            pal = sheet.quantize(COLORS, method=Image.Quantize.MEDIANCUT)
            ims = [r.quantize(palette=pal, dither=Image.Dither.NONE) for r in rows]
            stem = os.path.join(OUT, f'{task}_{factor}')
            ims[0].save(stem + '.gif', save_all=True, append_images=ims[1:], duration=[round(1000 / FPS / 10) * 10] * (len(ims) - 1) + [1200], loop=0)
            rows[len(rows) // 2].save(stem + '.jpg', quality=80)
            print(task, factor, os.path.getsize(stem + '.gif') // 1024, 'KB', changed[1], flush=True)
    with open(os.path.join(OUT, 'info.json'), 'w') as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info))
