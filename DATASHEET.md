# Datasheet

## Why it was made
To separate two causes of prediction error in learned controllers: changed dynamics and unfamiliar states.

## How it was made
- **Size.** 118,005 windows: 64,372 for training (25 settings) and 53,633 held out (30 other settings, nominal and action noise). 49,600 matched windows. 55 dynamics settings, 40 agents.
- **Agents.** 40 DR.Q agents released by their authors, ten each for Ant-v4, HalfCheetah-v4, Humanoid-v4 and Walker2d-v4 (seeds 0, 10, ..., 90), from the Hugging Face repository https://huggingface.co/dmux/DR.Q at revision `d31f529b9eef3999f353498a9cb66c35eb8021b2` (model card: MIT license; checked 17 December 2026). Weights are frozen.
- **Physics.** Body mass (with inertia), sliding friction of all geoms, and gravity, as multiples of nominal.
  - Training: nominal; ×0.5, 0.65, 0.8, 0.9, 1.1, 1.25, 1.5, 2.0 for each factor.
  - Held out: ×0.58, 0.72, 0.85, 1.18, 1.38, 1.75 (interpolation) and ×0.4, 2.5 (extrapolation) for each factor; six changes of two factors at once, at ×0.75 and ×1.25.
- **Windows.** 20 consecutive steps cut at random from rollouts. Episodes that end sooner give no window, so a few settings have fewer windows for some agents.
- **Matched windows.** 40 nominal windows per agent. The simulator state before each step was restored under other physics and the recorded action applied for one step. Steps are replayed independently: a matched window is not a continuous trajectory under the changed physics.
- **Action-noise (novelty) windows.** Nominal physics with Gaussian action noise, sd 0.1 or 0.3 of the maximum action magnitude (half the action range). **Action noise 0.3 is also in the training windows, with setting 0 (nominal); action noise 0.1 is only in the held-out windows.** Report false alarms at both.

## Fields of `data/windows/Gym-<task>-v4+<seed>.{train,heldout}.npz`
| Field | Meaning |
|---|---|
| `s`, `a`, `s2` | state, action, next state: (windows, 20, dim), float32 |
| `setting` | index into `names` and `settings`; 0 is nominal |
| `noise` | sd of the action noise as a share of the maximum action magnitude (half the action range) |
| `episode`, `first` | source episode and first step of the window; noise episodes are offset by 1000 or 2000 |
| `matched_s`, `matched_a` | start states and actions of the matched windows (held-out file) |
| `matched_s2`, `matched_setting` | next states per setting: (31, windows, 20, dim); entry 0 is nominal (held-out file) |
| `episodes` | JSON: return, length and termination of every episode (held-out file; covers both files) |
| `sig`, `sig_scale`, `probe_strata`, `probe_noisy` | effect of each setting on 400 fixed probes; used for the similar-effect pairing |
| `checks` | JSON: simulator warnings and the largest replay difference |

`shiftprobe.load` reads these and adds `heldout.returns` and `heldout.harmful`. No file needs pickle.

## Baseline names in `data/baselines/`
A, B: raw transitions. C, D: residuals. E, F: latent transitions. The first of each pair uses same-setting pairing, the second similar-effect pairing. Dn, Dh, Dc, Du: the four remedies applied to D. Cg, Dg, Eg, Fg: order-aware. Cga, Dga: order-aware with the action added. `_s0` and `_s1` are training seeds. Other arms in the files (such as Cs, Ds, Rs, Re, Dx) are controls that the paper does not report as baselines.

`size` and `mahalanobis` (in `data/checks/`) are not learned: the mean size of the standardized residual over a window, and its Mahalanobis distance from nominal training residuals (covariance shrunk by 0.1). `summary.csv` gives medians over ten agents with bootstrap 95% intervals; `harmful_detection_no_height_rule` re-scores Ant (see below).

## Checks
- Nominal transitions are reproduced exactly from stored simulator states (largest difference 0) for all 40 agents.
- No MuJoCo warnings during window collection.
- No held-out setting is among the training settings.
- `examples/reproduce_baselines.py` recomputes every baseline value in the paper.

- `collection/checks/analyze_checks.py` writes the figures below to `data/checks/summary.json`.
- Median distance of visited states from nominal training states (mean distance to the 10 nearest, in standard deviations per dimension):

| Task | nominal | action noise 0.1 | action noise 0.3 | all perturbed settings | performance-degrading settings |
|---|---|---|---|---|---|
| Humanoid | 0.14 | 0.26 | 0.81 | 0.84 | 1.18 |
| Walker2d | 0.23 | 0.27 | 0.35 | 0.39 | 0.47 |
| HalfCheetah | 0.00 | 0.20 | 0.64 | 0.56 | 0.94 |
| Ant | 0.46 | 0.55 | 1.14 | 0.57 | 1.16 |

## Known pitfalls
- **HalfCheetah repeats itself.** In six of ten agents, 65-74% of the held-out nominal windows equal a training window to within 1e-4, probably because the agent settles into one gait. Thresholds set on them are probably too low, so false alarms may be overstated.
- **Humanoid-v4 reveals its mass** through `cinert` and `cfrc_ext` (observation entries 45–184 and 292–375). In the windows these are divided by the mass factor. `shiftprobe.replay.remove_humanoid_mass` does this for new data. The correction is applied when windows are stored. The agents always acted on the original observation, so the failure maps and the harmful labels refer to it. At a fixed state, corrected `cinert` does not depend on mass, friction or gravity; contact forces still respond to the physics.
- **Ant-v4 ends episodes by torso height**, which causes most of its failures under reduced gravity. Of 88 harmful agent-setting pairs, 59 stay harmful without the rule (`ant_returns_without_rule` in `data/checks/`, four episodes per setting). No baseline meets the target under either label.

## Limits
- One algorithm, four simulated locomotion tasks, three physical factors scaled globally.
- Novelty comes only from action noise.
- Whether a change is harmful is judged from four episodes per setting and agent.
- Held-out windows were used in several of our own experiments, so the baselines are not a blind test.
- The hyperparameters saved with the agents differ from the defaults of the public DR.Q code; the data describe the released agents.
- Detection is measured, not control. Not validated for safety-critical use.

## People and privacy
All data are simulated. There are no human participants and no personal data.
