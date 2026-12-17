# ShiftProbe

When a robot's predictions start to fail, have the dynamics changed, or is the robot only in an unfamiliar state? ShiftProbe tests whether a detector can tell the two apart.

It holds 118,005 twenty-step windows from 40 published reinforcement learning agents (Humanoid, Walker2d, HalfCheetah, Ant) under 55 dynamics settings (25 for training, 30 held out), plus 49,600 **matched windows**: the same states and actions replayed under different dynamics settings, so that only the dynamics differ.

| Condition | Dynamics | Purpose | Training windows | Held-out windows |
|---|---|---|---|---|
| Nominal | unmodified | reference behavior | 4,800 | 3,200 |
| Action noise | unmodified | unfamiliar states (a negative control) | 2,400 | 3,200 |
| Perturbed | mass, friction or gravity scaled | dynamics-change detection | 57,172 | 47,233 |
| Matched | both, from the same states and actions | isolate the dynamics | none | 49,600 |

The code and file names say *physics* for the dynamics setting.

## Quick start

Needs Python 3.9 or newer. One agent is included in `sample/`, so this works without the full download:

```bash
pip install -r requirements.txt
python examples/quickstart.py
```

```
StateDistance
  Walker2d    matched_detection 0.50  mild_sensitivity 0.54  false_alarms_seen 0.06  false_alarms_unseen 0.14  harmful_detection 0.15

LinearResidual
  Walker2d    matched_detection 0.56  mild_sensitivity 0.64  false_alarms_seen 0.11  false_alarms_unseen 0.14  harmful_detection 0.34
```

## Test your own detector

Give it a `fit` and a `score` method. A higher score means more evidence that the physics changed.

```python
import numpy as np
import shiftprobe as sp

class MyDetector:
    def fit(self, train):                 # training windows only
        nominal = (train.setting == 0) & (train.noise == 0)
        self.mean = (train.s2 - train.s)[nominal].mean(axis=(0, 1))
    def score(self, s, a, s2):            # (windows, 20, dim) -> one number per window
        return np.linalg.norm((s2 - s).mean(axis=1) - self.mean, axis=-1)

agent = sp.load("Walker2d", 0, data_dir="sample")
print(sp.evaluate(agent, MyDetector()))
```

| Measure | Question | Better |
|---|---|---|
| `matched_detection` | With identical states and actions, does it notice the physics? (AUROC, 0.5 is chance) | higher |
| `mild_sensitivity` | Does it notice the mildest held-out changes in natural rollouts? (AUROC) | higher |
| `false_alarms_seen` | How often does it fire in unfamiliar states under normal physics? Action noise 0.3, which is also in the training windows, labeled as nominal | lower |
| `false_alarms_unseen` | The same at action noise 0.1, which is never in the training windows | lower |
| `harmful_detection` | How often does it fire under changes that halve the agent's return? | higher |

Alarms use a threshold that 5% of held-out nominal windows exceed. Report the median over the ten agents of each task, and do not pool tasks. **Target:** at most 10% false alarms at both noise levels with at least 90% harmful detection (`sp.meets_target`). None of the 18 baselines meets it in any task.

Version 0.1.0 counted false alarms at action noise 0.3 only. Detectors trained on these windows have already seen that noise labeled as nominal, so one baseline appeared to meet the target in Humanoid. At action noise 0.1 the same baseline has 35% false alarms.

Rules: fit on `agent.train` only, and do not tune on held-out windows.

## Full data

The full data (3 GB) is attached to the GitHub release [v0.2.0](https://github.com/plask3189/shiftprobe/releases/tag/v0.2.0). Download the `.tar` files and `SHA256SUMS`, unpack the `.tar` files here, so that `data/windows/` sits beside this file, and put `SHA256SUMS` in `data/`. Then:

```bash
python examples/quickstart.py data/windows     # every agent
python examples/reproduce_baselines.py         # the 16 learned baselines and two simple scores
(cd data && shasum -a 256 -c SHA256SUMS)       # check the download
```

| Folder | Contents | Size |
|---|---|---|
| `data/windows/` | training, held-out and matched windows, two files per agent | 1.4 GB |
| `data/baselines/` | embeddings of the baselines, with per-agent and summary results | 0.8 GB |
| `data/checks/` | simple scores, Ant returns without the torso-height rule, and data checks | 1 MB |
| `data/alarms/` | encoded windows of the online alarm study (no raw states) | 0.7 GB |
| `data/probes/` | scores of 3,427,012 one-step matched probes | 75 MB |
| `data/failure_maps/` | 141,100 evaluation episodes and the failure thresholds | 13 MB |

Field descriptions, checks and known limits are in [DATASHEET.md](DATASHEET.md).

## Make matched windows in another environment

`shiftprobe/replay.py` works with Gymnasium MuJoCo tasks and does not need the agents:

```bash
pip install "gymnasium[mujoco]"
python examples/make_matched_windows.py HalfCheetah-v4
```

## Demo

https://plask3189.github.io/shiftprobe/demo/

Recorded runs of the robots, then the stored baseline results. It also opens locally from `demo/index.html`.

![Humanoid under nominal dynamics, with action noise, and with a 38% heavier body](demo/media/Humanoid_mass.gif)

*Left: nominal. Middle: action noise, unmodified dynamics. Right: body 38% heavier.*

## Regenerate the data

`collection/` holds the original scripts and the rules written before Experiments 4 to 6. It needs the packages in `collection/requirements.lock.txt` and the agents' weights (about 7 GB, fetched by `download_weights.py`):

```bash
cd collection
python exp3_context/collect.py --smoke --workers 2    # small check
python exp3_context/collect.py --workers 6 --resume   # all windows
python checks/run_checks.py --workers 6               # simple scores and checks, from the windows in data/
```

## Licenses

Code: MIT (`LICENSE`). Data: CC BY 4.0 (`LICENSE-DATA.md`). `collection/DRQ` is the unmodified MIT-licensed code of [DR.Q](https://github.com/dmksjfl/DR.Q); please cite its authors too if you use the data.
