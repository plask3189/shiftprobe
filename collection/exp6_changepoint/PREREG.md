# Experiment 6: before-versus-after alarms with a frozen reference

Written 2026-12-01, before any Experiment 6 rollout was collected.

## Why

Every alarm so far compares the current 20-step window with normal-physics windows recorded during training. It fires on unfamiliar states as well as on changed physics (Experiments 3 to 5). The proposal tested here: compare the newest residuals with the robot's own recent residuals; when they differ, freeze the "before" buffer and keep comparing; raise the alarm only if the difference lasts. A brief disturbance should close the gap again, a physics change should not.

Question 1: does the frozen-reference alarm separate a brief disturbance from a physics change better than the current alarm?
Question 2: is any gain due to the robot's own frozen history, or only to requiring that the difference lasts?
Question 3: does it stay quiet under lasting action noise? (Predicted before the run: no.)
Question 4: when the robot has been under action noise from the start of the episode, does comparing with its own history avoid the false alarms of the current alarm while still detecting a physics switch?

## What is run

No agent is trained, nothing is downloaded, no encoder is trained. Frozen published agents (40), new rollouts with a new environment seed (agent seed + 100 + 6000). Each episode has an event at step t0, drawn uniformly from 150 to 250, and is recorded for 100 steps after it. In the two noisy-baseline conditions t0 is drawn from 60 to 100 instead (60 is the first step at which the before-versus-after alarms have a full reference), because the smoke test (one agent per task, three episodes per condition, no alarm computed) showed that Humanoid rarely survives 150 steps of action noise.

| Condition | Before t0 | From t0 | Episodes per agent |
|---|---|---|---|
| calibration | greedy, nominal | nothing | 20 |
| none | greedy, nominal | nothing | 20 |
| stumble | greedy, nominal | action noise sd 0.3 for 5 steps, then greedy | 20 |
| strong stumble | greedy, nominal | uniformly random actions for 5 steps, then greedy | 20 |
| jitter | greedy, nominal | action noise sd 0.3 until the end | 20 |
| switch | greedy, nominal | physics switched to mass, friction or gravity x0.72 or x1.38 (six settings, none used to train any encoder) and kept | 10 per setting |
| noisy none | action noise sd 0.3 from step 0 | nothing | 20 |
| noisy switch | action noise sd 0.3 from step 0 | the same six switches, noise continues | 5 per setting |

The physics is changed in the running simulator with `evaluate_robustness.apply_physics`; the simulator state is saved before and restored after the change, and the before/after record of every setting is logged. Humanoid observations rendered under changed mass have the mass-dependent features divided by the mass factor, as in Experiment 3.

**Residual.** As in Experiment 3: target_zs(s') minus the predicted latent, standardised with the statistics of the agent's nominal training windows.

**Window summaries.** At every step the last 20 residuals are summarised in three ways:

- **D** (primary): the similar-effect running-average encoder saved by Experiment 5b (Dmt, training seed 0), read at 20 steps.
- **C**: the same-setting running-average encoder of Experiment 5b (Cmt, training seed 0).
- **P** (no trained encoder): the average of the residuals projected on the first 32 principal components of the nominal training residuals.

## Alarms

e(t) is the summary of steps t-19..t.

- **current**: score(t) = distance from e(t) to the centroid of the nominal training windows. Alarm when score > threshold.
- **current + hold**: alarm when the current score has been above its threshold for M steps in a row.
- **sliding** (before versus after, never frozen): reference r(t) = average of e(t-20) and e(t-40), the two windows just before the current one; d(t) = distance from e(t) to r(t). Alarm when d > threshold.
- **frozen** (the proposal): while not frozen, compute d(t) as above; when d(t) > threshold, freeze the reference at r(t). While frozen, d(t) = distance from e(t) to the frozen reference. If d(t) falls to the threshold or below, unfreeze and start again. If d has been above the threshold for M steps in a row, raise the alarm, then unfreeze.
- **both**: alarm when frozen and current + hold have both fired after the event.

M = 40 (primary): by then the current window holds no step from the first 20 after the trigger. M = 20 is reported as well, without a rule.

**Thresholds.** One per alarm, summary and agent, from the calibration episodes only: the smallest threshold at which at most 2 of the 20 calibration episodes raise an alarm in the 100 steps after their t0 (10%). For the frozen alarm the threshold is searched over the quantiles of the calibration sliding distances. "Both" has no threshold of its own.

## Measures

Per agent and alarm: the share of episodes with an alarm in the 100 steps from t0, for each condition (a false-alarm rate for none, stumble, strong stumble, jitter and noisy none; a detection rate for switch and noisy switch, also by setting), and the median number of steps from t0 to the alarm among detected switches. An episode that ends before the alarm counts as not detected. Episodes that end before t0 + 20 are dropped and counted.

Agents are compared as paired differences across the ten agents of a task with a bootstrap 95% interval of the median. Tasks are never pooled. Rules are applied to summary D; C and P are reported beside it.

## Decision rules

**Question 1.** In a task, the frozen alarm separates better than the current alarm if
(a) the median of FA_stumble(frozen) - FA_stumble(current) is below 0 with an interval excluding 0, and
(b) the median detection rate on switches of frozen is at least that of current minus 0.10.
It **separates brief disturbances from physics changes better** if this holds in at least 3 of the 4 tasks. The same is reported for the strong stumble.

**Question 2.** The same two conditions with current + hold in place of current. Freezing the robot's own history **adds to persistence** if they hold in at least 3 of 4 tasks. If Question 1 holds and Question 2 does not, the gain is attributed to requiring persistence, not to the frozen reference.

**Question 3.** The frozen alarm **stays quiet under lasting noise** if its median FA_jitter is at most 0.20 in at least 3 of 4 tasks.

**Question 4.** In a task, the robot's own history helps under a noisy baseline if the median of FA_noisy-none(frozen) - FA_noisy-none(current) is below 0 with an interval excluding 0 and the median detection rate of frozen on noisy switches is at least 0.50. A task in which the median agent has fewer than 10 noisy-none episodes reaching t0 + 20 does not count as holding. It **helps** if this holds in at least 3 of 4 tasks. The sliding alarm is reported with the same rule.

## Checks before anything is read

1. A switch to level x1.0 of each factor, made mid-episode, must reproduce the unswitched episode from the same seed exactly (maximum absolute difference of observations 0).
2. The saved D encoder, applied to Experiment 3's held-out windows through this experiment's code, must reproduce the embeddings stored by Experiment 5b.
3. The median false-alarm rate on the fresh "none" episodes should be near the 10% it was calibrated to; it is reported, not used as a gate.

## Limits fixed in advance

- A stumble is a burst of action noise. A push by an outside force is not tested.
- Lasting novelty is again constant action noise.
- One window length (20), one reference length (40), one hold length for the rules.
- Twenty calibration episodes give a coarse threshold; the realised false-alarm rate will scatter around 10%.
- With M = 40 the frozen alarm cannot fire earlier than 40 steps after its trigger. Robots that fall sooner count as missed.
- Whether any alarm improves control is not decided here.
