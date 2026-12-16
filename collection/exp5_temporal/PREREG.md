# Experiment 5: does an order-aware encoder extract more from residual histories?

Written 2026-11-29, before any Experiment 5 encoder was trained.

## Why

Every encoder of Experiments 3 and 4 averages its 20 steps, so it gives the same output for any ordering of them, and it sees the residual without the action that produced it. Experiment 4 found no remedy for the trade-off between novelty false alarms (arm D) and missed harmful changes (arm C). Two things the encoders could not use may be what separates a physics change from an unfamiliar state: how the residual unfolds over the window, and how it depends on the action.

Question 1: does reading the steps in order improve the extraction of physics information from residual histories?
Question 2: does any order-aware encoder resolve the trade-off of Experiment 4?
Question 3: does adding the action to the residual help?
Question 4: does the advantage of residuals over latent transitions survive when both encoders can read order?

## What is run

Same data, agents, loss, optimiser, 3,000 steps, batch schedule, bandwidth and two training seeds as Experiment 3. No new rollouts, no agent training, no downloads. Held-out files are opened only after an agent's encoders are frozen.

**Order-aware encoder.** The same per-step network as before (input -> 256 -> 256), then a GRU with 128 hidden units read over the 20 steps in order, in place of the average; its last state goes through the same kind of head (128 -> 256 -> 32, normalised).

**Shuffle control.** The same order-aware encoder, trained and evaluated on windows whose 20 steps are randomly permuted (a new permutation for every window every time it is drawn in training; one fixed permutation per window at evaluation). It has the same capacity and cannot use order. A gain of the order-aware encoder over the averaging encoder counts as a gain from order only if it is also a gain over this control.

| Arm | Input per step | Pairing | Encoder |
|---|---|---|---|
| Cg | latent residual | same setting | order-aware |
| Dg | latent residual | similar effect | order-aware |
| Cs | latent residual | same setting | order-aware, steps shuffled |
| Ds | latent residual | similar effect | order-aware, steps shuffled |
| Cga | latent residual and action | same setting | order-aware |
| Dga | latent residual and action | similar effect | order-aware |
| Eg | latent transition (z, a, z' - z) | same setting | order-aware |
| Fg | latent transition (z, a, z' - z) | similar effect | order-aware |
| Dx | as Experiment 3's D, training seed 0 only | | reproduction check |

C, D, E and F (averaging encoders) are Experiment 3's values for the same agents.

## Check before anything is read

Dx must reproduce Experiment 3's stored D embeddings for training seed 0. If it does not, the paired comparison with Experiment 3 is not valid.

## Measures

Those of `exp3_context/analyze.py`, per agent (averaged over training seeds), compared as paired differences across the ten agents of a task with a bootstrap 95% interval of the median. Tasks are never pooled. One measure is added, defined as in `exp4_remedies/harmful.py`: **tpr_harmful**, the share of windows above the 5% alarm threshold among held-out settings under which the agent's return is below half its nominal return.

Matched detection (cf_auc) is the primary measure of extraction: states and actions are identical on both sides, so nothing but the dynamics can be used.

## Decision rules

**Question 1.** For a pairing P in {C, D}, order improves extraction in a task if both hold:

1. median of cf_auc(Pg) - cf_auc(P) is above 0 and its interval excludes 0;
2. median of cf_auc(Pg) - cf_auc(Ps) is above 0 and its interval excludes 0.

HalfCheetah is at ceiling for C and D (0.99). Order **improves extraction** for P if the two conditions hold in at least two of Humanoid, Walker2d and Ant, and the median of cf_auc(Pg) - cf_auc(P) in HalfCheetah is not below -0.01. The same contrasts are reported for nat_auc_mild and nov_fpr without a rule.

**Question 2.** An arm X in {Cg, Dg, Cga, Dga, Eg, Fg} resolves the trade-off in a task if its median nov_fpr is at most C's plus 0.10 and its median tpr_harmful is at least D's minus 0.10. It **resolves the trade-off** if that holds in at least 3 of the 4 tasks.

**Question 3.** Descriptive: Cga - Cg and Dga - Dg on cf_auc, nat_auc_mild, nov_fpr and tpr_harmful.

**Question 4.** The residual advantage **survives** for a pairing if the median of cf_auc(residual, order-aware) - cf_auc(latent transition, order-aware), that is Cg - Eg or Dg - Fg, is above 0 with an interval excluding 0 in at least 3 of the 4 tasks. The same contrast is reported for nat_auc_mild.

## Limits fixed in advance

- The held-out windows are those of Experiments 3 and 4 and have been looked at before; tpr_harmful was first computed on them as an exploratory measure. No encoder choice here was tuned on them, but they are not fresh.
- The matched windows replay each nominal step under changed physics; they are not continuous changed-physics trajectories, so an order pattern that needs the state to drift under the changed physics cannot show up in cf_auc. It can in nat_auc_mild and tpr_harmful.
- State novelty is produced in one way, by action noise at every step. A transient disturbance is not tested.
- One order-aware architecture and one size.

## Not decided by this experiment

Whether any of these representations improves control.

---

# Addendum: history length (Experiment 5b)

Added 2026-11-29, about one hour into the main run. No Experiment 5 result had been read: only the reproduction check of the first three agents.

## Why

The main run grades every encoder after 20 steps only and does not save it, so it cannot say how many steps of history are needed. The main run is left untouched and keeps its rules above; this is a second run beside it (`anytime.py`).

## What is run

Six encoders per agent, two training seeds, same data, schedule, bandwidth and loss as above, with one change: the loss is the average of the same loss computed on the summary after 1, 2, 5, 10 and 20 steps of each window (the first k steps). The trained encoders are saved.

| Arm | Input per step | Pairing | Encoder |
|---|---|---|---|
| Cgt, Dgt | latent residual | same setting / similar effect | order-aware |
| Cgat, Dgat | latent residual and action | same setting / similar effect | order-aware |
| Cmt, Dmt | latent residual | same setting / similar effect | running average |

## What is reported (descriptive, no pass/fail)

For each arm, task and length k in {1, 2, 5, 10, 20}: cf_auc, nat_auc_mild, nov_fpr and tpr_harmful, as medians over agents, and cf_auc by factor (mass, friction, gravity).

**Steps needed** for an arm, task and factor: the smallest graded k at which the median cf_auc reaches 0.5 + 0.9 x (cf_auc at 20 steps - 0.5). It is reported only where cf_auc at 20 steps is at least 0.60; otherwise the entry is "not detected at 20 steps".

Whether order matters at short histories: Xgt - Xmt on cf_auc at each k, paired within agent.

## Limits

Lengths between the graded ones can be scored from the saved encoders but were not trained for. A 20-step answer from these encoders is not the same quantity as in the main run, because the training target differs; the two are reported separately. Windows longer than 20 steps are not available in this data.
