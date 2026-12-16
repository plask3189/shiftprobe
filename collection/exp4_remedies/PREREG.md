# Experiment 4: remedies for novelty sensitivity, and a raw-state residual

Written 2026-11-29, before any Experiment 4 encoder was trained.

## Why

Experiment 3 found that the proposed encoder (arm D: residual input, similar-effect pairing) recognises held-out physics but also fires on unfamiliar states under nominal physics. The false alarms came with the pairing, not the input: arm C (residual input, same-setting pairing) stayed near the 5% target in Humanoid and Ant.

Question 1: can similar-effect pairing be kept without that loss of novelty invariance?
Question 2: does a residual in the raw state space carry more than the latent residual? (The untested row of the proposal's probe-outcomes table.)

## What is run

Same data, agents, encoder, loss, optimiser, 3,000 steps, batch schedule and two training seeds as Experiment 3. No new rollouts, no agent training, no downloads. Held-out files are opened only after an agent's encoders and helper models are frozen.

Helper models, per agent, trained only on that agent's nominal training windows (greedy and action noise 0.3, 3,600 transitions), five members each on bootstrap resamples:

- **Correction ensemble:** predicts the standardised latent residual from the standardised (state latent, action). Its mean is an estimate of the nominal model's own error at that state; the spread of its members, u, is an estimate of state novelty that uses no changed physics.
- **Raw nominal model:** predicts the standardised change in observation from the standardised (observation, action).

Arms:

| Arm | Input | Pairing | Remedy tested |
|---|---|---|---|
| Dn | latent residual | similar effect, bandwidth multiplier 0.5 | narrower pairing |
| Dh | latent residual | similar effect, but nominal is positive only with nominal | nominal kept as a hard class |
| Dc | latent residual minus the correction ensemble's mean | similar effect, Experiment 3 bandwidth | wider nominal coverage |
| Du | latent residual divided by sqrt(1 + u^2), per dimension | similar effect, Experiment 3 bandwidth | ensemble normalisation |
| Rs | raw-state residual | same setting | Question 2 |
| Re | raw-state residual | similar effect, Experiment 3 bandwidth | Question 2 |
| Dx | as Experiment 3's D, training seed 0 only | | reproduction check |

## Check before anything is read

Dx must reproduce Experiment 3's stored D embeddings for training seed 0 (largest absolute difference reported per agent). If it does not, the paired comparison with Experiment 3's C and D is not valid and all arms are compared with a retrained C and D instead.

## Decision rules

Metrics are those of `exp3_context/analyze.py`, computed per agent (averaged over training seeds) and compared as paired differences across the ten agents of a task, with a bootstrap 95% interval of the median. Tasks are never pooled.

A remedy X in {Dn, Dh, Dc, Du} **works in a task** if all three hold:

1. **Fewer novelty false alarms than D:** median of nov_fpr(X) - nov_fpr(D) is below 0 and its interval excludes 0.
2. **Physics sensitivity kept:** median of nat_auc_mild(X) - nat_auc_mild(D) is at least -0.02.
3. **Still better than same-setting pairing where effect pairing was better:** median of effect_r2_compound(X) - effect_r2_compound(C) is above 0 and its interval excludes 0.

A remedy **works** if it works in at least 3 of the 4 tasks. It **restores invariance** in a task if, in addition, its median nov_fpr is within 0.10 of C's.

If no remedy works, the conclusion is the fallback already written in the proposal: same-setting pairing on residual histories (arm C) goes forward, and the pairing result is reported as a negative finding.

Question 2 is descriptive. Reported: Rs against C and Re against D on cf_auc, nat_auc_mild and nov_fpr. "The frozen encoder discards physics information" is supported in a task only if the raw-state residual beats the latent residual on cf_auc with an interval excluding 0. A caveat is fixed in advance: the raw nominal model is fitted on 3,600 transitions, against one million steps for the agent's latent predictor, so a raw-state residual that does worse says little. The raw model's fit on held-out nominal windows is reported beside the result.

## Not decided by this experiment

Whether any of these representations improves control. That is Objective 3.
