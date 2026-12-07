# Probes for the method search

Short experiments, each aimed at one doubt, run to inform the choice of method, not to be the method. Each entry is written in two parts: the doubt, prediction and drop criterion before the run, and the result after it. Baselines they are compared with: [ppo-baseline.md](ppo-baseline.md).

## Probe 1: a learned correction on top of the damping-estimating tracker

Written 2026-12-07, before any run.

**Where it comes from.** Measured: plain PPO spends its first 90 to 160 plant hours at zero trial success, finding stabilizing feedback that the model-based tracker computes from the model. Literature: learning a correction to a model-based controller cuts samples about tenfold in other domains, and no use on a multi-link cart pendulum was found (vault note "Sample-efficient learning for multi-link pendulums").

**Setup.** `npend.rl.residual_env`: the tracker of `npend.control.adaptive` runs every control tick; the policy adds `0.3 f_max * action` to its command every 10 ticks and sees the reading error, the tracker's state-error and damping estimates and the reference. Episodes start at rest like a trial. Learner: TQC as in the baseline (`scripts/train_tqc.py --base adaptive`), nothing tuned. With a zero action the environment is the tracker alone (a test pins that its trials are identical).

**Case.** Three links, `lab`, joint friction 0.02, the direct motion 100->111 from the trial-selected library: the tracker alone follows it in 0.600 of 200 trials on the selection seed, and the 56-transition result avoids it by routing through 000. A learner that makes this motion reliable would make a route unnecessary. The tracker alone is first measured on the evaluation seed (200 trials, seed 1) for the comparison.

**The doubt.** Does starting from the tracker remove the learner's dead time, and can the learner then fix what the tracker cannot?

**Predictions.**
1. No dead time: at every evaluation the policy's rate is at least the tracker's own minus 0.05 (the correction starts near zero and should not break the tracker).
2. Within 20 plant hours the rate is at least 0.10 above the tracker alone.

**Drop criterion.** If prediction 1 fails at two or more evaluations (learning breaks the tracker), or prediction 2 fails (no gain of 0.10 within 20 plant hours), this form of the idea (a small additive correction learned with a standard off-policy learner, untuned) is dropped as the route to fewer samples. A failure would not rule out other ways of using the model (seeding the policy with the tracker's gains, or learning the tracker's parameters).

**Result** (2026-12-07, one training seed each; 200 trials on seed 1 at each evaluation).

The tracker alone: 0.620 of 200 trials on seed 1, 0.587 of 1,000 on seed 11.

| plant hours | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|
| correction on the tracker (`--base adaptive`) | 0.255 | 0.880 | 0.860 | 0.795 | 0.915 | 0.800 | 0.835 | 0.835 | 0.825 | 0.890 |
| control: TQC on the bare reference, same motion | 0.000 | 0.165 | 0.545 | 0.300 | 0.465 | 0.295 | 0.670 | 0.575 | 0.690 | 0.745 |

On a fresh seed (11) at 1,000 trials the corrected tracker scores 0.895 with the 10-hour policy and 0.887 with the 20-hour one, against 0.587 for the tracker alone.

- Prediction 1 fails once: at 2 hours the policy is at 0.255, far below the tracker's 0.62, so early learning does break the tracker (the untrained policy's exploration noise is added to its command, and the first updates make it worse before better). It holds at the other nine evaluations. The criterion needed two failures, so the idea is not dropped on this count, but "no dead time" is wrong as stated: there is a short dip, about 2 plant hours here.
- Prediction 2 holds: from 4 hours on the rate is 0.18 to 0.30 above the tracker alone.
- The idea survives its drop criterion. What the probe shows beyond it: at 4 plant hours the corrected tracker is at 0.880 where learning from scratch is at 0.165, and the from-scratch learner has not caught up by 20 hours (0.745). What it does not show: reaching the 0.95 bar. The corrected tracker levels off between 0.80 and 0.92 and its failures are still mostly during the motion, so on this motion the route through all-down (0.991 with no training) is still better than the learned correction.
- Not established: more than one seed; any other motion; whether the plateau comes from the correction's limit (0.3 of the force limit), from what the policy sees, or from the learner's instability, which the baseline shows too; whether seeding the policy with the tracker's gains would avoid the early dip.
