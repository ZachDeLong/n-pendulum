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

**Result.** (to be filled in)
