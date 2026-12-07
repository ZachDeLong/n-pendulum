# Learned baselines (PPO and TQC): how much plant time a standard learned tracker needs

The comparison number for the method search: a standard reinforcement-learning recipe, with nothing new in it, trained to follow one reference and hold its target, and the simulated plant time it has learned from when it first reaches the design's bar. First runs, 2026-12-07. Nothing here was tuned beyond one change after the one-link check (below).

## Setup

- **Environment** (`npend.rl.track_env`): one transition's reference, extended by 12 s at the target with zero force. A policy step is 10 control ticks on `lab` (5 ms, 200 Hz; 5 ticks on `mid`). The action is one number; for the whole step the command is the reference force plus `action * f_max`, clipped. Each episode draws its hardware as `full` realism does (link parameters, friction between half and twice nominal, encoder offsets, pushes). 20% of episodes start at rest at the start of the reference; the rest start at a random tick along the extended reference, at the reference state plus noise, with the delay line and motor force filled from the reference. An episode ends when the plant fails, a link is more than 0.6 rad from the reference or the cart more than 0.5 m, and is cut after 8 s.
- **Observation** (53 numbers for three links): what a rig has. Encoder readings as errors against the reference for the last three policy steps and their one-step difference, the last two actions, the reference's state and force now and its state 50 and 200 ms ahead, the phase. No velocities, no true state, no drawn parameters.
- **Reward** per step: `0.6 exp(-sum((angle error / 0.1)^2)) + 0.2 exp(-(cart error / 0.2)^2) + 0.2 exp(-sum((link rate error / 2)^2)) - 0.01 action^2`, from the true state; zero on the step that terminates.
- **PPO** (`npend.rl.ppo`): 4,096 environments, 32 steps per iteration, GAE (gamma 0.995, lambda 0.95), 5 epochs of 4 minibatches, Adam at 3e-4, clip 0.2, Gaussian policy with one learned spread (0.1 at the start), actor and critic MLPs of 256, 256 and 128 units, running observation normalization, no entropy bonus. One iteration is 0.182 plant hours on `lab`.
- **Scoring** (`npend.rl.evaluate`): the trackers' own trials with the policy's mean action: start at rest, the reference, 2 s to settle, 10 s hold, 5 degree band, `full` realism, the same keys and hardware draws as `run_reference_trials`. During training: 200 trials on seed 1 every 100 iterations.
- **Sample count**: policy steps times the step length, in plant hours. This is experience from 4,096 simulated rigs in parallel; on one real rig it would be that many hours of running, resets not counted.

Commands:

    ./dev python scripts/train_ppo.py --n 3 --grade lab --joint-friction 0.02 --library-root data/references_jf0.02_selected_adaptive --start 000 --target 111 --iterations 1500 --out out/ppo/n3_000_111_a
    ./dev python scripts/score_policy.py --run out/ppo/n3_000_111_a --iteration 1500 --trials 1000 --seed 11 7

Training runs on the GPU: 1,500 iterations (273 plant hours) take about 25 minutes including the 15 evaluations.

## Results

**One link, `mid`, 0->1 (the check that the pipeline learns).** With a 4 s training hold and 4 s episodes the policy tracked the swing-up but let the cart drift off the track during the 10 s hold of the trials (0 to 0.62 of 200 trials over six evaluations, nearly all failures late in the hold). With the hold extended to 12 s, episodes to 8 s and the start noise on the cart position widened from 0.01 to 0.05 m (the settings above), it reaches 1.000 of 200 trials at the first evaluation, 9.1 plant hours, and 0.990 to 0.995 at 18, 27 and 36 hours.

**Three links, `lab`, joint friction 0.02, 000->111** (the trial-selected reference, 4 s). Rate of 200 trials on seed 1 against plant hours:

| plant hours | 18 | 36 | 55 | 73 | 91 | 109 | 127 | 146 | 164 | 182 | 200 | 218 | 237 | 255 | 273 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| training seed 0 | 0 | 0 | 0 | 0 | 0 | 0.025 | 0.475 | 0.485 | 0.875 | 0.950 | 0.975 | 0.955 | 0.960 | 0.965 | 0.970 |
| training seed 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.320 | 0.790 | 0.955 | 0.920 | 0.950 | 0.925 |
| training seed 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.005 | 0.320 | 0.565 | 0.100 | 0.925 | 0.000 | 0.090 |
| training seed 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.605 | 0.505 | 0.010 | 0.820 | 0.000 | 0.000 | 0.870 | 0.960 |

The first evaluation at 0.95 or above is at 182 plant hours for seed 0, 218 for seed 1 and 273 for seed 3; seed 2 does not reach it within 273 hours (its best is 0.925). The evaluations are 18 hours apart, so each figure could be up to 18 hours earlier. Training is not stable once it starts to work: seeds 2 and 3 fall from above 0.8 to 0.000 between two evaluations and come back, and only seed 0 stays above 0.95 once it is there. Seed 0's final policy (273 hours) on fresh seeds at 1,000 trials: 0.991 on seed 11 (2 plant failures, 7 band failures) and 0.986 on seed 7 (4 and 10); median hold error 2.7 degrees, cart at most 0.48 m from the centre in the hold. For comparison, on the same reference the damping-estimating classical tracker scores 0.995 of 1,000 trials on seed 1 and needs no training data.

**Three links, 101->111, the direct motion** (2.5 s; the best direct candidate, which the classical trackers follow in 0.19 of trials): 0.000 of 200 trials at every evaluation up to 273 plant hours. The trials fail during the motion, between 1.6 and 3.6 s (median 2.0 s), not at the start, and the final policy also fails on the nominal plant, at 2.45 s: within this budget it has not learned the motion even without randomization. (The classical trackers follow it on the nominal plant and lose it under randomization.)

**Three links, 101->000->111, the route** (7 s, `--route 101 000 111`; the damping-estimating tracker follows it in 0.995 of 1,000 trials): 0.000 of 200 trials up to 164 plant hours, then 0.005, 0.000, 0.020, 0.090, 0.235 and 0.135 at 182, 200, 218, 237, 255 and 273 hours. The final policy succeeds on the nominal plant; under `full` its failures fall mostly in the first leg and the start of the second (quartiles of the failure time 1.8, 2.7 and 3.3 s). It was still improving when the run ended; a longer run was not made.

## Off-policy baseline: TQC

Added the same day, after the literature check below. `npend.rl.tqc` (SAC with truncated quantile critics, 2 critics of 25 quantiles, 2 dropped per critic, automatic temperature, a replay buffer of one million transitions), `scripts/train_tqc.py`: 256 environments, 16 gradient steps on batches of 1,024 per step of all environments, the same task, observations, reward and scoring as PPO. Nothing tuned. About 70 to 110 s of GPU per plant hour including the evaluations every 2 plant hours.

| plant hours | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|
| 000->111, training seed 0 | 0 | 0.310 | 0.930 | 0.910 | 0.560 | 0.980 | 0.955 | 0.770 | 0.965 | 0.930 |
| training seed 1 | 0 | 0.435 | 0.770 | 0.960 | 0.915 | 0.835 | 0.920 | 0.890 | 1.000 | 0.975 |
| training seed 2 | 0 | 0.605 | 0.970 | 0.980 | 0.940 | 0.880 | 0.960 | 0.830 | 0.510 | 0.815 |

The first evaluation at 0.95 or above is at 12, 8 and 6 plant hours: 15 to 30 times less plant time than PPO's 182 to 273. Seed 0 was run on to 40 hours: 0.410, 0.935, 0.935, 0.975, 0.395, 0.945, 0.845, 0.920, 0.940, 0.960 at 22 to 40 hours. Seed 1's final policy scores 0.980 of 1,000 trials on a fresh seed (11). One link, `mid`, 0->1: 1.000 of 200 trials at 1.5 plant hours. On the direct motion 100->111 (the control of probe 1 in [probes.md](probes.md)): 0.745 at 20 hours.

So the number a new method has to beat on the three-link swing-up is about 6 to 12 simulated plant hours, not 180, and the instability between evaluations is common to both learners: every TQC run falls below 0.9 again after first passing 0.95.

## What this says, and what it does not

- PPO reaches the bar on the three-link swing-up after 182, 218 and 273 plant hours in three of four runs, and not within 273 hours in the fourth. The off-policy baseline needs 6 to 12; that, not the PPO figure, is what "far fewer samples" has to be measured against. A fair comparison needs the same protocol for both: several seeds, and the first evaluation at the bar or the share of seeds that reach it within a budget.
- Late training is unstable: a policy at 0.9 can be at 0 one evaluation (18 plant hours) later. Stopping at a good evaluation hides this; a method that learns reliably would be an improvement even at the same sample count.
- For the first 90 to 160 hours the trial rate is zero while the training reward climbs slowly: the policy learns to stay near the reference a little longer each iteration, and nothing shows in the trials until it survives the whole motion. The time is spent finding stabilizing feedback from scratch, which the classical design computes from the model in seconds.
- The direct motion that the classical trackers cannot follow reliably, PPO does not learn at all in 273 hours. The route that makes the classical tracker reliable (0.19 to 0.995) is learnable but slower than the swing-up alone, although its second leg is that same swing-up: a longer reference from an unstable start costs this recipe more samples. Routes fix reliability for a model-based tracker; they do not make learning cheap.
- Not established: the spread over more than four training seeds; anything about other transitions, one network for all 56, other grades or the default joint friction; whether tuning (step rate, network, reward, exploration spread, curriculum) changes the count by a large factor, which it often does for PPO; The policy is scored only from rest and only on its own reference.
- **PPO is probably not the strongest standard method to compare with.** A literature check made after these runs found one multi-link paper with a stated budget: Koo, Lee, Ju and Lee, Electronics 15(17):4048, 2026, train a triple-pendulum policy per target equilibrium with TQC, an off-policy method, in 5 million steps at 10 ms, about 14 simulated hours, and run it on hardware. Their task is not this one (no reference, random starts, simulated success rate not stated), so the figures do not compare directly, which is why the TQC baseline above was added; it lands on the same scale (6 to 12 hours).
- The spread parameter shrinks from 0.1 to about 0.011 by the end without an entropy bonus. Whether that slows the early phase, and whether the fixed learning rate causes the late collapses, was not tested.
