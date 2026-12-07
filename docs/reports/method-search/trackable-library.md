# Three-link transitions at the 95% bar: motion choice, a damping-estimating tracker, a tighter hold, routes

Three links, `lab`, low-friction variant (joint friction 0.02), `full` realism, all 56 transitions between different configurations. The design's bar is 95% of 1,000 randomized trials per transition. This report covers Task 8 of the tracker plan and what followed from it. Code at 3dd0747 plus the tests and scripts of this report's commit.

## 1. Result

**All 56 three-link transitions pass the bar on two seeds the selection never saw.** With trial-selected motions, the damping-estimating tracker, the tighter hold and routes, every transition succeeds in at least 96.6% of 1,000 trials on seed 1 (mean 99.4%, 47 transitions at 99% or above) and at least 95.1% on seed 11 (mean 99.3%, 45 at 99% or above). The stored motions with the classical tracker reach 95% on 17 of the 56.

33 transitions use one planned motion (2.5 or 4 s); 23 go through one or two other configurations (5.5 to 10 s). Of the 56,000 trials on seed 1, 334 fail: 115 because the plant fails (the cart leaves the track) and 219 because a link leaves the 5 degree band during the hold; on seed 11, 417: 161 and 256. The lowest rates are all transitions into 011, whose hold loses 2.5 to 3.8% of trials to the band (9 transitions are under 98% on either seed; 7 of them end at 011).

These are single transitions from rest in simulation, on one hardware variant whose joint friction is an unverified estimate. Inside chained runs of 20 transitions in a row the transitions are as reliable as from rest (section 4). Section 5 lists what the result does not cover, including two things that are the project owner's call: whether a route counts as the transition, and how far the cart may travel.

## 2. What was tried, in order

Each row is all 56 transitions. "Selection seed" rates are the rates the motions were chosen on, so they read high; rows at 1,000 trials on seeds 1 and 11 are on trials the selection never saw.

| library and controller | at 0.95 or above (of 56) | at 0.90 or above | median | lowest |
|---|---|---|---|---|
| stored motions, classical, hold scale 0.05 (200 trials, seed 3) | 17 | 22 | 0.698 | 0.005 |
| indicator-chosen motions, classical, hold scale 0.05 (1,000 trials, seed 1) | 19 | 24 | 0.828 | 0.018 |
| trial-selected motions, classical, hold scale 0.05 (200 trials, selection seed 3) | 27 | 33 | 0.935 | 0.180 |
| stored motions, damping-estimating, hold scale 0.05 (200 trials, seed 3) | 20 | 25 | 0.812 | 0.025 |
| trial-selected motions, damping-estimating, hold scale 0.05 (200 trials, selection seed 3) | 33 | 38 | 0.982 | 0.190 |
| stored motions, damping-estimating, hold scale 0.01 (200 trials, seed 3) | 20 | 26 | 0.850 | 0.040 |
| trial-selected motions, damping-estimating, hold scale 0.01 (200 trials, selection seed 3) | 37 | 43 | 0.995 | 0.190 |
| routes over the trial-selected motions, damping-estimating, hold scale 0.01 (1,000 trials, seed 1) | 56 | 56 | 1.000 | 0.966 |
| the same (1,000 trials, seed 11) | 56 | 56 | 1.000 | 0.951 |

**Indicator-chosen motions (the plan's Task 8).** `scripts/plan_trackable.py` plans alternatives for each transition (other windings, durations 2.5 and 4 s, perturbed initial guesses; 526 verified candidates over the 56 transitions, 2 to 24 per transition) and stores the one with the smallest closed-loop window growth, an indicator computed from the tracker's gains alone (`npend.control.trackability`). The stored motion stays for 11 transitions. Scored at 1,000 trials on seed 1 (`scripts/score_library.py`) this library reaches 95% on 19 transitions, against 17 for the stored motions at 200 trials. The indicator that picked a 99% motion for 010->101 in the motion-variety study does not carry over to the other transitions: it ranks motions within one transition only loosely, and for many transitions no candidate is good. The stored library was not scored at 1,000 trials (the run was lost when WSL crashed); its row is the stored candidate's rate from the selection run, 200 trials on seed 3.

**Trial-selected motions.** `scripts/select_by_trials.py` scores every candidate of a transition in 200 trials and keeps the best (ties broken by the indicators). With the classical tracker that gives 27 transitions at 95% on the selection seed. Choosing by measurement beats choosing by indicator, at a cost of about 2 hours of CPU for the 526 candidates.

**The cause of the tracking failures: joint damping.** The motions throw the light last link (20 g) fast, and a large part of its energy goes to the joint's viscous damping within one motion. `full` draws each friction coefficient between half and twice its nominal value. On a quiet plant (no pushes, no parameter spread, nominal everything else), the stored 101->111 motion succeeds at nominal damping and fails when the damping of all joints, or of the last joint alone, is half or twice nominal; doubling only the first or only the middle joint's damping still succeeds. The classical tracker's feedback cannot bring the links back once the last link has left the reference.

**A tracker that estimates the damping (`npend.control.adaptive`).** The Kalman filter's state gains one entry per joint, `theta`, with `b_joint = nominal * exp(theta)`; the plant is linearized along the reference with respect to `theta` as well, the same two Riccati recursions run on the augmented system, and the feedback gets a term `-K_th theta`: what the quadratic cost asks the motor to add when the damping is off by `theta`. The estimate is frozen during the hold, where damping is not observable. It uses the same encoder readings as the classical tracker and nothing else. A variant, `known`, starts at each trial's true damping and does not estimate: the ceiling of a perfect calibration of that one quantity, not something a rig can run. With trial selection the damping-estimating tracker reaches 95% on 33 transitions (classical: 27).

**The hold of targets with the last link up.** After that, every transition into 011 sat at 0.44 to 0.79 with 18 to 47 of 200 trials failing the 5 degree band during the hold, not the motion. Hold-only trials at 011 (start at the target, `full`, 200 trials, seed 1) succeed at 0.760. The largest error is on the link below the upright ones (link 0 for 011 and 111, link 1 for 001), which tilts when the cart moves to catch a push; the motor never saturates, and the filter's noise settings make no difference. The fix is a separate angle scale for the gain that holds the target, `Q_ANGLE_HOLD = 0.01` rad in `npend.control.lqg` (tracking keeps `Q_ANGLE = 0.05`; only the last row of the feedback table changes):

| hold-only at 011, 200 trials | rate |
|---|---|
| angle scale 0.05 (before) | 0.760 |
| 0.02 | 0.955 |
| 0.01 (adopted) | 0.980 |
| 0.005 | 0.940, 2 plant failures |
| 0.01 on the first link only | 0.985 |
| observer noise W_ANGLE_RATE 0.01 to 0.5 | no change |
| R_FORCE 0.02 | 0.46 |

Full transitions with the damping-estimating tracker (200 trials, seed 1), before and after: 000->011 0.715 to 0.970; 110->011 0.740 to 0.975; 000->111 0.965 to 0.995; 010->001 0.985 to 1.000; 000->101 0.860 to 0.860; 111->000 1.000 to 1.000. Weighting only the first link was a little better at 011 but hurt 000->101 (0.76) and 010->001 (0.85), so the uniform scale was adopted. The cost is cart travel: the cart's peak distance from the centre during the hold rose from 0.20-0.24 m to 0.39-0.70 m in those cases, on a track of 1 m half-length (see section 5). On other plants the change is equal or better at `full` (one link `mid` 0.98 to 1.00, `hobby` 0.43 to 0.49, `lab` 1.00 to 1.00; two links `lab` at default friction 00->11 0.00 to 0.23 and 00->01 0.10 to 0.50; two links `lab` at joint friction 0.02 1.00 to 1.00; three links at default friction 0 to 0). One test limit moved: the one-link `mid` nominal hold error is now 1.11 degrees (was 0.51), and `test_band_is_measured_against_the_reference_end` allows 1.5 degrees instead of 1.

After the hold change the selection was run again: 37 transitions at 95% on the selection seed, and no transition loses more than 3 of 200 trials to the band. What remains is the motion itself: 19 transitions whose best direct motion falls short, the worst being 101->111 at 0.19 and four more transitions into 111 at 0.60 to 0.83.

**Routes (`npend.planner.route`, `scripts/score_routes.py`).** A transition does not have to be one planned motion. `best_routes` takes the selection-seed rate of every direct transition and, for each pair of configurations, picks the chain of direct transitions with the highest product of rates, up to 3 legs, and only when it beats the direct motion by more than 0.01. `join` makes one reference of the legs: each leg is shifted by whole turns and by the cart position so that it starts where the previous one ended, with 0.5 s at rest at each waypoint. The joined reference is tracked and held like any other; nothing in the tracker changes. 23 of the 56 transitions take a route (20 with two legs, 3 with three), most of them through 000: all-down is the configuration every motion reaches reliably and leaves reliably. 101->111 becomes 101->000->111.

## 3. Scores at 1,000 trials

Both runs: `scripts/score_routes.py`, 1,000 trials per transition, 6 workers, 57 and 58 minutes.

| | seed 1 | seed 11 |
|---|---|---|
| transitions at 0.95 or above | 56 of 56 | 56 of 56 |
| at 0.99 or above | 47 | 45 |
| lowest rate | 0.966 (110->011) | 0.951 (110->011) |
| mean rate | 0.9940 | 0.9926 |
| lowest direct / lowest routed | 0.966 / 0.968 | 0.951 / 0.968 |
| failed trials of 56,000: plant / band | 115 / 219 | 161 / 256 |
| hold error of successful trials: median over transitions of the median, largest 90th percentile | 1.03 / 4.28 deg | 1.00 / 4.17 deg |
| cart's peak distance from the centre in the hold, successful trials: median over transitions of the median, largest | 0.11 / 0.75 m | 0.11 / 0.92 m |
| cart at the end of a successful trial: largest distance, largest speed | 0.48 m, 0.78 m/s | 0.45 m, 0.61 m/s |

Columns: "stored, classical" is the stored motion with the classical tracker and the old hold scale (200 trials, seed 3); "indicator-chosen" is the Task 8 library with the same controller (1,000 trials, seed 1); "selected direct motion" is the best direct candidate with the damping-estimating tracker and the new hold scale, on the selection seed (200 trials, seed 3), with its duration; the last columns are the route actually scored (`direct` when the selected motion is used alone), its duration including dwells, its rate on seeds 1 and 11 (1,000 trials each), and where the seed-1 failures happened: plant failures during the reference / within 2 s after it / later, then trials that stayed up but left the 5 degree band.

| transition | stored, classical | indicator-chosen, classical (1,000) | selected direct motion (T s), selection seed | route | T (s) | seed 1 | seed 11 | fail ref/settle/hold, band (seed 1) |
|---|---|---|---|---|---|---|---|---|
| 000->001 | 0.625 | 0.708 | 1.000 (4) | direct | 4 | 0.995 | 0.992 | 5/0/0, 0 |
| 000->010 | 0.620 | 0.610 | 0.910 (2.5) | 000>100>010 | 5.5 | 1.000 | 1.000 | 0/0/0, 0 |
| 000->011 | 0.005 | 0.740 | 0.985 (4) | direct | 4 | 0.967 | 0.958 | 0/3/0, 30 |
| 000->100 | 1.000 | 1.000 | 1.000 (2.5) | direct | 2.5 | 1.000 | 1.000 | 0/0/0, 0 |
| 000->101 | 0.200 | 0.638 | 0.860 (2.5) | 000>100>010>101 | 10 | 1.000 | 1.000 | 0/0/0, 0 |
| 000->110 | 0.360 | 0.867 | 1.000 (4) | direct | 4 | 0.991 | 0.991 | 9/0/0, 0 |
| 000->111 | 0.815 | 0.919 | 1.000 (4) | direct | 4 | 0.995 | 0.998 | 1/0/0, 4 |
| 001->000 | 1.000 | 1.000 | 1.000 (4) | direct | 4 | 1.000 | 1.000 | 0/0/0, 0 |
| 001->010 | 0.595 | 0.721 | 0.745 (2.5) | 001>000>100>010 | 10 | 1.000 | 1.000 | 0/0/0, 0 |
| 001->011 | 0.045 | 0.466 | 0.530 (2.5) | 001>000>011 | 8.5 | 0.968 | 0.969 | 0/3/0, 29 |
| 001->100 | 0.740 | 0.706 | 0.890 (4) | 001>000>100 | 7 | 1.000 | 1.000 | 0/0/0, 0 |
| 001->101 | 0.420 | 0.845 | 0.860 (4) | 001>110>010>101 | 10 | 0.978 | 0.975 | 22/0/0, 0 |
| 001->110 | 0.625 | 0.923 | 0.985 (2.5) | 001>000>110 | 8.5 | 0.993 | 0.992 | 7/0/0, 0 |
| 001->111 | 0.550 | 0.492 | 0.655 (2.5) | 001>000>111 | 8.5 | 0.994 | 0.994 | 2/0/0, 4 |
| 010->000 | 0.445 | 0.762 | 1.000 (4) | direct | 4 | 0.998 | 0.996 | 2/0/0, 0 |
| 010->001 | 0.120 | 0.930 | 1.000 (2.5) | direct | 2.5 | 1.000 | 0.999 | 0/0/0, 0 |
| 010->011 | 0.355 | 0.232 | 0.620 (2.5) | 010>100>011 | 5.5 | 0.972 | 0.968 | 0/0/0, 28 |
| 010->100 | 1.000 | 1.000 | 1.000 (2.5) | direct | 2.5 | 1.000 | 1.000 | 0/0/0, 0 |
| 010->101 | 0.380 | 0.993 | 1.000 (4) | direct | 4 | 1.000 | 1.000 | 0/0/0, 0 |
| 010->110 | 1.000 | 1.000 | 1.000 (2.5) | direct | 2.5 | 1.000 | 1.000 | 0/0/0, 0 |
| 010->111 | 0.310 | 0.507 | 0.985 (2.5) | 010>000>111 | 8.5 | 0.993 | 0.990 | 3/0/0, 4 |
| 011->000 | 0.520 | 0.479 | 1.000 (2.5) | direct | 2.5 | 1.000 | 1.000 | 0/0/0, 0 |
| 011->001 | 0.560 | 0.732 | 0.915 (2.5) | 011>000>001 | 7 | 1.000 | 1.000 | 0/0/0, 0 |
| 011->010 | 1.000 | 0.967 | 1.000 (4) | direct | 4 | 1.000 | 1.000 | 0/0/0, 0 |
| 011->100 | 0.990 | 0.310 | 1.000 (2.5) | direct | 2.5 | 1.000 | 1.000 | 0/0/0, 0 |
| 011->101 | 0.900 | 0.963 | 0.955 (2.5) | 011>010>101 | 8.5 | 1.000 | 1.000 | 0/0/0, 0 |
| 011->110 | 1.000 | 1.000 | 1.000 (2.5) | direct | 2.5 | 1.000 | 1.000 | 0/0/0, 0 |
| 011->111 | 0.605 | 0.611 | 0.670 (2.5) | 011>000>111 | 7 | 0.994 | 0.994 | 2/0/0, 4 |
| 100->000 | 0.610 | 1.000 | 1.000 (2.5) | direct | 2.5 | 1.000 | 1.000 | 0/0/0, 0 |
| 100->001 | 0.905 | 0.788 | 0.990 (2.5) | direct | 2.5 | 0.981 | 0.975 | 8/11/0, 0 |
| 100->010 | 0.940 | 1.000 | 1.000 (2.5) | direct | 2.5 | 1.000 | 1.000 | 0/0/0, 0 |
| 100->011 | 0.400 | 0.776 | 0.995 (2.5) | direct | 2.5 | 0.975 | 0.962 | 0/0/0, 25 |
| 100->101 | 0.565 | 0.729 | 0.935 (4) | 100>010>101 | 7 | 1.000 | 1.000 | 0/0/0, 0 |
| 100->110 | 0.710 | 0.679 | 0.910 (2.5) | 100>000>110 | 7 | 0.996 | 0.994 | 4/0/0, 0 |
| 100->111 | 0.270 | 0.160 | 0.600 (4) | 100>000>111 | 7 | 0.991 | 0.991 | 5/0/0, 4 |
| 101->000 | 0.705 | 1.000 | 1.000 (2.5) | direct | 2.5 | 1.000 | 1.000 | 0/0/0, 0 |
| 101->001 | 0.730 | 0.490 | 0.900 (2.5) | 101>000>001 | 7 | 1.000 | 1.000 | 0/0/0, 0 |
| 101->010 | 1.000 | 1.000 | 1.000 (2.5) | direct | 2.5 | 1.000 | 1.000 | 0/0/0, 0 |
| 101->011 | 0.370 | 0.533 | 0.940 (2.5) | 101>100>011 | 5.5 | 0.972 | 0.969 | 0/0/0, 28 |
| 101->100 | 1.000 | 0.811 | 1.000 (2.5) | direct | 2.5 | 1.000 | 1.000 | 0/0/0, 0 |
| 101->110 | 0.910 | 0.930 | 0.995 (2.5) | direct | 2.5 | 0.993 | 0.985 | 7/0/0, 0 |
| 101->111 | 0.180 | 0.018 | 0.190 (2.5) | 101>000>111 | 7 | 0.995 | 0.995 | 1/0/0, 4 |
| 110->000 | 0.965 | 0.852 | 1.000 (4) | direct | 4 | 1.000 | 1.000 | 0/0/0, 0 |
| 110->001 | 0.690 | 0.871 | 1.000 (2.5) | direct | 2.5 | 1.000 | 1.000 | 0/0/0, 0 |
| 110->010 | 1.000 | 1.000 | 1.000 (2.5) | direct | 2.5 | 1.000 | 1.000 | 0/0/0, 0 |
| 110->011 | 0.750 | 0.476 | 0.990 (2.5) | direct | 2.5 | 0.966 | 0.951 | 4/5/0, 25 |
| 110->100 | 1.000 | 1.000 | 1.000 (2.5) | direct | 2.5 | 1.000 | 1.000 | 0/0/0, 0 |
| 110->101 | 0.925 | 0.908 | 0.970 (2.5) | 110>010>101 | 7 | 1.000 | 1.000 | 0/0/0, 0 |
| 110->111 | 0.240 | 0.309 | 0.830 (4) | 110>000>111 | 8.5 | 0.992 | 0.992 | 4/0/0, 4 |
| 111->000 | 1.000 | 1.000 | 1.000 (4) | direct | 4 | 1.000 | 1.000 | 0/0/0, 0 |
| 111->001 | 0.985 | 0.972 | 0.995 (2.5) | direct | 2.5 | 0.993 | 0.982 | 4/3/0, 0 |
| 111->010 | 1.000 | 1.000 | 1.000 (2.5) | direct | 2.5 | 1.000 | 1.000 | 0/0/0, 0 |
| 111->011 | 0.515 | 0.486 | 0.885 (4) | 111>100>011 | 7 | 0.974 | 0.971 | 0/0/0, 26 |
| 111->100 | 0.985 | 1.000 | 1.000 (4) | direct | 4 | 1.000 | 1.000 | 0/0/0, 0 |
| 111->101 | 0.690 | 0.745 | 0.850 (2.5) | 111>010>101 | 7 | 1.000 | 1.000 | 0/0/0, 0 |
| 111->110 | 1.000 | 1.000 | 1.000 (2.5) | direct | 2.5 | 1.000 | 1.000 | 0/0/0, 0 |

## 4. Chained runs

Added 2026-12-07 after the scoring above. The design also asks that each transition be reliable inside chained runs of 20 random transitions in a row, each starting from the state the last one ended in. `scripts/score_chains.py`: 24 random sequences of 20 transitions (random walks over the 8 configurations from all-down), 50 rigs per sequence, seeds 1 and 11, the same routes, tracker and trial rule. Each transition is tracked and then held for 2 s plus the 10 s window; the next one starts from that plant state as it is (cart position and speed, motor force, delay line), with whole turns taken off the link angles, the planned reference (which starts at the track centre) and a freshly started tracker. A rig's chain stops at its first failed transition.

| | seed 1 | seed 11 |
|---|---|---|
| attempted transitions that succeed | 22,968 of 23,073 (0.9954) | 22,600 of 22,729 (0.9943) |
| failures: plant / band | 35 / 70 | 41 / 88 |
| transitions at 0.95 or above inside chains | 56 of 56 (lowest 110->011, 0.953) | 56 of 56 (lowest 000->011, 0.961) |
| rigs that finish all 20 | 1,095 of 1,200 (0.9125) | 1,071 of 1,200 (0.8925) |
| rate by position in the chain: transitions 1-5, 6-10, 11-15, 16-20 | 0.9960, 0.9957, 0.9953, 0.9948 | 0.9944, 0.9952, 0.9927, 0.9950 |
| attempts per transition, fewest and most | 98, 729 | 185, 825 |
| cart at the start of a transition: largest distance from the centre, largest speed | 0.48 m, 0.49 m/s | 0.46 m, 0.73 m/s |

The seed-11 run was added later the same day with the same command and `--seed 11`.

So a transition does end in a state the next one can start from: the rate inside chains (0.9954 and 0.9943) is the rate from rest (0.9940 and 0.9926), and it does not fall along the chain. With the design's definition, three links are feasible on this grade and variant in simulation, subject to the limits below. Attempts per transition are fewer than the 1,000 of the from-rest scoring, and the seven transitions into 011 are again the lowest (0.953 to 0.983 on seed 1, 0.961 to 0.978 on seed 11). Choices made here that the design does not fix: the next reference is not shifted to where the cart is, the tracker forgets its damping estimate between transitions, and a chain stops at its first failure.

    ./dev python scripts/score_chains.py --n 3 --grade lab --joint-friction 0.02 --library-root data/references_jf0.02_selected_adaptive --tracker adaptive --sequences 24 --rigs 50 --length 20 --seed 1 --out out/score_chains_s1.jsonl

## 5. What this costs and what is not established

- **A route is not one motion.** 23 transitions pass through other configurations, stop there for 0.5 s and take up to 10 s. The design says the time limit is generous and does not say whether waypoints are allowed. Without routes, 37 of the 56 direct motions reach 95% on the selection seed, and the direct motions of the other 19 were not scored at 1,000 trials. Whether a route counts is the project owner's decision.
- **The cart is not judged, and it travels far.** (Chained runs, section 4, show that the cart's state at the end of a transition does not stop the next one; they do not make the cart criterion pass.) The success rule only requires the cart to stay on the track. With the tighter hold the cart's peak distance from the centre during the hold is typically 0.11 m but reaches 0.75 m (seed 1) and 0.92 m (seed 11) in successful trials, on a track of 1 m half-length, and the cart can still be moving at the end of the trial (up to 0.78 m/s). The design asks for the cart at rest near the centre; that criterion would lower these rates by an amount not measured here.
- **Seed 1 is not fully independent of the tuning.** The motions and routes were chosen on seed 3, but the hold scale was chosen from hold-only and full-transition runs on seed 1 (200 trials). Seed 11 was used for nothing before its scoring run.
- **Selection-seed rates read high**, as expected: for example the direct 000->011 motion is 0.985 on the selection seed and 0.967 and 0.958 at 1,000 trials. Routes are chosen by the product of such rates, which also assumes the legs fail independently; the scored rates of the 23 routes are within 0.03 of that product.
- **One variant, one grade.** Low-friction joints (2e-5 N m, an unverified estimate), `lab` grade. `mid` and `hobby`, the default joint friction and design B were not tried with the new tracker, the tighter hold (beyond the check in section 2) or routes. `full` does not randomize motor lag, delay, force scale or encoder resolution.
- **The damping-estimating tracker is tied to the simulator's friction model.** It estimates one viscous coefficient per joint. Real joints have stiction and friction that varies with angle and load; whether the estimate helps there is unknown. The `known` tracker (true damping given) was not scored on the 56 transitions, so the value of a calibration step is not measured.
- **Not everything was re-measured after the hold change.** The indicator-chosen library and the classical trial selection were scored with the old hold scale (0.05). The stored library was never scored at 1,000 trials.
- **Candidates.** Alternatives were planned at two durations with a handful of initial guesses. For the 19 transitions that needed a route, a wider search for direct motions was not tried.
- **Nothing here is a new method.** Augmenting a Kalman filter's state with a parameter and feeding the estimate back, choosing among motions by simulated trials, and chaining library motions through reliable waypoints are all established ideas. No literature check was made for the routing step.
- **The before-and-after columns mix changes.** No transition scores lower at 1,000 trials than its stored motion did with the classical tracker at 200, but that comparison changes the motion, the tracker, the hold scale and the trial count at once. The rows of the table in section 2 separate them as far as was measured.

## 6. Reproduce

    ./dev python scripts/plan_trackable.py --n 3 --grade lab --joint-friction 0.02
    ./dev python scripts/select_by_trials.py --n 3 --grade lab --joint-friction 0.02 --trials 200 --seed 3 --tracker adaptive
    ./dev python scripts/score_routes.py --n 3 --grade lab --joint-friction 0.02 --library-root data/references_jf0.02_selected_adaptive --tracker adaptive --trials 1000 --seed 1 --out out/score_routes_s1.jsonl

The first takes about 40 minutes on 6 workers, the second about 2 hours, the third about one hour per seed. Each is resumable. Do not run two of them, or one of them and the test suite, at the same time on a 16 GB WSL: the workers fill the memory and WSL dies.

Libraries: `data/references_jf0.02_trackable/` (indicator-chosen, with `trackable_candidates.json`) and `data/references_jf0.02_selected_adaptive/` (trial-selected for the damping-estimating tracker, with `selected_candidates.json`: every candidate's rate, indicators and failure counts). The trial-selected library for the classical tracker was made with the old hold scale and is not committed.
