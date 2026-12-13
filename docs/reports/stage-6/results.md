# Stage 6 results

Written by `scripts/stage6.py report` from the trial records under `out/stage6`. Each cell is successes of trials under the links-only rule, then with the cart judged as well (in brackets). "Pooled" is over the transitions that do not end at 011, links-only rule, with its 95% Wilson interval taken at the effective number of trials: the transitions of a point share their rigs, so trials of one rig are not independent, and the trials are divided by the design effect (deff) of the rigs as clusters. The last column is the same with the cart judged.

| point | set | 000 to 111 | 101 to 111 | 111 to 000 | 010 to 101 | 110 to 001 | 100 to 010 | 011 to 100 | 000 to 011 | pooled | pooled, cart judged |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | none | 60 of 60 (57) | 60 of 60 (57) | 60 of 60 (60) | 60 of 60 (60) | 60 of 60 (60) | 59 of 60 (59) | 60 of 60 (60) | 59 of 60 (59) | 419 of 420, 99.8% (98.7 to 100.0; deff 1.00) | 413 of 420, 98.3% (95.7 to 99.4) |
| base_lasttick | cart speed judged at the last tick | 60 of 60 (45) | 60 of 60 (49) | 60 of 60 (60) | 60 of 60 (59) | 60 of 60 (60) | 59 of 60 (59) | 60 of 60 (60) | 59 of 60 (58) | 419 of 420, 99.8% (98.7 to 100.0; deff 1.00) | 392 of 420, 93.3% (90.0 to 95.6) |
| base_seed22 | none | 60 of 60 (58) | 58 of 60 (55) | 60 of 60 (60) | 60 of 60 (60) | 60 of 60 (60) | 60 of 60 (60) | 60 of 60 (60) | 54 of 60 (54) | 418 of 420, 99.5% (98.3 to 99.9; deff 1.00) | 413 of 420, 98.3% (96.0 to 99.3) |
| bits_12 | enc_bits=12 | 58 of 60 (42) | 19 of 60 (10) | 54 of 60 (54) |  |  |  |  | 13 of 60 (11) | 131 of 180, 72.8% (65.9 to 78.8; deff 1.00) | 106 of 180, 58.9% (51.6 to 65.8) |
| bits_14 | enc_bits=14 | 60 of 60 (58) | 48 of 60 (47) | 60 of 60 (60) |  |  |  |  | 45 of 60 (44) | 168 of 180, 93.3% (88.7 to 96.1; deff 1.00) | 165 of 180, 91.7% (86.3 to 95.0) |
| bits_15 | enc_bits=15 | 60 of 60 (57) | 59 of 60 (57) | 60 of 60 (60) |  |  |  |  | 56 of 60 (56) | 179 of 180, 99.4% (96.9 to 99.9; deff 1.01) | 174 of 180, 96.7% (91.4 to 98.8) |
| cart1 | cart 1 times the grade's, cart speed judged at the last tick | 60 of 60 (52) | 60 of 60 (52) | 60 of 60 (60) | 60 of 60 (60) | 60 of 60 (59) | 60 of 60 (60) | 60 of 60 (60) | 19 of 60 (18) | 420 of 420, 100.0% (99.1 to 100.0; deff 1.00) | 403 of 420, 96.0% (92.8 to 97.8) |
| cart1_f202 | f_max=202.5, cart 1 times the grade's | 60 of 60 (59) |  |  |  |  |  |  | 13 of 60 (13) | 60 of 60, 100.0% (94.0 to 100.0; deff 1.00) | 59 of 60, 98.3% (91.0 to 99.7) |
| cart1_plain_hold | cart 1 times the grade's, cart speed judged at the last tick, plain hold | 60 of 60 (21) |  | 60 of 60 (60) |  |  |  |  | 17 of 60 (7) | 120 of 120, 100.0% (96.9 to 100.0; deff 1.00) | 81 of 120, 67.5% (58.7 to 75.2) |
| cm1_cd5 | cart 1 times the grade's, cart friction and force of one 5 times the grade's | 23 of 60 (23) |  |  |  |  |  |  | 22 of 60 (22) | 23 of 60, 38.3% (27.0 to 51.1; deff 1.02) | 23 of 60, 38.3% (27.0 to 51.1) |
| cm1_cd5_kept | cart 1 times the grade's, cart friction and force of one 5 times the grade's, unverified replans tracked | 60 of 60 (57) |  |  |  |  |  |  | 58 of 60 (58) | 60 of 60, 100.0% (94.0 to 100.0; deff 1.00) | 57 of 60, 95.0% (86.2 to 98.3) |
| cm2_cd5 | cart 2 times the grade's, cart friction and force of one 5 times the grade's | 47 of 60 (46) |  |  |  |  |  |  | 30 of 60 (30) | 47 of 60, 78.3% (66.3 to 86.9; deff 1.02) | 46 of 60, 76.7% (64.5 to 85.6) |
| cm5_cd1 | cart friction and force of one 1 times the grade's | 60 of 60 (56) |  |  |  |  |  |  | 56 of 60 (56) | 60 of 60, 100.0% (94.0 to 100.0; deff 1.00) | 56 of 60, 93.3% (84.0 to 97.4) |
| delay_15ms | delay_s=0.015 | 60 of 60 (55) | 60 of 60 (55) | 60 of 60 (60) |  |  |  |  | 53 of 60 (53) | 180 of 180, 100.0% (97.9 to 100.0; deff 1.00) | 170 of 180, 94.4% (88.7 to 97.4) |
| delay_6ms | delay_s=0.006 | 60 of 60 (57) | 60 of 60 (56) | 60 of 60 (60) |  |  |  |  | 58 of 60 (58) | 180 of 180, 100.0% (97.9 to 100.0; deff 1.00) | 173 of 180, 96.1% (90.2 to 98.5) |
| delay_8ms | delay_s=0.008 | 60 of 60 (55) | 60 of 60 (55) | 60 of 60 (60) |  |  |  |  | 56 of 60 (56) | 180 of 180, 100.0% (97.9 to 100.0; deff 1.00) | 170 of 180, 94.4% (88.2 to 97.5) |
| jf_0.3 | joint friction 0.3, link weight 10 | 60 of 60 (49) | 60 of 60 (46) | 60 of 60 (60) |  |  |  |  | 55 of 60 (55) | 180 of 180, 100.0% (97.9 to 100.0; deff 1.00) | 155 of 180, 86.1% (78.2 to 91.5) |
| jf_0.5 | joint friction 0.5, link weight 10, cart 1 times the grade's, cart speed judged at the last tick | 52 of 60 (31) | 52 of 60 (27) | 60 of 60 (60) |  |  |  |  |  | 164 of 180, 91.1% (85.0 to 94.9; deff 1.38) | 118 of 180, 65.6% (58.2 to 72.3) |
| jf_0.5_cm5 | joint friction 0.5, link weight 10, cart speed judged at the last tick | 51 of 60 (26) | 50 of 60 (28) | 60 of 60 (60) |  |  |  |  | 38 of 60 (38) | 161 of 180, 89.4% (83.0 to 93.6; deff 1.38) | 114 of 180, 63.3% (56.1 to 70.0) |
| jf_1 | joint friction 1, link weight 10, cart 1 times the grade's, cart speed judged at the last tick | 14 of 60 (4) | 20 of 60 (10) | 60 of 60 (60) |  |  |  |  |  | 94 of 180, 52.2% (45.0 to 59.4; deff 1.00) | 74 of 180, 41.1% (34.2 to 48.4) |
| lab | grade lab | 60 of 60 (60) | 60 of 60 (60) | 60 of 60 (60) | 60 of 60 (60) | 60 of 60 (60) | 60 of 60 (60) | 60 of 60 (60) | 59 of 60 (59) | 420 of 420, 100.0% (99.1 to 100.0; deff 1.00) | 420 of 420, 100.0% (99.1 to 100.0) |
| lag_10ms | motor_lag_s=0.01 | 60 of 60 (55) | 60 of 60 (54) | 60 of 60 (60) |  |  |  |  | 58 of 60 (58) | 180 of 180, 100.0% (97.9 to 100.0; deff 1.00) | 169 of 180, 93.9% (87.2 to 97.2) |
| lag_30ms | motor_lag_s=0.03 | 60 of 60 (52) | 60 of 60 (49) | 60 of 60 (60) |  |  |  |  | 49 of 60 (49) | 180 of 180, 100.0% (97.9 to 100.0; deff 1.00) | 161 of 180, 89.4% (82.7 to 93.8) |
| light | joint friction 0.02, link weight 1, cart 1 times the grade's, cart speed judged at the last tick |  |  |  |  |  |  |  | 58 of 60 (57) |  |  |
| lm_2 | joint friction 0.04, link weight 2, cart 1 times the grade's, cart speed judged at the last tick | 60 of 60 (47) |  |  |  |  |  |  | 58 of 60 (57) | 60 of 60, 100.0% (94.0 to 100.0; deff 1.00) | 47 of 60, 78.3% (66.3 to 86.9) |
| lm_5 | joint friction 0.1, link weight 5, cart 1 times the grade's, cart speed judged at the last tick | 59 of 60 (49) |  |  |  |  |  |  | 50 of 60 (49) | 59 of 60, 98.3% (91.0 to 99.7; deff 1.02) | 49 of 60, 81.7% (70.0 to 89.5) |
| offset_0.2 | enc_offset_deg=0.2, cart 1 times the grade's, cart speed judged at the last tick | 60 of 60 (52) | 60 of 60 (52) | 59 of 60 (59) |  |  |  |  |  | 179 of 180, 99.4% (96.9 to 99.9; deff 1.01) | 163 of 180, 90.6% (83.7 to 94.7) |
| offset_0.5 | enc_offset_deg=0.5 | 60 of 60 (57) | 60 of 60 (56) | 60 of 60 (60) |  |  |  |  | 58 of 60 (58) | 180 of 180, 100.0% (97.9 to 100.0; deff 1.00) | 173 of 180, 96.1% (90.2 to 98.5) |
| push_0.025 | push_scale=0.025 | 60 of 60 (60) |  |  |  |  |  |  | 60 of 60 (60) | 60 of 60, 100.0% (94.0 to 100.0; deff 1.00) | 60 of 60, 100.0% (94.0 to 100.0) |
| push_0.075 | push_scale=0.075 | 53 of 60 (45) |  |  |  |  |  |  | 36 of 60 (36) | 53 of 60, 88.3% (77.7 to 94.3; deff 1.02) | 45 of 60, 75.0% (62.7 to 84.3) |
| push_0.10 | push_scale=0.1, cart 1 times the grade's, cart speed judged at the last tick | 36 of 60 (30) | 34 of 60 (29) | 60 of 60 (60) |  |  |  |  |  | 130 of 180, 72.2% (63.7 to 79.4; deff 1.47) | 119 of 180, 66.1% (57.9 to 73.4) |
| push_0.10_cm5 | push_scale=0.1, cart speed judged at the last tick | 32 of 60 (25) | 31 of 60 (26) | 60 of 60 (60) |  |  |  |  | 18 of 60 (17) | 123 of 180, 68.3% (59.4 to 76.1; deff 1.54) | 111 of 180, 61.7% (53.3 to 69.4) |
| spread_0.10 | spread=0.1 | 60 of 60 (58) | 60 of 60 (58) | 60 of 60 (60) |  |  |  |  | 56 of 60 (55) | 180 of 180, 100.0% (97.9 to 100.0; deff 1.00) | 176 of 180, 97.8% (92.2 to 99.4) |
| spread_0.20 | spread=0.2 | 60 of 60 (55) | 59 of 60 (55) | 60 of 60 (60) |  |  |  |  | 53 of 60 (52) | 179 of 180, 99.4% (96.9 to 99.9; deff 1.01) | 170 of 180, 94.4% (87.7 to 97.6) |

## Points pooled

The same columns over several points (for a second seed: other rigs), rigs as clusters.

| points | 000 to 111 | 101 to 111 | 111 to 000 | 010 to 101 | 110 to 001 | 100 to 010 | 011 to 100 | 000 to 011 | pooled | pooled, cart judged |
|---|---|---|---|---|---|---|---|---|---|---|
| base + base_seed22 | 120 of 120 (115), 100.0% (96.9 to 100.0) | 118 of 120 (112), 98.3% (94.1 to 99.5) | 120 of 120 (120), 100.0% (96.9 to 100.0) | 120 of 120 (120), 100.0% (96.9 to 100.0) | 120 of 120 (120), 100.0% (96.9 to 100.0) | 119 of 120 (119), 99.2% (95.4 to 99.9) | 120 of 120 (120), 100.0% (96.9 to 100.0) | 113 of 120 (113), 94.2% (88.4 to 97.2) | 837 of 840, 99.6% (99.0 to 99.9; deff 1.00) | 826 of 840, 98.3% (96.8 to 99.1) |

## Failures by kind

| point | trials | calibration left the track | not replanned | plant failed (track end or fall) | links outside the band | cart not at rest near the centre only | median cart at end, cm | largest cart excursion in the hold, cm |
|---|---|---|---|---|---|---|---|---|
| base | 3360 | 0 | 2 | 29 | 7 | 23 | 0.7 | 21 |
| base_lasttick | 480 | 0 | 1 | 0 | 1 | 28 | 1.0 | 12 |
| base_seed22 | 3360 | 0 | 2 | 27 | 33 | 18 | 0.9 | 21 |
| bits_12 | 240 | 0 | 1 | 93 | 2 | 27 | 0.8 | 39 |
| bits_14 | 240 | 0 | 0 | 26 | 1 | 4 | 0.8 | 32 |
| bits_15 | 240 | 0 | 0 | 4 | 1 | 5 | 0.7 | 13 |
| cart1 | 480 | 0 | 0 | 40 | 1 | 18 | 0.5 | 14 |
| cart1_f202 | 120 | 0 | 0 | 45 | 2 | 1 | 0.8 | 8 |
| cart1_plain_hold | 180 | 0 | 0 | 43 | 0 | 49 | 4.3 | 39 |
| cm1_cd5 | 120 | 0 | 74 | 0 | 1 | 0 | 0.7 | 6 |
| cm1_cd5_kept | 120 | 0 | 0 | 0 | 2 | 3 | 0.9 | 6 |
| cm2_cd5 | 120 | 0 | 30 | 11 | 2 | 1 | 1.0 | 7 |
| cm5_cd1 | 120 | 0 | 0 | 1 | 3 | 4 | 1.6 | 13 |
| delay_15ms | 240 | 0 | 0 | 0 | 7 | 10 | 0.8 | 11 |
| delay_6ms | 240 | 0 | 0 | 0 | 2 | 7 | 0.7 | 10 |
| delay_8ms | 240 | 0 | 0 | 1 | 3 | 10 | 0.7 | 21 |
| jf_0.3 | 240 | 0 | 1 | 0 | 4 | 25 | 0.8 | 11 |
| jf_0.5 | 180 | 0 | 0 | 1 | 15 | 46 | 0.5 | 11 |
| jf_0.5_cm5 | 240 | 0 | 0 | 0 | 41 | 47 | 0.8 | 15 |
| jf_1 | 180 | 0 | 0 | 23 | 63 | 20 | 0.2 | 12 |
| lab | 480 | 0 | 0 | 0 | 1 | 0 | 0.5 | 8 |
| lag_10ms | 240 | 0 | 0 | 0 | 2 | 11 | 0.8 | 12 |
| lag_30ms | 240 | 0 | 0 | 0 | 11 | 19 | 1.2 | 18 |
| light | 60 | 0 | 0 | 1 | 1 | 1 | 1.5 | 10 |
| lm_2 | 120 | 0 | 1 | 0 | 1 | 14 | 1.1 | 9 |
| lm_5 | 120 | 0 | 0 | 10 | 1 | 11 | 1.0 | 9 |
| offset_0.2 | 180 | 0 | 1 | 0 | 0 | 16 | 0.4 | 7 |
| offset_0.5 | 240 | 0 | 0 | 0 | 2 | 7 | 0.8 | 9 |
| push_0.025 | 120 | 0 | 0 | 0 | 0 | 0 | 0.7 | 6 |
| push_0.075 | 120 | 0 | 0 | 0 | 31 | 8 | 1.5 | 14 |
| push_0.10 | 180 | 0 | 0 | 1 | 49 | 11 | 0.4 | 15 |
| push_0.10_cm5 | 240 | 0 | 0 | 2 | 97 | 13 | 0.4 | 22 |
| spread_0.10 | 240 | 0 | 1 | 0 | 3 | 5 | 0.7 | 9 |
| spread_0.20 | 240 | 0 | 1 | 0 | 7 | 10 | 0.7 | 10 |

## Every transition scored on the base point

56 of 56 transitions scored. Each cell is successes of 60 under the links-only rule, then with the cart judged (in brackets); rows are the start, columns the target. A transition passes at 57 or more. Intervals in the second table take rigs as clusters, as above.

| start | 000 | 001 | 010 | 011 | 100 | 101 | 110 | 111 |
|---|---|---|---|---|---|---|---|---|
| 000 |  | 60 (60) | 60 (60) | 59 (59) | 60 (60) | 60 (60) | 60 (60) | 60 (57) |
| 001 | 60 (60) |  | 60 (60) | 31 (31) | 60 (60) | 60 (60) | 60 (60) | 60 (57) |
| 010 | 60 (60) | 59 (59) |  | 58 (58) | 60 (60) | 60 (60) | 60 (60) | 60 (57) |
| 011 | 60 (60) | 60 (60) | 60 (60) |  | 60 (60) | 60 (60) | 60 (60) | 60 (57) |
| 100 | 60 (60) | 60 (60) | 59 (59) | 59 (59) |  | 60 (60) | 60 (60) | 60 (57) |
| 101 | 60 (60) | 60 (60) | 60 (60) | 59 (59) | 60 (60) |  | 60 (60) | 60 (57) |
| 110 | 60 (60) | 60 (60) | 59 (59) | 60 (60) | 60 (60) | 60 (60) |  | 60 (55) |
| 111 | 60 (60) | 60 (60) | 60 (60) | 59 (59) | 60 (60) | 60 (60) | 60 (60) |  |

| target | transitions scored | passing | trials | cart judged |
|---|---|---|---|---|
| 000 | 7 | 7 | 420 of 420, 100.0% (99.1 to 100.0; deff 1.00) | 420 of 420, 100.0% (99.1 to 100.0) |
| 001 | 7 | 7 | 419 of 420, 99.8% (98.7 to 100.0; deff 1.00) | 419 of 420, 99.8% (98.7 to 100.0) |
| 010 | 7 | 7 | 418 of 420, 99.5% (98.3 to 99.9; deff 1.00) | 418 of 420, 99.5% (98.3 to 99.9) |
| 011 | 7 | 6 | 385 of 420, 91.7% (88.2 to 94.2; deff 1.29) | 385 of 420, 91.7% (88.2 to 94.2) |
| 100 | 7 | 7 | 420 of 420, 100.0% (99.1 to 100.0; deff 1.00) | 420 of 420, 100.0% (99.1 to 100.0) |
| 101 | 7 | 7 | 420 of 420, 100.0% (99.1 to 100.0; deff 1.00) | 420 of 420, 100.0% (99.1 to 100.0) |
| 110 | 7 | 7 | 420 of 420, 100.0% (99.1 to 100.0; deff 1.00) | 420 of 420, 100.0% (99.1 to 100.0) |
| 111 | 7 | 7 | 420 of 420, 100.0% (99.1 to 100.0; deff 1.00) | 397 of 420, 94.5% (87.0 to 97.8) |
| not 011 | 49 | 49 | 2937 of 2940, 99.9% (99.7 to 100.0; deff 1.00) | 2914 of 2940, 99.1% (98.0 to 99.6) |
| all | 56 | 55 | 3322 of 3360, 98.9% (98.4 to 99.2; deff 1.19) | 3299 of 3360, 98.2% (97.3 to 98.8) |

## Every transition scored on the base point's second seed (22)

56 of 56 transitions scored. Each cell is successes of 60 under the links-only rule, then with the cart judged (in brackets); rows are the start, columns the target. A transition passes at 57 or more. Intervals in the second table take rigs as clusters, as above.

| start | 000 | 001 | 010 | 011 | 100 | 101 | 110 | 111 |
|---|---|---|---|---|---|---|---|---|
| 000 |  | 60 (60) | 60 (60) | 54 (54) | 60 (60) | 60 (60) | 60 (60) | 60 (58) |
| 001 | 60 (60) |  | 60 (60) | 36 (36) | 60 (60) | 60 (60) | 60 (60) | 60 (57) |
| 010 | 60 (60) | 57 (57) |  | 55 (55) | 60 (60) | 60 (60) | 60 (60) | 60 (58) |
| 011 | 60 (60) | 60 (60) | 60 (60) |  | 60 (60) | 60 (60) | 60 (60) | 60 (58) |
| 100 | 59 (59) | 60 (60) | 60 (60) | 55 (55) |  | 60 (60) | 60 (60) | 59 (56) |
| 101 | 60 (60) | 60 (60) | 60 (60) | 57 (57) | 60 (60) |  | 60 (60) | 58 (55) |
| 110 | 60 (60) | 60 (60) | 59 (59) | 53 (53) | 60 (60) | 60 (60) |  | 60 (57) |
| 111 | 60 (60) | 60 (60) | 60 (60) | 56 (56) | 60 (60) | 60 (60) | 60 (60) |  |

| target | transitions scored | passing | trials | cart judged |
|---|---|---|---|---|
| 000 | 7 | 7 | 419 of 420, 99.8% (98.7 to 100.0; deff 1.00) | 419 of 420, 99.8% (98.7 to 100.0) |
| 001 | 7 | 7 | 417 of 420, 99.3% (97.9 to 99.8; deff 1.00) | 417 of 420, 99.3% (97.9 to 99.8) |
| 010 | 7 | 7 | 419 of 420, 99.8% (98.7 to 100.0; deff 1.00) | 419 of 420, 99.8% (98.7 to 100.0) |
| 011 | 7 | 1 | 366 of 420, 87.1% (80.2 to 91.9; deff 3.32) | 366 of 420, 87.1% (80.2 to 91.9) |
| 100 | 7 | 7 | 420 of 420, 100.0% (99.1 to 100.0; deff 1.00) | 420 of 420, 100.0% (99.1 to 100.0) |
| 101 | 7 | 7 | 420 of 420, 100.0% (99.1 to 100.0; deff 1.00) | 420 of 420, 100.0% (99.1 to 100.0) |
| 110 | 7 | 7 | 420 of 420, 100.0% (99.1 to 100.0; deff 1.00) | 420 of 420, 100.0% (99.1 to 100.0) |
| 111 | 7 | 7 | 417 of 420, 99.3% (97.3 to 99.8; deff 1.66) | 399 of 420, 95.0% (88.9 to 97.8) |
| not 011 | 49 | 49 | 2932 of 2940, 99.7% (99.4 to 99.9; deff 1.14) | 2914 of 2940, 99.1% (98.2 to 99.6) |
| all | 56 | 50 | 3298 of 3360, 98.2% (97.1 to 98.8; deff 3.31) | 3280 of 3360, 97.6% (96.4 to 98.4) |

## Both seeds of the base point, transition by transition

56 transitions scored on both seeds, 120 rigs each. A transition passes here when its two counts together are 95% or more. Intervals take rigs as clusters.

| target | transitions | passing on both seeds | passing pooled | trials | cart judged |
|---|---|---|---|---|---|
| 000 | 7 | 7 | 7 | 839 of 840, 99.9% (99.3 to 100.0; deff 1.00) | 839 of 840, 99.9% (99.3 to 100.0) |
| 001 | 7 | 7 | 7 | 836 of 840, 99.5% (98.8 to 99.8; deff 1.00) | 836 of 840, 99.5% (98.8 to 99.8) |
| 010 | 7 | 7 | 7 | 837 of 840, 99.6% (99.0 to 99.9; deff 1.00) | 837 of 840, 99.6% (99.0 to 99.9) |
| 011 | 7 | 1 | 3 | 751 of 840, 89.4% (85.7 to 92.3; deff 2.50) | 751 of 840, 89.4% (85.7 to 92.3) |
| 100 | 7 | 7 | 7 | 840 of 840, 100.0% (99.5 to 100.0; deff 1.00) | 840 of 840, 100.0% (99.5 to 100.0) |
| 101 | 7 | 7 | 7 | 840 of 840, 100.0% (99.5 to 100.0; deff 1.00) | 840 of 840, 100.0% (99.5 to 100.0) |
| 110 | 7 | 7 | 7 | 840 of 840, 100.0% (99.5 to 100.0; deff 1.00) | 840 of 840, 100.0% (99.5 to 100.0) |
| 111 | 7 | 7 | 7 | 837 of 840, 99.6% (98.6 to 99.9; deff 1.66) | 796 of 840, 94.8% (90.4 to 97.2) |
| not 011 | 49 | 49 | 49 | 5869 of 5880, 99.8% (99.7 to 99.9; deff 1.10) | 5828 of 5880, 99.1% (98.5 to 99.5) |
| all | 56 | 50 | 52 | 6620 of 6720, 98.5% (98.0 to 98.9; deff 2.52) | 6579 of 6720, 97.9% (97.2 to 98.4) |

Under 95% with the two seeds together (counts of 60 on each seed): 000 to 011 59 and 54; 001 to 011 31 and 36; 010 to 011 58 and 55; 110 to 011 60 and 53.

## One and two links

The base rig's links and joint friction on a cart five times the grade's own, every transition of the link count, 60 rigs each. Pooled over all of a point's transitions, rigs as clusters.

| point | links | grade | transitions | passing | trials | cart judged | under 95% |
|---|---|---|---|---|---|---|---|
| links1_hobby | 1 | hobby | 2 | 0 | 89 of 120, 74.2% (64.5 to 82.0; deff 1.28) | 61 of 120, 50.8% (41.2 to 60.4) | 0 to 1 46 of 60; 1 to 0 43 of 60 |
| links1_lab | 1 | lab | 2 | 2 | 120 of 120, 100.0% (96.9 to 100.0; deff 1.00) | 120 of 120, 100.0% (96.9 to 100.0) | none |
| links1_mid | 1 | mid | 2 | 2 | 119 of 120, 99.2% (95.4 to 99.9; deff 1.01) | 119 of 120, 99.2% (95.4 to 99.9) | none |
| links2_hobby | 2 | hobby | 12 | 1 | 601 of 720, 83.5% (77.6 to 88.0; deff 3.72) | 528 of 720, 73.3% (64.7 to 80.5) | 00 to 10 42 of 60; 00 to 11 55 of 60; 01 to 00 52 of 60; 01 to 10 47 of 60; 01 to 11 56 of 60; 10 to 00 49 of 60; 10 to 01 51 of 60; 10 to 11 39 of 60; 11 to 00 47 of 60; 11 to 01 52 of 60; 11 to 10 52 of 60 |
| links2_lab | 2 | lab | 12 | 12 | 720 of 720, 100.0% (99.5 to 100.0; deff 1.00) | 720 of 720, 100.0% (99.5 to 100.0) | none |
| links2_mid | 2 | mid | 12 | 12 | 716 of 720, 99.4% (98.6 to 99.8; deff 1.00) | 716 of 720, 99.4% (98.6 to 99.8) | none |

## Chains

Each rig does a random walk of 20 transitions from all-down, each starting from the plant state the last one ended in; a rig's chain stops at its first failure.

| rigs | finished the chain | steps | steps passed | failed steps by target | failed steps by kind |
|---|---|---|---|---|---|
| 60 | 52 | 1115 | 1107, 99.3% (98.6 to 99.6) | 011: 7, 111: 1 | links outside the band: 8 |
