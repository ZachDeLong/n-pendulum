# Stage 6 results

Written by `scripts/stage6.py report` from the trial records under `out/stage6`. Each cell is successes of trials under the links-only rule, then with the cart judged as well (in brackets). "Pooled" is over the transitions that do not end at 011, links-only rule, with its 95% Wilson interval; the last column is the same with the cart judged.

| point | set | 000 to 111 | 101 to 111 | 111 to 000 | 010 to 101 | 110 to 001 | 100 to 010 | 011 to 100 | 000 to 011 | pooled | pooled, cart judged |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | none | 60 of 60 (57) | 60 of 60 (57) | 60 of 60 (60) | 60 of 60 (60) | 60 of 60 (60) | 59 of 60 (59) | 60 of 60 (60) | 59 of 60 (59) | 419 of 420, 99.8% (98.7 to 100.0) | 413 of 420, 98.3% (96.6 to 99.2) |
| base_lasttick | cart speed judged at the last tick | 60 of 60 (45) | 60 of 60 (49) | 60 of 60 (60) | 60 of 60 (59) | 60 of 60 (60) | 59 of 60 (59) | 60 of 60 (60) | 59 of 60 (58) | 419 of 420, 99.8% (98.7 to 100.0) | 392 of 420, 93.3% (90.5 to 95.3) |
| base_seed22 | none | 60 of 60 (58) | 58 of 60 (55) | 60 of 60 (60) | 60 of 60 (60) | 60 of 60 (60) | 60 of 60 (60) | 60 of 60 (60) | 54 of 60 (54) | 418 of 420, 99.5% (98.3 to 99.9) | 413 of 420, 98.3% (96.6 to 99.2) |
| cart1 | cart 1 times the grade's, cart speed judged at the last tick | 60 of 60 (52) | 60 of 60 (52) | 60 of 60 (60) | 60 of 60 (60) | 60 of 60 (59) | 60 of 60 (60) | 60 of 60 (60) | 19 of 60 (18) | 420 of 420, 100.0% (99.1 to 100.0) | 403 of 420, 96.0% (93.6 to 97.5) |
| cart1_plain_hold | cart 1 times the grade's, cart speed judged at the last tick, plain hold | 60 of 60 (21) |  | 60 of 60 (60) |  |  |  |  | 17 of 60 (7) | 120 of 120, 100.0% (96.9 to 100.0) | 81 of 120, 67.5% (58.7 to 75.2) |
| jf_0.3 | joint friction 0.3, link weight 10 | 60 of 60 (49) | 60 of 60 (46) | 60 of 60 (60) |  |  |  |  | 55 of 60 (55) | 180 of 180, 100.0% (97.9 to 100.0) | 155 of 180, 86.1% (80.3 to 90.4) |
| jf_0.5 | joint friction 0.5, link weight 10, cart 1 times the grade's, cart speed judged at the last tick | 52 of 60 (31) | 52 of 60 (27) | 60 of 60 (60) |  |  |  |  |  | 164 of 180, 91.1% (86.0 to 94.5) | 118 of 180, 65.6% (58.4 to 72.1) |
| jf_0.5_cm5 | joint friction 0.5, link weight 10, cart speed judged at the last tick | 51 of 60 (26) | 50 of 60 (28) | 60 of 60 (60) |  |  |  |  | 38 of 60 (38) | 161 of 180, 89.4% (84.1 to 93.1) | 114 of 180, 63.3% (56.1 to 70.0) |
| jf_1 | joint friction 1, link weight 10, cart 1 times the grade's, cart speed judged at the last tick | 14 of 60 (4) | 20 of 60 (10) | 60 of 60 (60) |  |  |  |  |  | 94 of 180, 52.2% (45.0 to 59.4) | 74 of 180, 41.1% (34.2 to 48.4) |
| light | joint friction 0.02, link weight 1, cart 1 times the grade's, cart speed judged at the last tick |  |  |  |  |  |  |  | 58 of 60 (57) |  |  |
| lm_2 | joint friction 0.04, link weight 2, cart 1 times the grade's, cart speed judged at the last tick | 60 of 60 (47) |  |  |  |  |  |  | 58 of 60 (57) | 60 of 60, 100.0% (94.0 to 100.0) | 47 of 60, 78.3% (66.4 to 86.9) |
| lm_5 | joint friction 0.1, link weight 5, cart 1 times the grade's, cart speed judged at the last tick | 59 of 60 (49) |  |  |  |  |  |  | 50 of 60 (49) | 59 of 60, 98.3% (91.1 to 99.7) | 49 of 60, 81.7% (70.1 to 89.4) |
| offset_0.2 | enc_offset_deg=0.2, cart 1 times the grade's, cart speed judged at the last tick | 60 of 60 (52) | 60 of 60 (52) | 59 of 60 (59) |  |  |  |  |  | 179 of 180, 99.4% (96.9 to 99.9) | 163 of 180, 90.6% (85.4 to 94.0) |
| offset_0.5 | enc_offset_deg=0.5 | 60 of 60 (57) | 60 of 60 (56) | 60 of 60 (60) |  |  |  |  | 58 of 60 (58) | 180 of 180, 100.0% (97.9 to 100.0) | 173 of 180, 96.1% (92.2 to 98.1) |
| push_0.025 | push_scale=0.025 | 60 of 60 (60) |  |  |  |  |  |  | 60 of 60 (60) | 60 of 60, 100.0% (94.0 to 100.0) | 60 of 60, 100.0% (94.0 to 100.0) |
| push_0.075 | push_scale=0.075 | 53 of 60 (45) |  |  |  |  |  |  | 36 of 60 (36) | 53 of 60, 88.3% (77.8 to 94.2) | 45 of 60, 75.0% (62.8 to 84.2) |
| push_0.10 | push_scale=0.1, cart 1 times the grade's, cart speed judged at the last tick | 36 of 60 (30) | 34 of 60 (29) | 60 of 60 (60) |  |  |  |  |  | 130 of 180, 72.2% (65.3 to 78.2) | 119 of 180, 66.1% (58.9 to 72.6) |
| push_0.10_cm5 | push_scale=0.1, cart speed judged at the last tick | 32 of 60 (25) | 31 of 60 (26) | 60 of 60 (60) |  |  |  |  | 18 of 60 (17) | 123 of 180, 68.3% (61.2 to 74.7) | 111 of 180, 61.7% (54.4 to 68.5) |
| spread_0.10 | spread=0.1 | 60 of 60 (58) | 60 of 60 (58) | 60 of 60 (60) |  |  |  |  | 56 of 60 (55) | 180 of 180, 100.0% (97.9 to 100.0) | 176 of 180, 97.8% (94.4 to 99.1) |
| spread_0.20 | spread=0.2 | 60 of 60 (55) | 59 of 60 (55) | 60 of 60 (60) |  |  |  |  | 53 of 60 (52) | 179 of 180, 99.4% (96.9 to 99.9) | 170 of 180, 94.4% (90.1 to 97.0) |

## Failures by kind

| point | trials | calibration left the track | not replanned | plant failed (track end or fall) | links outside the band | cart not at rest near the centre only | median cart at end, cm | largest cart excursion in the hold, cm |
|---|---|---|---|---|---|---|---|---|
| base | 480 | 0 | 1 | 0 | 1 | 6 | 1.0 | 12 |
| base_lasttick | 480 | 0 | 1 | 0 | 1 | 28 | 1.0 | 12 |
| base_seed22 | 480 | 0 | 0 | 2 | 6 | 5 | 1.1 | 12 |
| cart1 | 480 | 0 | 0 | 40 | 1 | 18 | 0.5 | 14 |
| cart1_plain_hold | 180 | 0 | 0 | 43 | 0 | 49 | 4.3 | 39 |
| jf_0.3 | 240 | 0 | 1 | 0 | 4 | 25 | 0.8 | 11 |
| jf_0.5 | 180 | 0 | 0 | 1 | 15 | 46 | 0.5 | 11 |
| jf_0.5_cm5 | 240 | 0 | 0 | 0 | 41 | 47 | 0.8 | 15 |
| jf_1 | 180 | 0 | 0 | 23 | 63 | 20 | 0.2 | 12 |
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
