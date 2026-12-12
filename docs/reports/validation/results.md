# Validation plant results

Written by `scripts/score_validation.py report` from the trial records under `out/validation`. Each cell is successes of trials under the links-only rule, then with the cart judged as well (in brackets). "Pooled" is over the transitions that do not end at 011, links-only rule, with its 95% Wilson interval.

| level | 000 to 111 | 101 to 111 | 111 to 000 | 000 to 011 | pooled |
|---|---|---|---|---|---|
| act_cogging |  | 27 of 30 (26) |  | 25 of 30 (25) | 27 of 30, 90.0% (74.4 to 96.5) |
| act_deadband |  | 29 of 30 (28) |  | 29 of 30 (29) | 29 of 30, 96.7% (83.3 to 99.4) |
| act_gain |  | 29 of 30 (28) |  | 29 of 30 (29) | 29 of 30, 96.7% (83.3 to 99.4) |
| act_ripple |  | 28 of 30 (27) |  | 24 of 30 (24) | 28 of 30, 93.3% (78.7 to 98.2) |
| actuator | 60 of 60 (57) | 48 of 60 (45) | 60 of 60 (60) | 41 of 60 (41) | 168 of 180, 93.3% (88.7 to 96.1) |
| all | 0 of 60 (0) | 0 of 60 (0) | 43 of 60 (43) | 9 of 60 (9) | 43 of 180, 23.9% (18.2 to 30.6) |
| all_120 | 29 of 30 (26) | 20 of 30 (18) |  | 12 of 30 (4) | 49 of 60, 81.7% (70.1 to 89.4) |
| all_80 | 30 of 30 (26) | 13 of 30 (12) |  | 4 of 30 (0) | 43 of 60, 71.7% (59.2 to 81.5) |
| all_nominal | 0 of 60 (0) | 0 of 60 (0) | 24 of 60 (24) | 1 of 60 (1) | 24 of 180, 13.3% (9.1 to 19.1) |
| backlash | 60 of 60 (58) | 45 of 60 (43) | 60 of 60 (60) | 26 of 60 (23) | 165 of 180, 91.7% (86.7 to 94.9) |
| belt | 0 of 60 (0) | 0 of 60 (0) | 36 of 60 (36) | 12 of 60 (12) | 36 of 180, 20.0% (14.8 to 26.4) |
| belt_120 | 29 of 30 (27) | 29 of 30 (28) |  | 29 of 30 (29) | 58 of 60, 96.7% (88.6 to 99.1) |
| belt_200 | 29 of 30 (28) | 29 of 30 (28) |  | 28 of 30 (28) | 58 of 60, 96.7% (88.6 to 99.1) |
| belt_50 | 0 of 30 (0) | 0 of 30 (0) |  | 18 of 30 (18) | 0 of 60, 0.0% (-0.0 to 6.0) |
| belt_80 | 27 of 30 (25) | 15 of 30 (15) |  | 20 of 30 (10) | 42 of 60, 70.0% (57.5 to 80.1) |
| encoder | 59 of 60 (58) | 44 of 60 (43) | 60 of 60 (60) | 37 of 60 (37) | 163 of 180, 90.6% (85.4 to 94.0) |
| flex | 60 of 60 (57) | 59 of 60 (56) | 60 of 60 (60) | 56 of 60 (56) | 179 of 180, 99.4% (96.9 to 99.9) |
| lp_all_120 | 29 of 30 (25) | 18 of 30 (17) |  | 11 of 30 (2) | 47 of 60, 78.3% (66.4 to 86.9) |
| lp_all_80 | 30 of 30 (27) | 19 of 30 (18) |  | 2 of 30 (0) | 49 of 60, 81.7% (70.1 to 89.4) |
| lp_belt_50 | 0 of 30 (0) | 0 of 30 (0) |  | 28 of 30 (28) | 0 of 60, 0.0% (-0.0 to 6.0) |
| lp_belt_80 | 29 of 30 (27) | 27 of 30 (26) |  | 25 of 30 (8) | 56 of 60, 93.3% (84.1 to 97.4) |
| lp_parity | 29 of 30 (27) | 29 of 30 (28) |  | 28 of 30 (28) | 58 of 60, 96.7% (88.6 to 99.1) |
| oracle_belt_35 | 0 of 30 (0) | 0 of 30 (0) |  |  | 0 of 60, 0.0% (-0.0 to 6.0) |
| oracle_belt_80 | 29 of 30 (27) | 29 of 30 (28) |  |  | 58 of 60, 96.7% (88.6 to 99.1) |
| oracle_encoder |  | 29 of 30 (28) |  | 18 of 30 (18) | 29 of 30, 96.7% (83.3 to 99.4) |
| parity | 60 of 60 (57) | 59 of 60 (56) | 60 of 60 (60) | 57 of 60 (57) | 179 of 180, 99.4% (96.9 to 99.9) |
| severe | 0 of 20 (0) | 0 of 20 (0) | 0 of 20 (0) | 0 of 20 (0) | 0 of 60, 0.0% (-0.0 to 6.0) |
| stiction | 58 of 60 (53) | 59 of 60 (55) | 60 of 60 (60) | 53 of 60 (53) | 177 of 180, 98.3% (95.2 to 99.4) |

## Failures by kind, and what the successes look like

| level | trials | calibration left the track | not replanned | plant failed (track end) | links outside the band | cart not at rest near the centre only | median hold error, degrees | median cart excursion in the hold, cm | median leftover mismatch of the fit |
|---|---|---|---|---|---|---|---|---|---|
| act_cogging | 60 | 0 | 0 | 6 | 2 | 1 | 2.82 | 5.7 | 0.151 |
| act_deadband | 60 | 0 | 0 | 0 | 2 | 1 | 2.82 | 4.6 | 0.010 |
| act_gain | 60 | 0 | 0 | 0 | 2 | 1 | 2.84 | 4.5 | 0.009 |
| act_ripple | 60 | 0 | 1 | 3 | 4 | 1 | 2.66 | 4.8 | 0.114 |
| actuator | 240 | 0 | 0 | 28 | 3 | 6 | 1.90 | 4.1 | 0.385 |
| all | 240 | 0 | 0 | 186 | 2 | 0 | 0.51 | 7.2 | 1.621 |
| all_120 | 90 | 0 | 0 | 22 | 7 | 13 | 2.38 | 8.0 | 0.468 |
| all_80 | 90 | 0 | 0 | 33 | 10 | 9 | 3.11 | 8.1 | 1.876 |
| all_nominal | 240 | 0 | 0 | 215 | 0 | 0 | 0.48 | 7.7 |  |
| backlash | 240 | 0 | 0 | 44 | 5 | 7 | 1.73 | 5.0 | 0.592 |
| belt | 240 | 0 | 0 | 190 | 2 | 0 | 0.35 | 3.8 | 0.609 |
| belt_120 | 90 | 0 | 0 | 0 | 3 | 3 | 2.35 | 4.4 | 0.015 |
| belt_200 | 90 | 0 | 0 | 0 | 4 | 2 | 2.43 | 3.8 | 0.012 |
| belt_50 | 90 | 0 | 0 | 20 | 52 | 0 | 3.54 | 5.5 | 0.322 |
| belt_80 | 90 | 0 | 0 | 24 | 4 | 12 | 2.40 | 5.8 | 0.382 |
| encoder | 240 | 0 | 0 | 34 | 6 | 2 | 1.84 | 6.0 | 0.045 |
| flex | 240 | 0 | 1 | 0 | 4 | 6 | 1.95 | 3.2 | 0.009 |
| lp_all_120 | 90 | 0 | 1 | 24 | 7 | 14 | 2.53 | 7.5 | 0.498 |
| lp_all_80 | 90 | 0 | 0 | 26 | 13 | 6 | 2.39 | 7.6 | 0.615 |
| lp_belt_50 | 90 | 0 | 0 | 2 | 60 | 0 | 3.40 | 4.1 | 0.022 |
| lp_belt_80 | 90 | 0 | 0 | 3 | 6 | 20 | 2.32 | 4.8 | 0.072 |
| lp_parity | 90 | 0 | 0 | 0 | 4 | 3 | 2.48 | 3.8 | 0.006 |
| oracle_belt_35 | 60 | 0 | 0 | 60 | 0 | 0 |  |  |  |
| oracle_belt_80 | 60 | 0 | 0 | 0 | 2 | 3 | 2.15 | 4.1 |  |
| oracle_encoder | 60 | 0 | 1 | 9 | 3 | 1 | 2.80 | 16.7 |  |
| parity | 240 | 0 | 0 | 0 | 4 | 6 | 2.05 | 3.1 | 0.012 |
| severe | 80 | 0 | 3 | 77 | 0 | 0 |  |  | 12.980 |
| stiction | 240 | 0 | 1 | 0 | 9 | 9 | 2.32 | 3.5 | 0.012 |
