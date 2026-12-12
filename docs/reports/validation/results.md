# Validation plant results

Written by `scripts/score_validation.py report` from the trial records under `out/validation`. Each cell is successes of trials under the links-only rule, then with the cart judged as well (in brackets). "Pooled" is over the transitions that do not end at 011, links-only rule, with its 95% Wilson interval.

| level | 000 to 111 | 101 to 111 | 111 to 000 | 000 to 011 | pooled |
|---|---|---|---|---|---|
| actuator | 60 of 60 (57) | 48 of 60 (45) | 60 of 60 (60) | 41 of 60 (41) | 168 of 180, 93.3% (88.7 to 96.1) |
| all | 0 of 60 (0) | 0 of 60 (0) | 43 of 60 (43) | 9 of 60 (9) | 43 of 180, 23.9% (18.2 to 30.6) |
| all_nominal | 0 of 60 (0) | 0 of 60 (0) | 24 of 60 (24) | 1 of 60 (1) | 24 of 180, 13.3% (9.1 to 19.1) |
| backlash | 60 of 60 (58) | 45 of 60 (43) | 60 of 60 (60) | 26 of 60 (23) | 165 of 180, 91.7% (86.7 to 94.9) |
| belt | 0 of 60 (0) | 0 of 60 (0) | 36 of 60 (36) | 12 of 60 (12) | 36 of 180, 20.0% (14.8 to 26.4) |
| belt_80 | 3 of 4 (3) | 0 of 4 (0) |  | 2 of 4 (1) | 3 of 8, 37.5% (13.7 to 69.4) |
| encoder | 59 of 60 (58) | 44 of 60 (43) | 60 of 60 (60) | 37 of 60 (37) | 163 of 180, 90.6% (85.4 to 94.0) |
| flex | 60 of 60 (57) | 59 of 60 (56) | 60 of 60 (60) | 56 of 60 (56) | 179 of 180, 99.4% (96.9 to 99.9) |
| parity | 60 of 60 (57) | 59 of 60 (56) | 60 of 60 (60) | 57 of 60 (57) | 179 of 180, 99.4% (96.9 to 99.9) |
| severe | 0 of 20 (0) | 0 of 20 (0) | 0 of 20 (0) | 0 of 20 (0) | 0 of 60, 0.0% (-0.0 to 6.0) |
| stiction | 58 of 60 (53) | 59 of 60 (55) | 60 of 60 (60) | 53 of 60 (53) | 177 of 180, 98.3% (95.2 to 99.4) |

## Failures by kind, and what the successes look like

| level | trials | calibration left the track | not replanned | plant failed (track end) | links outside the band | cart not at rest near the centre only | median hold error, degrees | median cart excursion in the hold, cm | median leftover mismatch of the fit |
|---|---|---|---|---|---|---|---|---|---|
| actuator | 240 | 0 | 0 | 28 | 3 | 6 | 1.90 | 4.1 | 0.385 |
| all | 240 | 0 | 0 | 186 | 2 | 0 | 0.51 | 7.2 | 1.621 |
| all_nominal | 240 | 0 | 0 | 215 | 0 | 0 | 0.48 | 7.7 |  |
| backlash | 240 | 0 | 0 | 44 | 5 | 7 | 1.73 | 5.0 | 0.592 |
| belt | 240 | 0 | 0 | 190 | 2 | 0 | 0.35 | 3.8 | 0.609 |
| belt_80 | 12 | 0 | 0 | 7 | 0 | 1 | 3.14 | 6.9 | 0.634 |
| encoder | 240 | 0 | 0 | 34 | 6 | 2 | 1.84 | 6.0 | 0.045 |
| flex | 240 | 0 | 1 | 0 | 4 | 6 | 1.95 | 3.2 | 0.009 |
| parity | 240 | 0 | 0 | 0 | 4 | 6 | 2.05 | 3.1 | 0.012 |
| severe | 80 | 0 | 3 | 77 | 0 | 0 |  |  | 12.980 |
| stiction | 240 | 0 | 1 | 0 | 9 | 9 | 2.32 | 3.5 | 0.012 |
