# Stage 6 results

Written by `scripts/stage6.py report` from the trial records under `out/stage6`. Each cell is successes of trials under the links-only rule, then with the cart judged as well (in brackets). "Pooled" is over the transitions that do not end at 011, links-only rule, with its 95% Wilson interval; the last column is the same with the cart judged.

| point | set | 000 to 111 | 101 to 111 | 111 to 000 | 010 to 101 | 110 to 001 | 100 to 010 | 011 to 100 | 000 to 011 | pooled | pooled, cart judged |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | none | 60 of 60 (52) | 60 of 60 (52) | 60 of 60 (60) | 60 of 60 (60) | 60 of 60 (59) | 60 of 60 (60) | 60 of 60 (60) | 19 of 60 (18) | 420 of 420, 100.0% (99.1 to 100.0) | 403 of 420, 96.0% (93.6 to 97.5) |

## Failures by kind

| point | trials | calibration left the track | not replanned | plant failed (track end or fall) | links outside the band | cart not at rest near the centre only | median cart at end, cm | largest cart excursion in the hold, cm |
|---|---|---|---|---|---|---|---|---|
| base | 480 | 0 | 0 | 40 | 1 | 18 | 0.5 | 14 |
