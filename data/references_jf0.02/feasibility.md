# Feasibility of planned transitions

These tables are for the hardware variant with 0.02 times the default joint Coulomb friction (2e-05 N m per joint). Plans keep force within 0.8, top speed within 0.8 and track half-length within 0.7 of each grade's limits. `planned` means consistent with the idealized simulator at nominal parameters over 0.1 s open-loop windows, with no motor lag, delay, noise or parameter spread; it is not evidence that a controller can track the reference. "Not found" comes from a local solver and is not proof that no motion exists; a `need` factor comes from search-grade solves (wide friction smoothing, 0.02 s grid) that were neither polished nor verified, so it is an estimate of an upper bound. Every three-link transition on lab is planned or a hold.

## n = 1, hobby

planned 2, hold 2

| start \ target | 0 | 1 |
|---|---|---|
| 0 | hold | 2.0 s |
| 1 | 1.5 s | hold |

## n = 1, mid

planned 2, hold 2

| start \ target | 0 | 1 |
|---|---|---|
| 0 | hold | 1.5 s |
| 1 | 1.5 s | hold |

## n = 1, lab

planned 2, hold 2

| start \ target | 0 | 1 |
|---|---|---|
| 0 | hold | 1.5 s |
| 1 | 1.5 s | hold |

## n = 2, hobby

planned 12, hold 4

| start \ target | 00 | 01 | 10 | 11 |
|---|---|---|---|---|
| 00 | hold | 2.0 s | 3.0 s | 2.5 s |
| 01 | 2.0 s | hold | 2.0 s | 2.5 s |
| 10 | 2.0 s | 2.0 s | hold | 2.5 s |
| 11 | 2.5 s | 2.0 s | 2.5 s | hold |

## n = 2, mid

planned 12, hold 4

| start \ target | 00 | 01 | 10 | 11 |
|---|---|---|---|---|
| 00 | hold | 2.0 s | 2.5 s | 2.0 s |
| 01 | 2.0 s | hold | 2.0 s | 2.0 s |
| 10 | 2.0 s | 2.0 s | hold | 2.0 s |
| 11 | 2.0 s | 2.0 s | 2.0 s | hold |

## n = 2, lab

planned 12, hold 4

| start \ target | 00 | 01 | 10 | 11 |
|---|---|---|---|---|
| 00 | hold | 2.0 s | 2.0 s | 2.0 s |
| 01 | 2.0 s | hold | 2.0 s | 2.0 s |
| 10 | 2.0 s | 2.0 s | hold | 2.0 s |
| 11 | 2.0 s | 2.0 s | 2.0 s | hold |

## n = 3, hobby

planned 56, hold 8

| start \ target | 000 | 001 | 010 | 011 | 100 | 101 | 110 | 111 |
|---|---|---|---|---|---|---|---|---|
| 000 | hold | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 3.0 s | 3.0 s |
| 001 | 2.5 s | hold | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 3.0 s | 4.0 s |
| 010 | 2.5 s | 2.5 s | hold | 2.5 s | 2.5 s | 2.5 s | 3.0 s | 2.5 s |
| 011 | 2.5 s | 2.5 s | 2.5 s | hold | 2.5 s | 2.5 s | 2.5 s | 2.5 s |
| 100 | 2.5 s | 2.5 s | 2.5 s | 2.5 s | hold | 2.5 s | 3.0 s | 4.0 s |
| 101 | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 2.5 s | hold | 3.0 s | 3.0 s |
| 110 | 3.0 s | 2.5 s | 2.5 s | 2.5 s | 4.0 s | 2.5 s | hold | 5.0 s |
| 111 | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 3.0 s | 3.0 s | 3.0 s | hold |

## n = 3, mid

planned 56, hold 8

| start \ target | 000 | 001 | 010 | 011 | 100 | 101 | 110 | 111 |
|---|---|---|---|---|---|---|---|---|
| 000 | hold | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 2.5 s |
| 001 | 2.5 s | hold | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 2.5 s |
| 010 | 2.5 s | 2.5 s | hold | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 2.5 s |
| 011 | 2.5 s | 2.5 s | 2.5 s | hold | 2.5 s | 2.5 s | 2.5 s | 2.5 s |
| 100 | 2.5 s | 2.5 s | 2.5 s | 2.5 s | hold | 2.5 s | 2.5 s | 2.5 s |
| 101 | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 2.5 s | hold | 2.5 s | 2.5 s |
| 110 | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 2.5 s | hold | 3.0 s |
| 111 | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 2.5 s | hold |

## n = 3, lab

planned 56, hold 8

| start \ target | 000 | 001 | 010 | 011 | 100 | 101 | 110 | 111 |
|---|---|---|---|---|---|---|---|---|
| 000 | hold | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 2.5 s |
| 001 | 2.5 s | hold | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 2.5 s |
| 010 | 2.5 s | 2.5 s | hold | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 2.5 s |
| 011 | 2.5 s | 2.5 s | 2.5 s | hold | 2.5 s | 2.5 s | 2.5 s | 2.5 s |
| 100 | 2.5 s | 2.5 s | 2.5 s | 2.5 s | hold | 2.5 s | 2.5 s | 2.5 s |
| 101 | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 2.5 s | hold | 2.5 s | 2.5 s |
| 110 | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 2.5 s | hold | 2.5 s |
| 111 | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 2.5 s | 2.5 s | hold |
