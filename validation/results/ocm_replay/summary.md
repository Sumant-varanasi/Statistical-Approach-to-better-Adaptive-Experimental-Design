# Replay on real data: oxidative coupling of methane (Nguyen et al., ACS Catal. 2020)

10 catalysts x 3 starting points, 20 runs per campaign (5 first runs + 15 chosen), out of 216 measured conditions per catalyst. Score: best C2 yield found, as % of the best of the 216.

| Method | campaigns | after 10 runs | after 15 runs | after 20 runs | reached 95 % of the best | runs needed for that | found the very best |
|---|---|---|---|---|---|---|---|
| the advisor (physics + Gaussian-process correction, v5) | 30 | 83.0 % | 90.7 % | 93.7 +- 7.9 % | 17 of 30 (57 %) | 12.0 | 10 |
| the advisor, v6 committee | 30 | 82.2 % | 91.2 % | 94.9 +- 6.5 % | 19 of 30 (63 %) | 12.6 | 12 |
| the advisor, v7 committee (network taken as given) | 30 | 86.7 % | 91.5 % | 96.0 +- 6.3 % | 22 of 30 (73 %) | 12.0 | 16 |
| the physics model alone (no correction) | 30 | 84.4 % | 89.7 % | 93.4 +- 8.3 % | 15 of 30 (50 %) | 11.7 | 9 |
| the advisor with the feedback switched off after the 5 first runs | 30 | 78.5 % | 79.2 % | 79.5 +- 13.0 % | 4 of 30 (13 %) | 9.8 | 3 |
| the advisor (v5), with its learning written down | 30 | 83.0 % | 90.7 % | 93.7 +- 7.9 % | 17 of 30 (57 %) | 12.0 | 10 |
| rules of thumb for this chemistry (a fixed script) | 30 | 78.7 % | 84.7 % | 89.5 +- 8.0 % | 9 of 30 (30 %) | 14.3 | 5 |
| Bayesian optimisation without chemistry (Gaussian process + EI) | 30 | 78.1 % | 83.4 % | 88.0 +- 9.0 % | 8 of 30 (27 %) | 16.9 | 5 |
| one factor at a time (the classical lab routine) | 30 | 81.6 % | 84.8 % | 87.6 +- 4.9 % | 2 of 30 (7 %) | 19.5 | 0 |
| random choice | 300 | 77.6 % | 84.1 % | 86.5 +- 8.5 % | 51 of 300 (17 %) | 11.2 | 16 |
