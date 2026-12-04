# Replay on real data: methanol synthesis (Slotboom et al., Chem. Eng. J. 2020)

10 starting sets of 5 low-pressure runs, 15 runs per campaign, out of 83 measured runs. Score: best methanol yield found, as % of the best of the 83 (28.3 %).

| Method | campaigns | after 10 runs | after 15 runs | reached 90 % of the best | found the very best |
|---|---|---|---|---|---|
| the advisor (told the published heats) | 10 | 90.2 % | 97.4 +- 5.4 % | 9 of 10 (median at run 9) | 7 |
| the advisor, not told the reactions run both ways | 10 | 83.4 % | 88.7 +- 10.7 % | 5 of 10 (median at run 12) | 1 |
| the advisor with the feedback switched off after the 5 first runs | 10 | 87.6 % | 91.8 +- 8.2 % | 6 of 10 (median at run 8) | 3 |
| the advisor, with its learning written down | 10 | 90.2 % | 97.4 +- 5.4 % | 9 of 10 (median at run 9) | 7 |
| rules of thumb for this chemistry (a fixed script) | 10 | 42.1 % | 65.0 +- 8.6 % | 0 of 10 | 0 |
| Bayesian optimisation without chemistry (Gaussian process + EI) | 10 | 72.7 % | 88.8 +- 12.2 % | 6 of 10 (median at run 11) | 3 |
| random choice | 200 | 71.4 % | 82.0 +- 13.4 % | 67 of 200 (median at run 10) | 26 |
