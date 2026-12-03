# Real data: methanol synthesis (Slotboom et al., Chem. Eng. J. 2020), 94 plug-flow runs

Typical miss on runs the model has NOT seen, in mol-% of the outlet (methanol / CO). Random halves: mean of 5 splits. Cold to hot: fitted on the 35 runs below 225 C, scored on the 59 hotter ones.

| What the model is told about the heats | random halves: methanol | CO | R2 methanol / CO | cold -> hot: methanol | CO | R2 methanol / CO |
|---|---|---|---|---|---|---|
| told the published heats (methanol -59, shift +40 kJ/mol) | 0.37 | 0.23 | 0.74 / 0.93 | 0.43 | 0.21 | 0.67 / 0.89 |
| told 'hardly any heat' (0 kJ/mol) | 0.53 | 0.56 | 0.45 / 0.57 | 0.78 | 0.80 | -0.10 / -0.54 |
| told the wrong directions (+59 and -40 kJ/mol) | 0.62 | 0.90 | 0.24 / -0.10 | 1.11 | 1.26 | -1.22 / -2.84 |
| not told that the reactions run both ways | 0.58 | 0.64 | 0.33 / 0.44 | 0.93 | 1.97 | -0.58 / -8.35 |
