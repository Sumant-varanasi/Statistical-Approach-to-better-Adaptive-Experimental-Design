# Checks against real data

Everything else in this repository is tested on the twin's own virtual reactor. This folder holds
the checks against measurements other people published. What came out is written up in section
3.18 of the [technical README](../docs/technical-readme.md); this page says what is here and how to run it.

## The catalogue

`public_datasets.xlsx` lists 36 public data sets (fixed-bed catalysis, kinetics and ageing,
reaction optimisation in flow and batch chemistry): the reaction, what the table holds, how well it
fits the twin, where to get it, its licence, how to cite it, and how far the entry was verified.
A second sheet gives the results so far, a third the well-known sources that turned out to be the
wrong kind of data. Rebuild it with `python validation/make_dataset_sheet.py`.

## The data is not stored here

```bash
python validation/fetch_data.py        # four small downloads into validation/data/ (git-ignored)
```

| File | From | Terms | Cite |
|---|---|---|---|
| `ocm_nguyen/ocm_hte.csv` | CADS, Hokkaido University | free; not for redistribution | Nguyen et al., ACS Catal. 2020, 10, 921–932 |
| `ocm_ohyama/ocm_namnw.csv` | CADS, Hokkaido University | free; not for redistribution | Ohyama, Nishimura, Takahashi, ChemCatChem 2019, 11, 4307–4313 |
| `methanol_slotboom/Data_Methanol_Kinetics.csv` | Mendeley Data | CC BY 4.0 | Slotboom et al., Chem. Eng. J. 389 (2020) 124181 |
| `methanol_kaps/DataInfo.csv` | Edmond, Max Planck Society | CC BY 4.0 | Kaps, Kortuz, Stefanova Wolff, Seidel-Morgenstern, doi 10.17617/3.ANXNFF |

## The checks

| Script | Question | Time |
|---|---|---|
| `ocm_replay.py --fit` | Do four simple reactions describe a real catalyst's 216 runs? | 1 min |
| `ocm_replay.py` | Would the advisor have found the best conditions of a real reactor sooner than plain Bayesian optimisation, the one-factor-at-a-time routine or random choice? | about 30 min on 12 cores |
| `methanol_equilibrium.py` | Does knowing the heat of reaction help on a real reactor? | 3 min |
| `methanol_replay.py` | The advisor replayed on the same methanol runs: 5 first runs at low pressure, then 10 chosen | about 10 min on 10 cores |
| `ageing_kaps.py` | Does the twin's ageing law describe a real catalyst? (first law: no; with the order of the ageing fitted: yes) | seconds |
| `ocm_replay.py --methods advisor,advisor_v6,advisor_v7,physics_only,gp_ei,ofat,random` | Which version of the advisor is steadiest on real data? | about 1 h on 16 cores |
| `demo_feedback_loop.py` (`--pause` for a live demo, `--plot file.png` for a figure of the campaign) | The feedback loop run by run on one catalyst: 5 runs in, advice, the measured yield back, next advice; next to a rule-of-thumb routine | about 2 min |
| `../showcase.py` | All of it from one menu for a meeting: the web page, the fit on real data, the live loop, the stored results as one page | see README 4.4 |
| `ocm_replay.py --methods ...,rules,advisor_frozen,advisor_log` and `methanol_replay.py` | The advisor against a rule of thumb; the same advisor with its feedback switched off; how its model improves run by run | 30 and 10 min |
| `make_tested_data_sheet.py` | Writes the rows that were used into one workbook, `validation/data/tested_datasets.xlsx` (not in git) | seconds |
| `make_figures.py` | Draws `figures/validation_*.png` from the results | seconds |

Each script writes `validation/results/<name>/summary.md` and `summary.json`. Each one sets the
operating box of `smart/systems.py` (pressure, flows, temperature range, reference temperature) to
the rig of its data set before the advisor is imported; nothing in `smart/` is changed.

## What to keep in mind

- **The replay is a lookup, not a reactor.** A method can only be given conditions that were
  really measured; its proposal is moved to the nearest one not used yet. All methods are treated
  the same way and obey the same rule (the furnace moves one temperature level per run).
- **Oxygen was not measured** in the methane-coupling data. It is worked out from the products with
  the stoichiometry of the model, so the model is never contradicted on oxygen.
- **Thirty campaigns on ten similar catalysts of one study** is a first check, not a benchmark.
- **The ageing check failed at first**: the real catalyst ages fast at first and then slowly, which
  the twin's first law (the same share lost every day) cannot follow. The twin now also fits the
  order of the ageing; the check scores the twin's own function and its rule for choosing it.
- Ideal-gas partial pressures are used at 20–50 bar in the methanol check, as everywhere in the twin.
