# How the twin turns inputs into answers: mechanisms, physics and neural networks

This note answers the questions raised for the next meeting:

1. [The workflow](#1-the-workflow-from-what-you-type-to-every-part-of-the-model): how each input reaches each part of the model
2. [Where the physics is](#2-where-the-physics-is)
3. [The starting situation](#3-the-starting-situation-we-have-data-we-do-not-know-the-mechanism): we have data, we do not know the mechanism
4. [Complex reactions with intermediate steps](#4-writing-complex-reactions-with-intermediate-steps): the mechanism builder (dropdown of mechanisms, as many reactions as needed)
5. [The possible mechanisms in our fixed-bed flow reactor](#5-the-possible-mechanisms-in-our-fixed-bed-flow-reactor)
6. [Teaching a neural network a new reaction](#6-teaching-a-neural-network-a-new-reaction-no-data-yet) when there are no data for it yet
7. [Small networks in layers vs one big network](#7-small-networks-in-layers-vs-one-large-standalone-network), and why
8. [What a chemist can do with it](#8-what-a-chemist-can-do-with-it-a-10-minute-demo): a 10-minute demo
9. [Limits and next steps](#9-limits-and-next-steps)

All kinetic numbers in the twin are placeholders until they are fitted to real data.

---

## 1. The workflow: from what you type to every part of the model

### 1.1 What goes in

| Input | Who gives it | Where it is used |
|---|---|---|
| Set points: pressure (bar), flow of MFC A and MFC B, inert flow (mL/min), temperature (°C) | operator, per run | inlet molar flows, partial pressures, rate constants |
| Catalyst mass (g) and BET area (m²/g) | operator, per catalyst batch | length of the bed, as catalyst *surface* (m²) |
| GC reading of every gas, with the inert as internal standard | the GC, per run | the data every fit is judged against |
| The reactions, each with a mechanism type from the dropdown | chemist | the rate laws |
| Which gas each MFC feeds, which product is wanted, which gases the GC cannot see | chemist | inlet, profit/selectivity, which numbers are compared |
| Formulas (optional, e.g. `A=C2H4, H2=H2`) | chemist | element-balance check of every reaction |
| Prices, step limits, specs | operator | only the advisor (choosing runs for profit) |

### 1.2 What happens to each input

```mermaid
flowchart LR
  K["Set points<br/>P, flows, T"] --> F["Inlet molar flows<br/>(MFCs at standard conditions)"]
  F --> PP["Partial pressures<br/>P_i = P · F_i / F_total"]
  M["Reactions +<br/>mechanism type"] --> RL["Rate law per reaction<br/>(power law, LH, ER, MvK,<br/>elementary steps)"]
  T["Temperature"] --> KT["Rate constants (Arrhenius)<br/>adsorption & equilibrium<br/>constants (van 't Hoff)"]
  PP --> RL
  KT --> RL
  RL --> COV["Surface coverages θ<br/>(only for elementary steps;<br/>solved at every point)"]
  COV --> RL
  RL --> BED["Plug-flow bed over the<br/>catalyst surface a_s·W"]
  W["Catalyst g × m²/g"] --> BED
  BED --> OUT["Outlet molar flows"]
  OUT --> GC["Predicted GC<br/>mole fractions"]
  GCm["Measured GC"] --> FIT["Fit: kinetic numbers<br/>(least squares + priors)"]
  GC --> FIT
  FIT --> RANK["Rank mechanisms (BIC)"]
  FIT --> AN["Rate analysis: orders,<br/>Ea, rate-controlling step"]
  RANK --> NEXT["Next run that best<br/>separates mechanisms"]
  FIT --> ADV["Advisor: profit model +<br/>committee correction + planner"]
```

Step by step, for one run:

- **Flows.** The MFCs deliver standard mL/min, turned into mol/s at 0 °C and 1 atm. MFC A feeds the species named "feed A", MFC B the "feed B" (or nothing), the third MFC the inert I.
- **Partial pressures.** At every point of the bed, each gas's partial pressure is the total pressure times its share of the total molar flow. Inert dilutes everything, which is why the inert flow is a real knob.
- **Rate constants.** Temperature sets every rate constant through Arrhenius, every adsorption constant through van 't Hoff (with a typical adsorption heat), and every equilibrium constant through the reaction enthalpy and entropy (given by the chemist, or fitted).
- **Rate laws.** Each reaction's rate comes from its mechanism type (section 5). Gases that adsorb compete for the same sites, so one gas can slow another's reaction.
- **Surface (elementary steps only).** If the mechanism is written as steps with `*` sites, the coverages of every adsorbed species are solved at every point of the bed. The surface turns over far faster than the gas moves through the bed, so each adsorbed species is made as fast as it is used, and the sites add up to one (the pseudo-steady-state assumption of microkinetic models).
- **Bed.** The molar flows are integrated along the catalyst surface, 0 to a_s × W (plug flow, isothermal, no pressure drop). Using surface instead of mass means the kinetics belong to the catalyst material: a fit made with 1 g at 100 m²/g holds for 0.5 g at 200 m²/g.
- **GC.** The outlet flows become mole fractions of the gases the GC sees, renormalised, as the GC reports them. The inert is the internal standard.
- **Fit.** The unknown kinetic numbers are chosen so the predicted GC matches every measured GC number. Each number is weighted by the GC's error (2 % + 0.2 mol-%, including an allowance for model error). Wide priors stop the fit wandering where the data say nothing. The uncertainty comes from the curvature of the fit.
- **Judgement.** Every mechanism is scored on two numbers:
  - **typical miss** in units of the GC's own noise (1 % + 0.05 mol-%). A right mechanism misses by about 0.5–1.
  - **BIC**, the miss plus a penalty per fitted number, so an extra reaction must earn its place. A BIC difference above 10 is very strong evidence against a mechanism; below 6, the data cannot tell the two apart.
- **Advisor (separate, for running a campaign).** The fitted physics predicts profit over the whole box. A committee (GP, small networks, the physics as it is) learns what the physics still misses. The planner picks the next run, looking a few runs ahead within the step limits.

Code: `smart/mechanisms.py` (builder), `smart/systems.py` and `smart/kinetics.py` (the advisor's physics and fit), `smart/discovery.py` (reaction finder), `smart/committee.py` (networks), `smart/advisor.py` (planner).

## 2. Where the physics is

Everything below is built in, not learned. That is why a mechanism fits 30 runs to the GC noise while a network alone misses by tens of times the noise (section 6).

| Law | What it guarantees | Where |
|---|---|---|
| Mole balances over the bed, with stoichiometry | nothing is created or lost; every species changes in fixed ratios | `Mechanism.simulate`, `systems.py` |
| Element balance (with formulas) | every reaction balances C, H, O, … (typos caught before fitting) | `Mechanism._check_elements` |
| Site balance | every step keeps the number of catalyst sites; coverages add up to 1 | `Step._check`, `Mechanism.coverages` |
| Arrhenius | rates rise with temperature in the right way; the fit learns k and Ea, not a curve | every rate constant |
| van 't Hoff for adsorption | gases stick less at high temperature | Langmuir–Hinshelwood / Eley–Rideal constants |
| Thermodynamic equilibrium | a reversible reaction cannot pass equilibrium; K from ΔH and ΔS | reversible reactions, `<=>` |
| Langmuir site competition | gases crowd each other off the surface; product inhibition; rate maxima | the denominator of LH / ER rate laws, or the solved coverages |
| Ideal gas, isothermal, isobaric plug flow | partial pressures, residence time on the catalyst | `simulate` |
| Kinetics per m² of catalyst | results transfer between loadings and batches | the bed coordinate |
| GC as an internal-standard measurement, with its known noise | the model is compared with what the GC really reports | `load_log`, `fit` |

The physics also shapes the networks (section 7): the networks either get the physics prediction as an input, or learn only the physics' error.

## 3. The starting situation: we have data, we do not know the mechanism

This was the initial plan, and it is what the tools are built for:

1. **Collect a kinetic study**: 20–30 runs spread over the window of interest, with the GC. (The example files are exactly that.)
2. **Let the data propose reactions** (*Reaction finder*, `smart/discovery.py`). It searches networks of the species the GC sees, fits each one, and ranks them. It answers "which reactions?".
3. **Let the chemist propose mechanisms** (*Mechanism builder*, this work). Write the candidates you believe, with their rate laws and intermediate steps, and rank them on the same data. It answers "how do they happen on the catalyst?".
4. **Look at the verdicts.**
   - If one mechanism fits within the GC noise and the rest are clearly worse, it is supported.
   - If two cannot be told apart, the data cannot decide between them yet.
   - If none fits within the noise, something is missing: a reaction, an intermediate, or a non-kinetic effect (section 5.3).
5. **Run the experiment that decides.** The builder suggests the set point where the best mechanisms disagree most, counting the GC noise and each fit's uncertainty. Run it, add it to the log, rank again.
6. **Use the winner.** Its rate analysis (orders, activation energies, rate-controlling step) is what goes into a paper or a scale-up discussion. Its kinetics feed the advisor for optimisation.

On the worked example (`examples/mechanisms/consecutive_noisy.csv`, 30 runs, made from a mechanism through a gas-phase intermediate X), the true mechanism ranks first and misses by 0.76× the GC noise. The other three are rejected by BIC differences in the thousands (a difference above 10 already counts as very strong evidence): Eley–Rideal by ~6100, the version without the intermediate by ~13600, the same steps with power-law rates by ~22700. The suggested next run separates the two best by 4.5× the GC noise.

On the elementary-step example (`microkinetic_noisy.csv`), the mechanism written as its four surface steps fits within the GC noise (0.71×) and recovers the true equilibrium constants and surface-reaction kinetics within a few percent (K₁ 1.99 vs 2, K₂ 0.51 vs 0.5, Ea of the surface reaction 88.6 vs 90 kJ/mol). The usual shortcut, one Langmuir–Hinshelwood rate law, comes close (1.35×) but not within the noise, because the product's desorption is not quite at equilibrium (Q/K ≈ 0.86).

## 4. Writing complex reactions with intermediate steps

The *Mechanism builder* section of the web page (`python reactor_ui.py`):

- **As many reactions as you need.**
  - *+ Add a reaction* adds a row. Each row has: what reacts, the direction (→ one way, ⇌ both ways), what is made, and the **mechanism type from a dropdown**.
  - Rows can be moved up and removed.
- **Any species names.** A, B, H2, CO, X, AH, … The GC log just needs a `gc_<name>` column for each gas it sees.
- **Options per type** appear next to the dropdown:
  - power-law orders
  - which gases compete for the sites
  - which gas splits on adsorption
  - the number of sites
  - the oxidant order for Mars–van Krevelen
  - ΔH and ΔS to fix an equilibrium constant (otherwise it is fitted)
- **Intermediate steps.**
  - *Gas-phase intermediates*: a species made by one reaction and used by another (A + B → X, X + B → C). Untick "GC sees it" if your GC cannot measure it. It is then predicted but not compared.
  - *Adsorbed intermediates*: *+ Add an intermediate step* adds an elementary surface step. Write a free site as `*` and an adsorbed species as `A*`. Two sites are written `2 *`. For example, hydrogenation through the half-hydrogenated surface species:
    ```
    H2 + 2 * ⇌ 2 H*        (H2 splits on two sites)
    A + * ⇌ A*
    A* + H* → AH* + *      (first hydrogen added: AH* is the intermediate)
    AH* + H* → C + 2 *     (second hydrogen, product leaves)
    ```
    Nobody has to derive a rate law. The coverages of H*, A*, AH* and free sites are solved along the bed.
- **Checks before anything is fitted:**
  - every reaction reads correctly
  - the sites balance in every surface step
  - the elements balance (with formulas)
  - steps that can never run (a reactant that is neither fed nor made)
  - adsorbed species that pile up because nothing removes them
  - too many numbers to fit for the data
- **Templates** load the common cases (section 5.2). **Save** puts a mechanism on the comparison list, and the list is ranked against a log (an example file, an uploaded CSV, or the runs in the table).

The same can be done from Python:

```python
from smart import mechanisms as M
data = M.load_log("my_runs.csv")
cands = [M.parse_mechanism(open(p).read(), name=p) for p in ["lh.txt", "microkinetic.txt", "mvk.txt"]]
for f in M.rank(cands, data):
    print(f["name"], round(f["x_noise"], 2), round(f["delta_bic"], 1), f["verdict"])
```

A mechanism file is plain text, one reaction per line, options after `;`:

```
feed A = A
feed B = H2
product = C
formulas = A=C2H4, H2=H2, C=C2H6, H=H
H2 + 2 * <=> 2 H* ; type=elementary
A + * <=> A* ; type=elementary
A* + H* -> AH* + * ; type=elementary
AH* + H* -> C + 2 * ; type=elementary
```

## 5. The possible mechanisms in our fixed-bed flow reactor

### 5.1 The rate-law types in the dropdown

The reactor is a packed bed of solid catalyst with gases flowing through. So the reaction happens on the catalyst surface, and the question is *how* the molecules meet there.

| Type | Picture on the surface | Rate law | How you recognise it in data | Typical chemistry |
|---|---|---|---|---|
| **Power law** | none (empirical) | k·P_A^a·P_B^b | fixed orders over the whole window | first model; gas-phase steps |
| **Langmuir–Hinshelwood** | both reactants adsorb, react as neighbours | k·K_A P_A·K_B P_B / (1 + ΣK_i P_i)² | rate goes through a **maximum** as one reactant's pressure rises (it crowds out the other); orders fall with pressure; product inhibition | most reactions on metals and oxides: CO oxidation on Pt, hydrogenations, many dehydrogenations |
| **LH, one gas splits** | H₂ → 2 H*, O₂ → 2 O* | k·K_A P_A·(K_H P_H)^½ / (1 + K_A P_A + (K_H P_H)^½)² | **half order** in H₂ or O₂ at low pressure | hydrogenation on Pd, Pt, Ni; oxidation with O₂ on metals |
| **Eley–Rideal** | one adsorbed, the other strikes from the gas | k·K_A P_A·P_B / (1 + K_A P_A + …) | rate keeps rising with the gas-phase reactant (**no maximum**); saturates in the adsorbed one | rarer; some H-abstractions, some reactions with very weakly adsorbing partners |
| **Mars–van Krevelen** | the molecule takes **lattice oxygen**; the oxidant refills it | k_red k_ox P_R P_O^n / (k_ox P_O^n + ν k_red P_R) | rate becomes **independent of O₂** when O₂ is plentiful, and of the hydrocarbon when it is plentiful; the catalyst's oxidation state matters | selective oxidation on V, Mo, Bi-Mo, Ce oxides (propylene → acrolein, butane → maleic anhydride) |
| **Zero order** | surface completely covered by one reactant | k | rate depends on temperature only; conversion grows linearly with residence time | strongly adsorbing reactant at high pressure |
| **Elementary steps** | written out: adsorption, surface reactions, desorption, with `*` sites | mass action on pressures and coverages; coverages solved | anything: the model decides which step is slow, and shows it (section 8) | microkinetic models; when the chemist knows the steps but not which one limits |

### 5.2 Mechanism templates (one click on the page)

| Template | What it represents |
|---|---|
| The project's complex network (power law) | what the advisor uses today: A + B ⇌ C, C + B → E, A → D |
| Langmuir–Hinshelwood A + B → C with a side reaction | both reactants adsorbed, shared adsorption constants |
| Eley–Rideal A + B → C | B reacts straight from the gas |
| Through a gas-phase intermediate: A → X → C | consecutive reactions; X may or may not be seen by the GC |
| Elementary steps with adsorbed intermediates | the LH mechanism written as its steps, nothing assumed about the slow step |
| Hydrogenation with H₂ splitting | LH with dissociative H₂, plus over-hydrogenation |
| Hydrogenation as elementary steps | H₂ → 2 H*, A* + H* → AH*, AH* + H* → C |
| Selective oxidation (Mars–van Krevelen) | partial oxidation with over-oxidation to E |

### 5.3 What else can shape the data in a fixed bed (and is not in the kinetics)

A mechanism that fits nowhere near the noise may be right, with the reactor adding something else. The twin assumes intrinsic kinetics, so these must be ruled out experimentally:

- **External mass transfer** (gas film around the pellet). Test: change the flow at constant residence time (W/F). The conversion must not change. Rule of thumb: the Mears criterion.
- **Internal diffusion** (inside the pores). Test: crush the catalyst to a smaller particle size. The rate must not change. Rule of thumb: the Weisz–Prater criterion. Strong pore diffusion halves the apparent activation energy and pulls orders toward 1.
- **Heat effects.** A hot spot in an exothermic bed makes it run faster than the set temperature says. Dilute the bed with inert solid and check the axial temperature.
- **Deactivation or break-in.** The advisor's kinetic fit can detect it, but only when a set point is repeated later (a check run).
- **Gas-phase (homogeneous) reactions.** Run the empty or inert-filled reactor at the hottest set point.
- **Equilibrium.** Near equilibrium the rate tells little about the mechanism. The rate analysis reports Q/K for every reversible step.
- **Pressure drop and back-mixing**: small in a lab bed. The twin takes plug flow at the set pressure.

## 6. Teaching a neural network a new reaction (no data yet)

### 6.1 The problem

A neural network learns only from examples. For a new reaction there are none, so the network starts knowing nothing. With a handful of runs it fits those runs and is wrong elsewhere. The chemist does know things: which species exist, roughly how they react, that rates follow Arrhenius, that conversion stops at 100 %. The question is how to give that knowledge to the learner.

### 6.2 Four ways, measured

`python mechanism_nn_study.py` (results in `results/mechanism_nn_study.csv`). The setup:
- The true chemistry is the consecutive example (A + B → X → C, Langmuir–Hinshelwood, plus A → D). The learners do not see it.
- They get the first n of 30 noisy runs.
- They are scored on 300 other set points against the noise-free truth, in units of the GC noise (1 = as good as the GC).
- Two cases: the chemist's mechanism is **right**, or **wrong** in its rate laws (power law instead of LH).

**Chemist's mechanism right** (typical miss, × GC noise; lower is better)

| Runs | Physics fit | Physics + network correction | Networks pre-trained on the fitted mechanism | Networks pre-trained on prior simulations | Networks from scratch | One big network |
|---|---|---|---|---|---|---|
| 0 | 35.7 | – | – | 70.0 (45 %) | – | – |
| 5 | **0.9** | 1.2 (71 %) | 17.7 (42 %) | 59.3 (28 %) | 93.7 (65 %) | 111.8 |
| 10 | **0.6** | 1.1 (77 %) | 16.3 (45 %) | 53.2 (42 %) | 67.1 (76 %) | 104.1 |
| 20 | **0.2** | 0.8 (93 %) | 13.5 (50 %) | 43.7 (59 %) | 35.6 (88 %) | 66.1 |
| 30 | **0.1** | 0.9 (95 %) | 13.0 (55 %) | 40.2 (67 %) | 35.2 (88 %) | 61.7 |

**Chemist's mechanism wrong** (right steps, power-law rates instead of Langmuir–Hinshelwood)

| Runs | Physics fit | Physics + network correction | Networks pre-trained on the fitted mechanism | Networks pre-trained on prior simulations | Networks from scratch | One big network |
|---|---|---|---|---|---|---|
| 0 | 80.3 | – | – | 91.8 (49 %) | – | – |
| 5 | **14.4** | **14.4** (63 %) | 20.8 (31 %) | 80.1 (26 %) | 93.7 (65 %) | 111.8 |
| 10 | **16.8** | 17.2 (62 %) | 21.3 (34 %) | 72.9 (40 %) | 67.1 (76 %) | 104.1 |
| 20 | 12.9 | **11.8** (90 %) | 15.8 (44 %) | 63.1 (57 %) | 35.6 (88 %) | 66.1 |
| 30 | 12.6 | **10.1** (88 %) | 14.9 (49 %) | 58.4 (69 %) | 35.2 (88 %) | 61.7 |

(In brackets: how often the truth lies within ± 2 standard deviations of the learner's own uncertainty; 95 % would be honest. A single network has no uncertainty of its own.)

### 6.3 What this says

- **The physics carries the chemistry.**
  - With the right mechanism, the fit is within the GC noise after **5 runs** (0.9×) and at 0.1× after 30.
  - With wrong rate laws it stalls at about 13×, and more runs do not help: the error is in the model, not the numbers.
- **Networks alone never get close.** After 30 runs the best of them still misses by 35× the GC noise. Five mole fractions over five knobs is too much to learn from 30 examples without the mole balances and Arrhenius built in.
- **One big network is the worst learner at every run count** (62–112×), and it says nothing about how sure it is.
- **Pre-training on simulations helps the networks, most when it uses the fitted mechanism:**
  - *From the priors alone* (no data needed): it beats networks from scratch with 5–10 runs (59× vs 94× at 5 runs). From 20 runs on it is worse (44× vs 36×), because the synthetic data keep pulling toward the blurred average of everything the priors allow.
  - *From the mechanism fitted to the first runs*: by far the best way to give a network the chemistry, 3–5× better than from scratch at 5–10 runs (17.7× vs 93.7×).
  - Both pre-trained versions are over-confident: the truth falls inside their ± 2 sd only 28–69 % of the time instead of 95 %.
- **The network as a correction is what pays when the physics is wrong.** Physics + network beats the physics alone once there are 20+ runs (10.1× vs 12.6× at 30 runs, 20 % less error), with honest uncertainty (88–90 % inside ± 2 sd).
- **When the physics is right, the correction adds noise** (0.9× vs 0.1× at 30 runs). That is exactly why the advisor's committee does not always add it: each member is weighted by how well it predicts runs it did not see, so with a right mechanism the "physics as it is" member keeps the weight.

One example, one random seed: read the numbers as sizes, not exact values. The pattern matches the earlier reaction-finder comparison in `README.md` (mechanism 0.7–0.9× the GC noise, standalone network 46–84×).

### 6.4 The recipe for a new reaction

1. **Write the mechanism you believe** (several, if unsure), with the builder's checks. With no runs at all, its generic kinetics already give the right *shape*: what rises with temperature, which products come together, where equilibrium limits. Do not trust the numbers yet.
2. **Run a small spread design**: 5–10 runs over the window. Fit and rank the candidate mechanisms. The physics learns the chemistry from very few runs, because only the kinetic numbers are unknown.
3. **Run what separates them** (the next-run suggestion), until one mechanism is clearly supported or the data cannot decide.
4. **Only then let networks in, and only for what the physics misses.**
   - They either learn the physics' error (layered design) or start from networks pre-trained on simulations of the fitted mechanism.
   - The advisor's committee does this automatically: the networks join from run 8 and get weight only if they predict held-out runs better than the physics alone.
5. **If a network must learn a reaction with no mechanism at all**, pre-train it on simulations of the closest mechanism you can write, with kinetics spread over the priors (`smart/pretrain.py`). This helps with the first 5–10 runs. Expect the network to stay far from GC accuracy without the physics.

## 7. Small networks in layers vs one large standalone network

### 7.1 How the networks are arranged in the twin

- **Layer 1, physics**: the fitted mechanism predicts every GC number and the profit.
- **Layer 2, a committee that corrects it.** Each member predicts the *error* of the physics (measured − predicted):
  - "none": the physics is right; correction 0
  - a Gaussian process on the knobs: smooth errors across the operating box
  - 8 small networks (one hidden layer of 16 tanh units, L2 penalty), each on a bootstrap resample, with the knobs **and the physics prediction** as inputs: errors that follow the physics, e.g. a missing reaction that eats product wherever much product is made
  - "direct" (v7): 8 small networks on the measured profit itself, no physics, for when the physics is badly wrong
- **Layer 3, stacking weights.** Every member predicts runs it was not trained on. The weights maximise how well the mixture predicts those held-out runs, with a pull toward the simpler member on equal evidence. The weights are re-estimated after every run and shown to the operator.
- The **disagreement** between members is added to the uncertainty, so the planner is drawn to where they disagree.

### 7.2 Why many small networks and not one big one

- **Data budget.** A campaign has 10–40 runs. One network with 3 hidden layers of 64 has about 9,000 weights; one small network has about 100. With 30 runs the big one can only memorise.
  - In section 6, the big network was the worst learner at every number of runs: 112× the GC noise with 5 runs, still 62× with 30, against 94× and 35× for an ensemble of 8 small networks.
  - In the reaction-finder comparison (`docs/technical-readme.md`), a standalone network missed by 46–84× the GC noise where the mechanism missed by 0.7–0.9×.
- **Uncertainty comes for free.** Eight small networks on different bootstrap resamples disagree where the data are thin, and that spread is the uncertainty the planner needs. One big network gives one answer with no error bar, so the planner cannot tell a confident prediction from a guess.
- **The correction is a small, smooth target.** Once the physics carries the chemistry, what is left (the error) is small and simple. A small network is the right size for it. A big one fits the GC noise.
- **Each member has a job, and the data decide which to believe.** Small specialised members can be weighed against each other by held-out evidence. One big network is all-or-nothing.
- **Cost and robustness.** All small networks, of all held-out folds, train in one vectorised L-BFGS run (`BatchMLP`), about 1–2 s per update. Outputs are clipped to the range seen plus half of it, so they cannot invent large corrections far from the data.
- **When a big network would make sense**: thousands of runs (high-throughput rigs, plant historians), or images and spectra as inputs. Neither applies to a kinetic campaign on one fixed bed.

## 8. What a chemist can do with it: a 10-minute demo

Start the page: `python reactor_ui.py` (opens a browser). Go to **Mechanism builder**.

1. **Write a mechanism with intermediates** (2 min).
   - *Start from a template* → "Hydrogenation as elementary steps".
   - Add formulas `A=C2H4, H2=H2, C=C2H6, H=H`.
   - *Check the mechanism*: rate laws appear, species are labelled (fed, product, adsorbed intermediate), the element balance is confirmed.
   - Change a step to make a typo, and show the error.
2. **See what it predicts** (1 min). *Predict the outlet* at 10 bar, 330 °C: conversion, outlet composition, and the catalyst surface (how much H*, A*, AH*, free sites).
3. **Compare mechanisms against data** (3 min).
   - Data: the example file "Through a gas-phase intermediate".
   - *Load its candidate mechanisms into the list*.
   - *Fit and rank the list*. About 15 s. The true mechanism is first, within the GC noise, and the others are rejected by very strong evidence.
   - Show the parameter table and the parity plot.
4. **Ask the questions a kineticist asks** (2 min).
   - *Analyse* the best mechanism at a set point to get:
     - apparent orders in every gas, and the apparent activation energy
     - **which step controls the rate** (degree of rate control)
     - how far each reversible step is from equilibrium
     - the most abundant surface species
   - With the "Elementary steps" example: the surface reaction controls (≈ 1), adsorption is quasi-equilibrated (Q/K ≈ 0.99), A* covers most of the surface, so the order in A is negative.
5. **Plan the next experiment** (1 min). *Suggest the next run*: the set point where the two best mechanisms disagree most, with what each predicts there.
6. **Take it away** (1 min). *Download a report*: the ranking, rate laws, parameters with ranges, the rate analysis and the suggested run, as Markdown for a lab notebook or a slide.

## 9. Limits and next steps

- **Isothermal plug flow, intrinsic kinetics.** Mass transfer, heat effects and deactivation are not in the builder's model (section 5.3).
- **Fitting elementary steps is slower.** The overall rate laws fit in seconds. Microkinetic mechanisms take minutes, and with ~30 runs not every step's numbers are pinned down: the fast adsorption steps stay near their starting values. The rate analysis is still meaningful, but the parameter ranges say honestly which numbers are known.
- **Selectivity is molar** (mol product per mol A converted). A carbon-based selectivity needs the formulas wired into that number. A small addition.
- **Into the advisor through the building blocks.** A reaction put together from blocks (`smart/blocks.py`, README section 3.14: feeds A and B, product C, unwanted D, E, …, intermediates X, Y, Z) is now the chemistry of a campaign: the advisor fits it, plans with it, and the virtual reactor runs it. The same blocks load into this builder to try other rate laws. Still open: the advisor itself uses power-law rates with site blocking, so a Langmuir–Hinshelwood or elementary-step mechanism fitted here is not yet what the advisor plans with.
- **Networks and new reactions**: section 6 shows networks alone stay far from GC accuracy. They are worth their place as a correction, not as the model.

*Files of this work*: `smart/mechanisms.py`, `smart/pretrain.py`, `make_mechanism_example.py`, `mechanism_nn_study.py`, `test_mechanisms.py`, `examples/mechanisms/`, the *Mechanism builder* section of `ui/`.
