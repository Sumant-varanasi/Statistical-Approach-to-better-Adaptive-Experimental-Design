# Reactor Advisor

**An AI that decides which experiment to run next on a chemical reactor, so a lab finds its most profitable
settings in about 10 runs instead of 20 or more.**

[![Live demo on Hugging Face](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-md.svg)](https://huggingface.co/spaces/Palo83/reactor-advisor)
[![checks](https://github.com/Sumant-varanasi/Statistical-Approach-to-better-Adaptive-Experimental-Design/actions/workflows/checks.yml/badge.svg)](https://github.com/Sumant-varanasi/Statistical-Approach-to-better-Adaptive-Experimental-Design/actions/workflows/checks.yml)

**Try it:** **[palo83-reactor-advisor.hf.space](https://palo83-reactor-advisor.hf.space)**. Press
**1 · Load runs and get advice**, then **2 · Run 5 days**, and watch the AI steer a virtual reactor toward its best
profit. No sign-up needed; your runs are private to your browser tab. If the page says it is starting, the free server
was asleep: give it a minute.

![Profit per run on the live demo: the five standard screening runs (grey) lose money; from run 6 the AI picks every run, and by run 10 its settings earn 98 % of the best possible profit](docs/screenshots/profit.png)

*From the live demo: the five standard screening runs (grey) lose money. From run 6 the AI chooses every run; by run 10
its settings earn 98 % of the best profit the virtual reactor allows, and its advice says another run is no longer
worth the cost.*

---

## The problem

A small catalytic reactor (a university lab, a pilot plant, a small chemicals business) has five knobs: pressure,
three gas flows and temperature. Every run takes a day, feed gas and an operator's time, so a team can afford
perhaps 10 to 25 runs to find good settings. The money-making window is narrow (on our harder test reaction only
1–2 % of the possible settings make any profit at all), the hardware only lets each knob move a little between
runs, and most operators tune by rules of thumb.

**We had no reactor data.** So we built a *virtual reactor* with hidden and deliberately imperfect chemistry for the
AI to learn from without ever seeing it, benchmarked against it with hundreds of seeded campaigns, and then checked
the AI on three published real data sets.

## What the AI does (AI at the core, no chatbot)

After the five standard screening runs, **every experiment is chosen by the AI**. The operator only runs the
reactor and types in what the gas chromatograph (GC) measured. After each reading the AI:

1. **Learns the chemistry.** It fits the rate and activation energy of every reaction to every GC number
   (Bayesian least squares), and picks how detailed the model should be (plain kinetics, product blocking the
   catalyst, catalyst ageing) only as far as the data support it.
2. **Corrects what the physics misses.** A committee of a Gaussian process and two ensembles of small neural
   networks learns the gap between the physics and the measurements. Each member's say is set by how well it
   predicts runs it has not seen, and where the members disagree the error bars widen.
3. **Checks its own chemistry.** If its list of reactions cannot explain the readings within the GC's noise, it
   searches for a better one (adds, removes or changes a reaction), adopts it only on very strong evidence, and says
   in plain words what it changed and why.
4. **Plans several runs ahead.** It rolls possible futures forward up to four runs under several plausible versions
   of the chemistry, and picks the next run that earns the most on the way, within the rig's step limits, safety
   ranges and product specs.
5. **Explains and knows when to stop.** The page shows the next settings, the expected profit with a range, the
   reason, what it learned, and whether another run is still worth its cost.

Plain Bayesian optimisation sees one number per run (the profit) and learns from scratch. This AI reads the whole
GC composition, reasons with a reactor model, and repairs that model when the data disagree. That is why it needs
far fewer runs.

![The advice after each run: the next settings within the step limits, the expected profit with its range, why, where this is heading, and whether another run is worth its cost](docs/screenshots/advice.png)

## Results

| Test | The AI | Baselines |
|---|---|---|
| Virtual reactor, runs to reach 90 % of the best possible profit (10 campaigns × 25 runs per method, two reactions) | **9–10 runs** | 21 or more (a scripted rules-of-thumb operator); plain Bayesian optimisation did not get there within 25 runs in 18 of 20 campaigns |
| Virtual reactor with one reaction **missing** from the AI's model | puts the reaction back by run 6 (median) in **10 of 10** campaigns, then plans as if it had been given the right chemistry | the previous version (v6), which cannot repair its chemistry, earns half as much over 25 runs (102 against 200, p = 0.002) |
| **Real data**, methane coupling (Nguyen et al., *ACS Catal.* 2020; 10 catalysts × 3 starts, replayed on measured conditions only) | **96 %** of the best C₂ yield after 20 runs | 90 %, a rule-of-thumb script written for this chemistry (the AI better in 20 of 30 campaigns, p = 0.014); 88 % one knob at a time; 87 % random choice |
| **Real data**, methanol synthesis (Slotboom et al., *Chem. Eng. J.* 2020; 10 starts) | **97 %** of the best yield after 15 runs | 65 %, the rule-of-thumb script (the AI better in 10 of 10); 82 % random choice, because most of this table's runs sit at the best pressure |
| Does it really learn? The same AI (v5) with its feedback switched off after the first 5 runs, methane coupling | 94 % with feedback | 79 % without (better with feedback in 24 of 30, p < 0.001) |
| What it learned (virtual reactor, 15 runs) | activation energies 71 / 120 / 151 kJ/mol | true values 70 / 120 / 150 |

Simulated results use placeholder kinetics and prices, and every comparison is paired (same reactor noise and same
first runs for every method). The real-data checks are replays of one published study each: a method may only pick
conditions that were really measured. Every number, with its caveats, is in the
[technical write-up](docs/technical-readme.md) (sections 3.5, 3.8 and 3.18).

![What the AI worked out about the chemistry after 10 runs, next to the virtual reactor's hidden truth](docs/screenshots/learned.png)

## How we built it with AI

The code was written by **Claude Code** (Anthropic), guided by us one version at a time. Our starting
point was the reactor model our supervisor gave us
([`digital-twin-fixed-bed-reactor.md`](digital-twin-fixed-bed-reactor.md)). We asked for a digital twin on ideal
calculations first, then basic Bayesian optimisation, then each upgrade in turn (v1 to v7: the physics-informed
advisor, running it the way the real rig is run, the neural-network committee, the self-repairing chemistry), and
checked every version against our report before the next. Claude Code also trained the models, built the web app,
and searched for the published data sets we tested on. The full log, with what we asked for and how we checked it,
is in **[AI_BUILD_LOG.md](AI_BUILD_LOG.md)**.

## Run it yourself

```bash
git clone https://github.com/Sumant-varanasi/Statistical-Approach-to-better-Adaptive-Experimental-Design
cd Statistical-Approach-to-better-Adaptive-Experimental-Design
pip install -r requirements.txt          # numpy, scipy, scikit-learn, matplotlib (Python 3.10+)
python reactor_ui.py                     # the web app, opens http://localhost:8765
```

Or with Docker, exactly as the live demo runs:

```bash
docker build -t reactor-advisor . && docker run --rm -p 7860:7860 reactor-advisor   # http://localhost:7860
```

Check it works:

```bash
python smoke_test.py                     # the web app end to end, under a minute
python test_reactor_twin.py              # the digital twin, 1 s
python test_reactor_ui.py                # the web app's logic, about 5 min
```

There are more than 500 automated checks in nine `test_*.py` files; the list and run times are in
[section 9 of the technical write-up](docs/technical-readme.md#9-tests). The same advisor also runs from the
command line: `python reactor_advisor.py --demo`.

## What is where

| Path | What it is |
|---|---|
| [`smart/`](smart) | The AI: kinetics fitting (`kinetics.py`), the committee (`committee.py`), the planner (`advisor.py`), the reaction finder (`discovery.py`), the mechanism builder (`mechanisms.py`), reaction building blocks (`blocks.py`) |
| [`bo/`](bo) | The Bayesian-optimisation package: Gaussian process, acquisition functions, neural-network surrogate |
| [`reactor_ui.py`](reactor_ui.py), [`ui/`](ui) | The web app (Python's own web server, no framework) |
| [`validation/`](validation) | The checks on published real data |
| [`docs/technical-readme.md`](docs/technical-readme.md) | The full technical write-up: every version, result and limit |
| [`AI_BUILD_LOG.md`](AI_BUILD_LOG.md) | How we built it with Claude Code |
| [`final_report/`](final_report), [`poster/`](poster), [`presentation/`](presentation) | Course report, A0 poster and slides |
| [`Dockerfile`](Dockerfile), [`deploy/`](deploy) | The live demo: container image and Hugging Face Space |

## Limits

- No real reactor has been run with it yet: results come from the virtual reactor (placeholder kinetics and prices)
  and from checks on three published data sets.
- It needs a starting list of reactions. It can repair that list, but only within its library of reactions (up to
  four reactions among the species A to E).
- Catalyst ageing is detected and reported, not compensated.
- Its suggestions stay inside the safety ranges and step limits it is given, but every run still needs a human
  safety check.

The full, honest list is in [section 3.12 of the technical write-up](docs/technical-readme.md#312-limits-honest-list).

## Team and credits

Built by **Sumant Varanasi** and **Parva Chaudhary** as the ACOD310 project at IIT Delhi Abu Dhabi, supervised by
Prof. Rachit Khare and Prof. Rahul Singh. The reactor model is Prof. Khare's formulation.

Real data: Nguyen et al., *ACS Catal.* 10 (2020) 921–932 and Ohyama et al., *ChemCatChem* 11 (2019) 4307–4313
(CADS, Hokkaido University; downloaded by `validation/fetch_data.py`, not
redistributed here); Slotboom et al., *Chem. Eng. J.* 389 (2020) 124181; Kaps et al. (Max Planck Society,
doi:10.17617/3.ANXNFF), both CC BY 4.0. Built on NumPy, SciPy, scikit-learn and Matplotlib.
