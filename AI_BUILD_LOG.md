# AI build log: how we built Reactor Advisor with AI

## The short version (for the application form)

> We used **Claude Code** (Anthropic) to write the code of Reactor Advisor. We led it one version at a time, starting
> from the reactor model our supervisor gave us: first a digital twin on ideal calculations, then basic Bayesian
> optimisation, then a physics-informed advisor run under the real rig's rules, a committee of a Gaussian process and
> neural networks, and finally chemistry that repairs itself (v1 to v7). After each version we checked its results for
> consistency with our report before asking for the next. Claude Code also trained the models, built the web app and
> found the published data sets we tested the AI on.

## Tools

| Tool | What it did |
|---|---|
| **Claude Code** (Anthropic), September to December 2026 | Wrote the code: the digital twin, the Bayesian-optimisation package, the advisor and its models, the test files, the benchmark and analysis scripts, and the web app. Trained the models and ran the studies. Searched for the public data sets used in `validation/`. |
| **Claude** (Anthropic, in the Claude app), January 2027 | Prepared the repository for the Deriv AI Hackathon: the public-demo mode of the web app, the Docker image and Hugging Face Space, the smoke test and GitHub Actions checks, the new README and this log (details at the end). |

We used no other AI tools.

## How we guided it

Our input was a roadmap of versions, a starting model, and a check at every step. The starting point was the reactor
model from our supervisor, Prof. Rachit Khare ([`digital-twin-fixed-bed-reactor.md`](digital-twin-fixed-bed-reactor.md)).
We then asked Claude Code for one version at a time, in the order below, and only moved on once the version's results
were consistent with our report. The versions are the ones in our mid-term and end-term presentations and in the
final report; the dates and wording come from the commit history.

| When (2026) | Version | What we asked Claude Code for | What came out, and what the check showed |
|---|---|---|---|
| by 30 Sep | **v1**, the twin | A digital twin of the reactor working on ideal calculations, from the reactor model | `reactor_twin.py` (mole balances for A + B → C, A → D) with its checks, single-knob sweeps and the first figures, committed with the reactor model and the project plan. |
| 9 Oct | **v1**, basic BO | Basic Bayesian optimisation on the twin | A Gaussian-process optimiser over 1 knob, then 5 knobs, against brute force. Yield turned out to be too easy a target: a broad plateau. |
| 14 Oct | **v2** | A proper Bayesian-optimisation package and a fair benchmark | `bo/`: fitted Gaussian process, four acquisition functions, a neural-network surrogate, constrained optimisation, a harder profit objective, a 20-seed benchmark with significance tests. |
| 15 Oct | **v3, v4** | An advisor that uses the reactor physics and learns the kinetics from every GC reading; then one that is run the way the real reactor is run (catalyst loaded once, step limits between runs, the inert gas as a knob); and a web page for the operator | `smart/`, `reactor_ui.py` + `ui/`. Against a scripted rules-of-thumb operator it reached 90 % of the best profit 2–3 times faster. |
| 16–20 Oct | **v5** | Learn more from the data: product inhibition and catalyst ageing only when the data support them, plan several runs ahead, respect product specs | The kinetics ladder chosen by BIC, the multi-run planner, specs, ageing. Mid-term presentation on 17 October. Two extra optimisation strategies gave no significant gain and were recorded as such. |
| 23 Nov | **v6** | A committee to correct the physics: a Gaussian process and an ensemble of small neural networks, each trusted by how well it predicts runs it has not seen | `smart/committee.py`. The same as v5 when the chemistry is right; clearly better with a reaction missing (p = 0.014). |
| 24–25 Nov | **v7** | A neural network alone in the committee; an advisor that checks its own reaction network after every run and repairs it; a reaction finder | `smart/discovery.py` and the repair. A 320-campaign benchmark that changes one thing at a time: the repair doubles the profit earned when a reaction is missing (p = 0.002); the neural network alone does not help, and that result was kept. |
| 26 Nov – 1 Dec | – | A showcase of the reaction finder (good and bad cases), a mechanism builder, reactions built from blocks | `examples/discovery/showcase/`, `smart/mechanisms.py`, `smart/blocks.py`, all on the web page. |
| 3–4 Dec | – | Find published data sets and test the advisor on real measurements | A catalogue of 36 public data sets (`validation/public_datasets.xlsx`); replays on methane coupling and methanol synthesis; an ageing check. The ageing check **failed** at first (the real catalyst ages fast, then slowly), so the ageing law was extended and checked again. |
| 7–11 Dec | – | How the cost grows with bigger reaction networks; the A0 poster; the end-term presentation and final report | `scaling_study.py`, `poster/`, `presentation/`, `final_report/`. |

Three habits made the AI's work checkable:

- **One change at a time.** Each version was a separate request with its own tests and its own benchmark, so a
  result could be traced to the change that caused it. The v7 study compares methods that differ by one switch.
- **Paired, seeded benchmarks.** A seed fixes the virtual reactor, its noise and the first five runs, so every method
  meets the same conditions and differences get a significance test. Seeds 0–6 of the v7 benchmark ran on the college
  HPC and seeds 7–9 on a laptop, with identical code.
- **Keep the negative results.** Strategies that did not help, a neural network that did not help, and a law that
  failed on real data are all written up in [`docs/technical-readme.md`](docs/technical-readme.md) (section 3.12 is
  the honest list of limits).

## The hackathon version (January 2027)

For the Deriv AI Hackathon application we asked Claude to make the project something reviewers can try and judge
quickly. It added:

- **A public-demo mode** of the web app (`python reactor_ui.py --hosted`): every browser tab gets a private campaign,
  dropped after an hour; heavy computations, visitors and request sizes are capped; and a three-step guided tour
  shows at the top of the page. Run locally, the app behaves as before, and all 59 web-app checks still pass.
- **Deployment:** a `Dockerfile`, and the two files for a free Hugging Face Space in `deploy/`.
- **Checks:** `smoke_test.py` (the web app end to end over HTTP, under a minute) and a GitHub Actions workflow that runs
  it with the quick test files and builds the image.
- **Documentation:** the new README for reviewers, this log, and `archive/` for the course archives that sat at the top
  of the repository. The earlier README is unchanged in content as [`docs/technical-readme.md`](docs/technical-readme.md).
