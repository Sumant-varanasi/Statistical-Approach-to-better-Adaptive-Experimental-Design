"""
Example run logs for the mechanism builder (smart/mechanisms.py), with the answers.

    python make_mechanism_example.py          # writes examples/mechanisms/*.csv and *.txt (a few seconds)

Two virtual kinetic studies, 30 runs each, spread over the same window of the operating box as
the reaction-finder examples (2-40 bar on a log scale, 5-50 mL/min of each gas, 230-410 C, 1 g
of catalyst at 100 m2/g), with the GC noise of the virtual reactor (1 % of the reading + 0.05
mol-%):

  consecutive_noisy.csv     A + B -> X -> C through a GAS-PHASE intermediate X, both steps
                            Langmuir-Hinshelwood, plus cracking A -> D.  X is seen by the GC.
  microkinetic_noisy.csv    the elementary steps A + * <=> A*, B + * <=> B*, A* + B* -> C* + *,
                            C* <=> C + * (adsorbed intermediates, coverages solved), plus A -> D.

The *.txt files next to them are the mechanisms the data were calculated from (truth) and
three wrong candidates each, in the text format the builder reads.  Load them on the web page
(Reaction builder -> Load an example) or rank them from Python:

    from smart import mechanisms as M
    data = M.load_log("examples/mechanisms/consecutive_noisy.csv")
    for f in M.rank([M.parse_mechanism(open(p).read(), p) for p in paths], data): print(f["name"], f["delta_bic"])

ALL KINETIC NUMBERS ARE PLACEHOLDERS, like the rest of the twin.
"""
import os
import numpy as np
from scipy.stats import qmc
from smart import mechanisms as M
from smart.kinetics import GC_NOISE_REL, GC_NOISE_ABS

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples", "mechanisms")
WINDOW_LOW = np.array([2.0, 5.0, 5.0, 5.0, 230.0])
WINDOW_HIGH = np.array([40.0, 50.0, 50.0, 50.0, 410.0])
N_RUNS = 30

CASES = {
    "consecutive": dict(
        truth="# The mechanism consecutive_noisy.csv was calculated from.\n"
              "feed A = A\nfeed B = B\nproduct = C\n"
              "A + B -> X ; type=lh\nX + B -> C ; type=lh\nA -> D ; type=power_law\n",
        values=dict(k1=3e-5, Ea1=80e3, k2=1e-4, Ea2=90e3, k3=2e-7, Ea3=140e3, K_A=0.5, K_B=0.2, K_X=1.0, K_C=0.8),
        candidates={
            "power_law": "# The same steps, but power-law rates (no site competition).\n"
                         "feed A = A\nfeed B = B\nproduct = C\n"
                         "A + B -> X ; type=power_law\nX + B -> C ; type=power_law\nA -> D ; type=power_law\n",
            "direct": "# No intermediate: C made in one step (X is then left unexplained).\n"
                      "feed A = A\nfeed B = B\nproduct = C\n"
                      "A + 2 B -> C ; type=lh\nA -> D ; type=power_law\n",
            "eley_rideal": "# The same steps, but B reacts from the gas (Eley-Rideal).\n"
                           "feed A = A\nfeed B = B\nproduct = C\n"
                           "A + B -> X ; type=eley_rideal\nX + B -> C ; type=eley_rideal\nA -> D ; type=power_law\n",
        }),
    "microkinetic": dict(
        truth="# The mechanism microkinetic_noisy.csv was calculated from.\n"
              "feed A = A\nfeed B = B\nproduct = C\n"
              "A + * <=> A* ; type=elementary\nB + * <=> B* ; type=elementary\n"
              "A* + B* -> C* + * ; type=elementary\nC* <=> C + * ; type=elementary\nA -> D ; type=power_law\n",
        values=dict(k1=1e-3, Ea1=30e3, K1=2.0, dH1=-60e3, k2=1e-3, Ea2=30e3, K2=0.5, dH2=-50e3,
                    k3=2e-5, Ea3=90e3, k4=1e-3, Ea4=60e3, K4=5.0, dH4=50e3, k5=2e-7, Ea5=140e3),
        candidates={
            "lh_overall": "# The usual shortcut: one Langmuir-Hinshelwood rate law for the same chemistry.\n"
                          "feed A = A\nfeed B = B\nproduct = C\nA + B -> C ; type=lh\nA -> D ; type=power_law\n",
            "power_law": "# Power law, no surface.\n"
                         "feed A = A\nfeed B = B\nproduct = C\nA + B -> C ; type=power_law\nA -> D ; type=power_law\n",
            "eley_rideal": "# B reacts from the gas with adsorbed A.\n"
                           "feed A = A\nfeed B = B\nproduct = C\nA + B -> C ; type=eley_rideal\nA -> D ; type=power_law\n",
        }),
}


def design(n=N_RUNS, seed=3):
    """n runs spread over the window (Sobol), pressure on a log scale, rounded to what can be set."""
    u = qmc.Sobol(5, seed=seed).random(32)[:n]
    x = WINDOW_LOW + u * (WINDOW_HIGH - WINDOW_LOW)
    x[:, 0] = np.exp(np.log(WINDOW_LOW[0]) + u[:, 0] * np.log(WINDOW_HIGH[0] / WINDOW_LOW[0]))
    x[:, 0] = np.round(x[:, 0], 1)
    x[:, 1:4] = np.round(x[:, 1:4] * 2) / 2
    x[:, 4] = np.round(x[:, 4])
    return np.column_stack([x[:, :4], x[:, 4] + 273.15, np.ones(n)])


def gc_noise(y, rng):
    y = y * (1 + GC_NOISE_REL * rng.standard_normal(y.shape)) + GC_NOISE_ABS * rng.standard_normal(y.shape)
    y = np.maximum(y, 0.0)
    return y / y.sum(1, keepdims=True)


def make(case, seed=0):
    c = CASES[case]
    m = M.parse_mechanism(c["truth"], name="truth")
    th = M.theta_from_values(m, c["values"])
    phys = design()
    y = gc_noise(m.predict_gc(phys, th), np.random.default_rng(100 + seed))
    return m, th, phys, y


def main():
    os.makedirs(OUT, exist_ok=True)
    for case, c in CASES.items():
        m, th, phys, y = make(case)
        with open(os.path.join(OUT, f"{case}_noisy.csv"), "w", newline="") as fh:
            fh.write(M.log_csv(phys, m.measured, y))
        with open(os.path.join(OUT, f"{case}_truth.txt"), "w") as fh:
            fh.write(c["truth"])
        for k, txt in c["candidates"].items():
            with open(os.path.join(OUT, f"{case}_{k}.txt"), "w") as fh:
                fh.write(txt)
        F, F0 = m.simulate(phys, th)
        X = 1 - F[:, 0] / F0[:, 0]
        print(f"{case}: {len(phys)} runs, conversion of A {X.min():.2f}-{X.max():.2f} (median {np.median(X):.2f})")


if __name__ == "__main__":
    main()
