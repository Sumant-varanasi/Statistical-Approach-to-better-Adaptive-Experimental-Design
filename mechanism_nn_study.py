"""
How do you teach a neural network a new reaction?  A measured answer.

    python mechanism_nn_study.py            # ~10-15 min; prints a table, writes results/mechanism_nn_study.csv

The 'true' chemistry is the mechanism builder's consecutive example (A + B -> X -> C through a
gas-phase intermediate, Langmuir-Hinshelwood, plus A -> D), which the learners do not see.  Real
runs come from it with the GC noise of the virtual reactor, at points spread over the study
window; the learners are scored on 300 other points of the window, against the noise-free truth,
in units of the GC noise (1 = as good as the GC itself).

Learners, each given the first n real runs (n = 0, 5, 10, 20, 30):
  physics fit           the chemist's mechanism fitted to the runs (smart/mechanisms.fit)
  NN from scratch       8 small networks per gas (one hidden layer of 16), trained on the runs
  NN pre-trained        the same networks first trained on 2048 synthetic runs from the chemist's
                        mechanism with kinetics drawn from the priors (no data needed), then
                        fine-tuned on the runs (smart/pretrain.py)
  NN pre-trained on fit the same, but the synthetic runs are drawn from the mechanism FITTED to the
                        runs so far (kinetics from the fit and its uncertainty), then fine-tuned
  physics + NN          the layered design: the fitted mechanism predicts, the small networks learn
                        only its error (measured minus predicted) and add it
  one big network       a single network with 3 hidden layers of 64 (scikit-learn), on the runs

Two cases: the chemist's mechanism is RIGHT (the consecutive Langmuir-Hinshelwood network) or
WRONG in its rate laws (the same steps with power-law rates).
'Within 2 sd' is how often the truth lies within two standard deviations of an ensemble's own
uncertainty (95 % would be honest); a single big network has no uncertainty of its own.
"""
import os
import time
import warnings
import numpy as np
from sklearn.neural_network import MLPRegressor
from smart import mechanisms as M
from smart.pretrain import WarmStartNet, synthetic_runs, box_points
from smart.kinetics import GC_NOISE_REL, GC_NOISE_ABS
import make_mechanism_example as E

N_LIST = (0, 5, 10, 20, 30)
LOW_W = np.r_[E.WINDOW_LOW[:4], E.WINDOW_LOW[4] + 273.15]
HIGH_W = np.r_[E.WINDOW_HIGH[:4], E.WINDOW_HIGH[4] + 273.15]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "mechanism_nn_study.csv")
CHEMIST = {
    "right": E.CASES["consecutive"]["truth"],
    "wrong": E.CASES["consecutive"]["candidates"]["power_law"],
}


def score(pred, truth, sd=None):
    """Mean over test points and gases of the miss in GC-noise units (RMS), and the share of
    test values inside +-2 sd of the learner's own uncertainty."""
    noise = GC_NOISE_REL * truth + GC_NOISE_ABS
    z = (pred - truth) / noise
    cover = float(np.mean(np.abs(pred - truth) <= 2 * sd)) if sd is not None else float("nan")
    return float(np.sqrt(np.nanmean(z ** 2))), cover


def main(seed=0):
    warnings.filterwarnings("ignore")
    truth = M.parse_mechanism(E.CASES["consecutive"]["truth"], "truth")
    th_true = M.theta_from_values(truth, E.CASES["consecutive"]["values"])
    test = box_points(300, LOW_W, HIGH_W, seed=99)
    y_test = truth.predict_gc(test, th_true)[:, :-1]
    train = E.design(30, seed=3)
    y_train = E.gc_noise(truth.predict_gc(train, th_true), np.random.default_rng(100 + seed))
    species = truth.measured[:-1]
    rows = []
    for case, text in CHEMIST.items():
        chem = M.parse_mechanism(text, f"chemist ({case})")
        t0 = time.time()
        Xs, Ys = synthetic_runs(chem, n_sets=64, n_points=32, low=LOW_W, high=HIGH_W, seed=seed)
        cols = [chem.measured.index(s) for s in species]
        Ys = Ys[:, cols]
        warm = WarmStartNet(species, seed=seed, low=LOW_W, high=HIGH_W).pretrain(Xs, Ys)
        print(f"[{case}] {len(Xs)} synthetic runs, pre-trained in {time.time() - t0:.0f} s", flush=True)
        for n in N_LIST:
            X, Y = train[:n], y_train[:n, :-1]
            # physics
            if n == 0:
                pred = chem.predict_gc(test)[:, cols]
            else:
                data = dict(phys=X, y=y_train[:n], species=list(truth.measured), a_spec=M.A_SPEC, n=n)
                f = M.fit(chem, data, n_starts=2)
                m2 = f["mechanism"]
                pred = m2.predict_gc(test, f["theta"])[:, [m2.measured.index(s) for s in species]]
            rows.append((case, n, "physics fit", *score(pred, y_test)))
            if n >= 5:
                ix = [m2.measured.index(s) for s in species]
                # pre-trained on simulations from the fitted mechanism, then fine-tuned
                Xf, Yf = synthetic_runs(m2, n_sets=32, n_points=32, center=f["theta"], cov=f["cov"], low=LOW_W, high=HIGH_W,
                                        seed=seed + n)
                wf = WarmStartNet(species, seed=seed, low=LOW_W, high=HIGH_W).pretrain(Xf, Yf[:, ix])
                mu, sd = wf.fit(X, Y, n0=10.0).predict(test)
                rows.append((case, n, "NN pre-trained on fit", *score(mu, y_test, sd)))
                # physics + networks on the physics' error
                res = Y - m2.predict_gc(X, f["theta"])[:, ix]
                rn = WarmStartNet(species, seed=seed, low=LOW_W, high=HIGH_W).fit(X, res)
                mu, sd = rn.predict(test)
                rows.append((case, n, "physics + NN", *score(pred + mu, y_test, sd)))
            # pre-trained networks (n = 0: synthetic only)
            if n == 0:
                mu, sd = warm.predict(test)
            else:
                w = WarmStartNet(species, seed=seed, low=LOW_W, high=HIGH_W)
                w.p0, w.Xs, w.Ys, w.shift, w.scale = warm.p0, warm.Xs, warm.Ys, warm.shift, warm.scale
                mu, sd = w.fit(X, Y, n0=10.0).predict(test)
            rows.append((case, n, "NN pre-trained", *score(mu, y_test, sd)))
            if n >= 5:
                mu, sd = WarmStartNet(species, seed=seed, low=LOW_W, high=HIGH_W).fit(X, Y).predict(test)
                rows.append((case, n, "NN from scratch", *score(mu, y_test, sd)))
                big = MLPRegressor(hidden_layer_sizes=(64, 64, 64), max_iter=3000, random_state=seed, alpha=1e-3)
                xs = WarmStartNet(species, low=LOW_W, high=HIGH_W)._x
                big.fit(xs(X), Y)
                rows.append((case, n, "one big network", *score(big.predict(xs(test)), y_test)))
            print("  " + "  ".join(f"{r[2]}: {r[3]:.1f}" for r in rows if r[0] == case and r[1] == n), f"(n={n})", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        fh.write("case,n_runs,learner,miss_x_gc_noise,within_2sd\n")
        for r in rows:
            fh.write(f"{r[0]},{r[1]},{r[2]},{r[3]:.3f},{r[4]:.3f}\n")
    print("\nTypical miss on 300 new set points, in units of the GC noise (lower is better)")
    for case in CHEMIST:
        print(f"\nchemist's mechanism {case.upper()}")
        learners = ["physics fit", "physics + NN", "NN pre-trained on fit", "NN pre-trained", "NN from scratch", "one big network"]
        print(f"{'runs':>5} " + "".join(f"{l:>22}" for l in learners))
        for n in N_LIST:
            vals = {r[2]: r for r in rows if r[0] == case and r[1] == n}
            print(f"{n:>5} " + "".join(f"{(f'{vals[l][3]:.1f}' + (f' ({100 * vals[l][4]:.0f}%)' if l in vals and np.isfinite(vals[l][4]) else '')) if l in vals else '-':>22}" for l in learners))
    print(f"\nwritten {OUT}")


if __name__ == "__main__":
    main()
