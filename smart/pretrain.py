"""
Teaching a neural network a NEW reaction before there are data for it.

The problem
-----------
A neural network learns only from examples.  For a reaction nobody has run yet there are no
examples, so on its own a network knows nothing: its first predictions are noise, and with a
handful of runs it fits those runs and is wrong everywhere else.  The chemist, however, does know
something: which species there are, roughly how they react (the mechanism written in the
builder), that rates follow Arrhenius, that conversion cannot exceed 100 %, and so on.

The approach here (simulation pre-training, "warm start")
---------------------------------------------------------
1.  Write the mechanism (smart/mechanisms.py).  Without data its kinetics are unknown, so draw
    many plausible kinetic parameter sets from the priors (rate constants within a factor of ~20
    of a generic value, activation energies 50-150 kJ/mol, adsorption constants within a factor of
    ~12, ...).  After a fit, draw them from the fit's uncertainty instead.
2.  Simulate the twin with every draw at points spread over the operating box: thousands of
    synthetic runs that are all physically possible (mass balance, Arrhenius, site competition).
3.  Pre-train the networks on those synthetic runs.  They learn the SHAPE of the chemistry: what
    happens to conversion as temperature or residence time rises, which products appear together.
4.  Fine-tune on the real runs as they arrive, keeping a shrinking amount of synthetic data in the
    mix ("rehearsal": n0 runs' worth in total) so a few real runs refine the networks instead of
    erasing what they learned.  With every real run, the real data count for more.

The networks are the same small ones as the committee (smart/committee.BatchMLP): one hidden tanh
layer of 16, an ensemble of 8 per output on bootstrap resamples, so the spread of the ensemble is
the uncertainty.  Inputs: the five knobs (pressure on a log scale), scaled to [-1, 1] over the box.
Outputs: GC mole fractions of the measured gases (one ensemble per gas).

This is a demonstration of the idea on the mechanism builder's examples (mechanism_nn_study.py
measures it); it does not replace the advisor's committee, where the networks learn the
correction to a fitted physics model.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc
from .committee import BatchMLP
from .systems import LOW, HIGH
from . import mechanisms as M


class WarmMLP(BatchMLP):
    """BatchMLP that can start from given parameters (the pre-trained networks)."""

    def fit(self, X, Y, Wt, rng, p0=None):
        if p0 is None:
            return super().fit(X, Y, Wt, rng)
        self.M, _ = Y.shape
        self.d = X.shape[1]
        nw = np.maximum(Wt.sum(1), 1.0)
        res = minimize(self._loss, p0, args=(X, Y, Wt, nw), jac=True, method="L-BFGS-B",
                       options={"maxiter": self.max_iter})
        self.p = res.x
        return self


def box_points(n, low=LOW, high=HIGH, wcat=1.0, seed=0):
    """n operating rows (P, VA, VB, VI, T K, W) spread over a box (Sobol, pressure on a log scale)."""
    u = qmc.Sobol(5, seed=seed).random(int(2 ** np.ceil(np.log2(max(n, 2)))))[:n]
    x = low + u * (high - low)
    x[:, 0] = np.exp(np.log(low[0]) + u[:, 0] * np.log(high[0] / low[0]))
    return np.column_stack([x, np.full(n, wcat)])


def synthetic_runs(mech, n_sets=64, n_points=32, center=None, cov=None, spread=1.0, low=LOW, high=HIGH,
                   wcat=1.0, seed=0, a_spec=M.A_SPEC):
    """Synthetic GC data from the mechanism: n_sets kinetic parameter sets, each simulated at
    n_points set points of the box.  Parameter sets are drawn from the priors (center/cov = None:
    'no data yet') or from a fit (center = fitted theta, cov = its covariance).  Draws that give no
    answer are dropped.  Returns (phys rows, GC mole fractions of the measured gases)."""
    rng = np.random.default_rng(seed)
    p = len(mech.params)
    if center is None:
        TH = mech.prior_mean + spread * mech.prior_sd * rng.standard_normal((n_sets, p))
    else:
        L = np.linalg.cholesky(np.asarray(cov) + 1e-10 * np.eye(p))
        TH = np.asarray(center) + spread * (L @ rng.standard_normal((p, n_sets))).T
    TH = np.maximum(TH, mech.lower)
    X, Y = [], []
    for k in range(n_sets):
        ph = box_points(n_points, low, high, wcat, seed=seed + 1 + k)
        y = mech.predict_gc(ph, TH[k], a_spec)
        ok = np.isfinite(y).all(1)
        X.append(ph[ok])
        Y.append(y[ok])
    return np.vstack(X), np.vstack(Y)


class WarmStartNet:
    """An ensemble of small networks per measured gas, optionally pre-trained on synthetic runs.

    net = WarmStartNet(species)                  # the gases predicted (the inert is left out)
    net.pretrain(Xs, Ys)                         # synthetic runs from synthetic_runs()
    net.fit(X, Y, n0=10)                         # real runs; synthetic data kept as n0 runs' worth
    mu, sd = net.predict(X_new)                  # (m, k) mean and ensemble spread
    """

    def __init__(self, species, n_nets=8, hidden=16, alpha=0.05, max_iter=400, seed=0, low=LOW, high=HIGH):
        self.species = list(species)
        self.n_nets, self.hidden, self.alpha, self.max_iter = n_nets, hidden, alpha, max_iter
        self.rng = np.random.default_rng(seed)
        self.low, self.high = low, high
        self.p0, self.Xs, self.Ys = None, None, None

    def _x(self, phys):
        ph = np.asarray(phys, float)
        z = ph[:, :5].copy()
        lo, hi = self.low.copy(), self.high.copy()
        z[:, 0], lo[0], hi[0] = np.log(z[:, 0]), np.log(lo[0]), np.log(hi[0])
        return 2 * (z - lo) / (hi - lo) - 1

    def _targets(self, Y):
        return np.asarray(Y)[:, :len(self.species)]

    def _train(self, F, T, Wbase, p0):
        """T (n, k) targets, Wbase (n,) weights; one network block per (gas, member)."""
        k, n = T.shape[1], len(T)
        Ys, Ws = [], []
        for g in range(k):
            for _ in range(self.n_nets):
                boot = np.bincount(self.rng.choice(n, size=n, p=Wbase / Wbase.sum()), minlength=n).astype(float)
                Ys.append(T[:, g])
                Ws.append(boot * Wbase.sum() / n)
        net = WarmMLP(self.hidden, self.alpha, self.max_iter).fit(F, np.array(Ys), np.array(Ws), self.rng, p0)
        return net

    def pretrain(self, Xs, Ys):
        self.Xs, self.Ys = np.asarray(Xs), self._targets(Ys)
        self.scale = self.Ys.std(0) + 1e-4
        self.shift = self.Ys.mean(0)
        T = (self.Ys - self.shift) / self.scale
        self.net = self._train(self._x(self.Xs), T, np.ones(len(T)), None)
        self.p0 = self.net.p.copy()
        return self

    def fit(self, X, Y, n0=10.0):
        """Real runs.  Without pre-training: trained from scratch.  With it: started from the
        pre-trained networks, the synthetic runs kept in the loss with total weight n0 runs."""
        X, T = np.asarray(X), self._targets(Y)
        if self.p0 is None:
            self.shift = T.mean(0)
            self.scale = T.std(0) + 1e-4
            F, TT, W = self._x(X), (T - self.shift) / self.scale, np.ones(len(T))
        else:
            ns = len(self.Xs)
            F = np.vstack([self._x(X), self._x(self.Xs)])
            TT = (np.vstack([T, self.Ys]) - self.shift) / self.scale
            W = np.r_[np.ones(len(T)), np.full(ns, n0 / ns)]
        self.net = self._train(F, TT, W, self.p0)
        return self

    def predict(self, X):
        P = self.net.predict(self._x(X))                                    # (k * n_nets, m)
        k = len(self.species)
        P = P.reshape(k, self.n_nets, -1) * self.scale[:, None, None] + self.shift[:, None, None]
        return P.mean(1).T, P.std(1).T
