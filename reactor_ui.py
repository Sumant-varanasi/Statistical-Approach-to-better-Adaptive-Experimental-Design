"""
REACTOR ADVISOR - the web interface.

    python reactor_ui.py                      # opens http://localhost:8765 in your browser
    python reactor_ui.py --port 9000 --no-browser
    python reactor_ui.py --rig ocm            # the ranges of a methane-coupling rig (700-900 C) instead of the twin's
    python reactor_ui.py --hosted --port 7860 # a public demo: one private campaign per browser tab (see below)

Everything the command-line tool (reactor_advisor.py) does, in a page a chemist can use
without a terminal: set up the campaign (chemistry, catalyst, step limits, safety ranges,
economics), type in or import runs, get the next run with the reasons, see what the model
learned, explore what the model expects when a knob moves, and try it all on the virtual
reactor first.  Also (v7): the reaction finder (which reactions do the GC readings support?
smart/discovery.py, with worked example files), the v7 advisor that checks and repairs its
own reaction network, and an optional profit vs selectivity trade-off curve (smart/pareto.py).
Also: the mechanism builder (smart/mechanisms.py): any number of reactions, a rate-law type for
each from a drop-down list, intermediate steps with adsorbed species, fitted and ranked against a
run log.

No extra packages: Python's own http.server + the smart/ package.  Runs on your own machine
and nothing leaves it.  One campaign at a time (the page is the campaign).

Public demo (--hosted, or the environment variable ACOD_HOSTED=1; used by the Dockerfile and the
Hugging Face Space in deploy/): every browser tab gets a campaign of its own, named by a random id
the page sends with each request, and dropped after an hour without a request.  It listens on all
interfaces, caps the size of a request, the number of visitors kept and the number of heavy
computations at once, and shows a short guided tour at the top of the page.  Locally nothing changes.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
import io
import re
import csv
import copy
import json
import time
import argparse
import threading
import warnings
import webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smart.systems as _SY

# The operating box of the twin (177-577 C) is a placeholder.  A real rig with other ranges is named with
# --rig (or the environment variable ACOD_RIG); its box is set here, BEFORE the advisor is imported, the
# same way the scripts in validation/ do it.  Nothing in smart/ changes.
RIGS = {
    "ocm": dict(label="methane coupling rig, 700-900 °C", t_ref=1073.15,
                low=[1.0, 1.0, 1.0, 1.5, 950.0], high=[10.0, 100.0, 50.0, 50.0, 1200.0],   # P bar, A, B, inert mL/min, T K
                max_step=[1.0, 20.0, 10.0, 20.0, 50.0], min_total_flow=8.0, wcat=0.05),
}
RIG = os.environ.get("ACOD_RIG") or (sys.argv[sys.argv.index("--rig") + 1] if "--rig" in sys.argv[:-1] else None)
# The public demo (see the module docstring and Session below); main() also sets it from --hosted.
HOSTED = os.environ.get("ACOD_HOSTED", "").strip().lower() in ("1", "true", "yes", "on")
SESSION_TTL = 60 * 60                  # public demo: a visitor's campaign is dropped after an hour without a request
# The browser version (web/): this same code running inside the visitor's browser (Pyodide), where there
# are no threads and no processes.  web/worker.js sets these three; on a server they stay as they are.
BROWSER = False
PUSH = None                            # PUSH(path, obj): give the page a fresh answer to a path it polls during a long job
LATER = None                           # LATER(fn, *args): run fn once the page has had its answer (instead of a thread)


def push(path, make):
    """Browser version only: the page polls /api/progress and the job status while a long computation runs, but the
    browser's single Python thread is busy with that computation, so the new answer is handed over from inside it."""
    if PUSH is not None:
        try:
            PUSH(path, make())
        except Exception:
            pass


def in_background(fn, *args):
    """A background job: a thread on a server; in the browser, the same work just after the page has its answer."""
    if LATER is not None:
        LATER(fn, *args)
    else:
        threading.Thread(target=fn, args=args, daemon=True).start()
if RIG:
    if RIG not in RIGS:
        raise SystemExit(f"unknown rig '{RIG}'. Known: " + ", ".join(RIGS))
    _r = RIGS[RIG]
    _SY.T_REF, _SY.MIN_TOTAL_FLOW, _SY.WCAT = _r["t_ref"], _r["min_total_flow"], _r["wcat"]
    _SY.LOW[:], _SY.HIGH[:], _SY.MAX_STEP[:] = _r["low"], _r["high"], _r["max_step"]
from smart.systems import (SYSTEMS, LOW, HIGH, MAX_STEP, MIN_TOTAL_FLOW, WCAT, A_SPEC, R, T_REF, DIM,
                           unscale, scale, physical, feasible, base_case, screening_runs, theta_to_physical)
from smart.advisor import SmartAdvisor, VirtualReactor, profit_from_gc, kpis_from_gc, dT_ad_from_gc, step_box
from smart.kinetics import HOURS_PER_RUN, MIN_RUNS, AGEING_MODELS, MIN_TIMES_FOR_ORDER, ln_activity, time_to_activity
from smart import discovery as D
from smart import mechanisms as M
from smart import blocks as Bk
from smart.pareto import tradeoff as pareto_tradeoff, spec_for_point

UI_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui")
EX_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples", "discovery")
MECH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples", "mechanisms")
MECH_EXAMPLES = [
    dict(file="consecutive_noisy.csv", prefix="consecutive",
         title="Through a gas-phase intermediate (A → X → C)",
         text="30 runs of a kinetic study, GC noise added. Calculated from A + B → X and X + B → C (both "
              "Langmuir–Hinshelwood) and A → D. X is seen by the GC."),
    dict(file="microkinetic_noisy.csv", prefix="microkinetic",
         title="Elementary steps with adsorbed intermediates",
         text="30 runs, GC noise added. Calculated from A + * ⇌ A*, B + * ⇌ B*, A* + B* → C* + *, C* ⇌ C + * "
              "and A → D. Fitting the elementary steps takes a few minutes; the overall rate laws take seconds."),
]
VERSIONS = ("v5", "v6", "v7")
CHECK_EVERY = 5                        # a check run (the first run of the bed repeated) is suggested this often
REVISE_SECONDS = 60.0                  # v7 on the page: longest check-and-repair of the network per Get advice
KNOB_KEYS = ["P", "VA", "VB", "VI", "T"]
KNOB_NAMES = ["Pressure", "Flow of A", "Flow of B", "Inert flow", "Temperature"]
KNOB_UNITS = ["bar", "mL/min", "mL/min", "mL/min", "°C"]
KNOB_DEC = [0, 1, 1, 1, 0]
LOG_COLS = ["pressure_bar", "flow_A_mL_min", "flow_B_mL_min", "flow_I_mL_min", "temperature_C", "catalyst_g"]
SPEC_LABELS = dict(S_C="minimum selectivity to C", dT_ad="maximum adiabatic temperature rise (K)")
REACTIONS = {
    "simple": [dict(name="Main reaction", eq="A + B → C", role="wanted"),
               dict(name="Side reaction", eq="A → D", role="unwanted by-product")],
    "complex": [dict(name="Main reaction", eq="A + B ⇌ C", role="wanted, reversible, gives off heat"),
                dict(name="Over-reaction", eq="C + B → E", role="destroys your product"),
                dict(name="Cracking", eq="A → D", role="unwanted by-product")],
}
PRICE_LABELS = dict(v_C="value of C made (per mmol)", c_feed="cost of A and B fed (per mmol)",
                    c_inert="cost of inert (per mmol)", c_comp="compression (per mmol × ln bar)",
                    c_cat="catalyst (per g per hour)")


def K(c):
    return float(c) + 273.15


def C(k):
    return float(k) - 273.15


def rnd(v, d=3):
    """Round for the page; a value that is not a number (e.g. selectivity of a run that made
    no product) becomes null, which the page shows as a dash."""
    if v is None:
        return None
    v = float(v)
    return None if not np.isfinite(v) else float(np.round(v, d))


def finite(obj):
    """Recursively turn NaN / inf into null so a response can always be serialised."""
    if isinstance(obj, dict):
        return {k: finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def user_row(phys5):
    """Internal knob row (K) -> UI units (°C), rounded for display."""
    P, VA, VB, VI, T = (float(v) for v in phys5)
    return dict(P=rnd(P, 1), VA=rnd(VA, 1), VB=rnd(VB, 1), VI=rnd(VI, 1), T=rnd(C(T), 0))


# =================================================================================== the campaign
class Campaign:
    def __init__(self):
        self.lock = threading.Lock()
        self.system = "complex"                # "simple" / "complex" (built in) or "custom" (built from blocks)
        self.custom = None                     # blocks.to_system(...) of the reaction in use, when it is not a built-in one
        self.network = Bk.preset("complex")    # the blocks of the reaction in use (smart/blocks.py)
        self.wcat, self.a_spec = WCAT, A_SPEC
        self.max_step = MAX_STEP.astype(float).tolist()
        self.lo, self.hi = LOW.astype(float).tolist(), HIGH.astype(float).tolist()   # internal units (K)
        self.fixed = {}                        # knob index -> physical value (K for T)
        self.prices = dict(SYSTEMS[self.system].prices)
        self.prices.pop("disposal", None)
        self.trial_cost, self.hours = None, 8000.0
        self.spec = {}                         # product / safety spec, e.g. {"S_C": 0.9, "dT_ad": 60}
        self.remaining = 10                    # runs the operator can still afford
        self.deactivation = 0.0                # virtual reactor only: activity lost per day, %
        self.deact_order = 1.0                 # virtual reactor only: order of its ageing (1 = the same share every day)
        self.fresh_next = False                # the catalyst was changed after the last run: the next run starts a fresh bed
        self.change_cost = None                # money for one change of the catalyst (None = not given)
        self.change_hours = 24.0               # hours of production lost while the catalyst is changed
        self.min_activity = 70.0               # % of a fresh bed below which the operator wants to change it
        self._heat = None                      # (chem_key, blocks.check(...)["heat"]) of the reaction in use
        self.version = "v7"                     # advisor: "v7" (default: v6 + the neural network alone, and the reaction
                                               # network is checked and repaired), "v6" (committee correction) or "v5" (GP)
        self.progress = None                   # what a long fit is doing right now (v7 network search), for the page
        self.tradeoff_res = None               # the optional profit vs selectivity curve, while the advice it came from holds
        self.seed = 0
        self.runs = []                         # dicts: P, VA, VB, VI, T (K), W, gc (list), source
        self.vr = None
        self.analysis = None
        self.busy = False
        self.rev = 0                           # bumped on every change of runs or settings
        self.model_lock = threading.RLock()    # one fit at a time

    def _invalidate(self):
        """Call under self.lock whenever the runs or the settings change."""
        self.analysis = None
        self.tradeoff_res = None
        self.rev += 1

    # ------------------------------------------------------------------ helpers
    def _base(self):
        return self.custom["system"] if self.system == "custom" else SYSTEMS[self.system]

    def S(self):
        S = copy.deepcopy(self._base())
        S.prices.update(self.prices)
        return S

    def species(self):
        return self._base().species

    def cards(self):
        """Name, equation and role of every reaction of the chemistry in use."""
        return self.custom["cards"] if self.system == "custom" else REACTIONS[self.system]

    def chem_key(self):
        return self.custom["key"] if self.system == "custom" else self.system

    def reactor(self, wcat=None):
        wcat = self.wcat if wcat is None else float(wcat)
        key = (self.chem_key(), wcat, self.a_spec, self.seed, self.deactivation, self.deact_order, tuple(sorted(self.prices.items())))
        if self.vr is None or self.vr_key != key:
            self.vr = VirtualReactor(self.S(), seed=self.seed, wcat=wcat, a_spec=self.a_spec,
                                     deactivation=self.deactivation / 100.0 / 24.0, deact_order=self.deact_order)
            self.vr_key = key
        return self.vr

    def truth_known(self):
        return bool(self.runs) and all(r["source"] == "virtual" for r in self.runs)

    def arrays(self):
        runs = list(self.runs)                 # one snapshot, so both arrays have the same rows
        phys6 = np.array([[r["P"], r["VA"], r["VB"], r["VI"], r["T"], r["W"]] for r in runs], float)
        gc = np.array([r["gc"] for r in runs], float)
        return phys6, gc

    def kpis(self):
        if not self.runs:
            return [], [], [], []
        S = self.S()
        phys6, gc = self.arrays()
        prof = profit_from_gc(S, phys6, gc)
        XA, SC, _ = kpis_from_gc(S, phys6, gc)
        dT = dT_ad_from_gc(S, phys6, gc)
        return prof.tolist(), XA.tolist(), SC.tolist(), dT.tolist()

    def hours_rows(self):
        return np.array([r.get("hours", HOURS_PER_RUN) for r in self.runs], float)

    # ------------------------------------------------------------------ state for the page
    def state(self):
        prof, XA, SC, dT = self.kpis()
        pred = self.analysis["pred"] if self.analysis else [None] * len(self.runs)
        runs = []
        for i, r in enumerate(self.runs):
            runs.append(dict(i=i, **user_row([r["P"], r["VA"], r["VB"], r["VI"], r["T"]]), W=rnd(r["W"], 3),
                             hours=rnd(r.get("hours", HOURS_PER_RUN), 2), fresh=bool(i and r.get("fresh")),
                             gc=[rnd(v, 5) for v in r["gc"]], source=r["source"],
                             profit=rnd(prof[i], 2), XA=rnd(XA[i], 3), SC=rnd(SC[i], 3), dT=rnd(dT[i], 1),
                             pred=rnd(pred[i], 2) if pred[i] is not None else None))
        lo_u, hi_u = list(self.lo), list(self.hi)
        lo_u[4], hi_u[4] = rnd(C(lo_u[4]), 2), rnd(C(hi_u[4]), 2)
        fixed_u = {str(i): (rnd(C(v), 2) if i == 4 else v) for i, v in self.fixed.items()}
        return dict(
            settings=dict(system=self.system, wcat=self.wcat, a_spec=self.a_spec, max_step=self.max_step,
                          lo=lo_u, hi=hi_u, fixed=fixed_u, prices=self.prices, trial_cost=self.trial_cost,
                          hours=self.hours, seed=self.seed, spec=self.spec, remaining=self.remaining,
                          deactivation=self.deactivation, deact_order=self.deact_order, version=self.version),
            meta=dict(knobs=KNOB_KEYS, names=KNOB_NAMES, units=KNOB_UNITS, dec=KNOB_DEC,
                      box_lo=[LOW[0], LOW[1], LOW[2], LOW[3], rnd(C(LOW[4]), 2)], box_hi=[HIGH[0], HIGH[1], HIGH[2], HIGH[3], rnd(C(HIGH[4]), 2)],
                      rig=(RIGS[RIG]["label"] if RIG else None), t_ref_C=rnd(C(T_REF), 0),
                      min_total_flow=MIN_TOTAL_FLOW, species=self.species(), reactions=REACTIONS, cards=self.cards(),
                      network=self.network, description=self._base().description,
                      lumped=(self.custom["lumped"] if self.system == "custom" else []),
                      descriptions={k: v.description for k, v in SYSTEMS.items()}, price_labels=PRICE_LABELS,
                      spec_labels=SPEC_LABELS, hours_per_run=HOURS_PER_RUN,
                      hosted=(dict(minutes=SESSION_TTL // 60) if HOSTED else dict(browser=True) if BROWSER else None),
                      default_prices={k: {kk: vv for kk, vv in v.prices.items() if kk != "disposal"} for k, v in SYSTEMS.items()}),
            runs=runs, n=len(runs), truth_known=self.truth_known(),
            catalyst=self.catalyst_state(), features=self.features(), heat=self.heat(),
            analysis_ready=self.analysis is not None, busy=self.busy,
            best_idx=(int(np.argmax(prof)) if prof else None),
        )

    # ------------------------------------------------------------------ settings
    def settings(self, b):
        """Every field is validated first; nothing is changed unless everything is valid."""
        with self.lock:
            new = {}
            if "system" in b and b["system"] != self.system:
                if b["system"] not in SYSTEMS:
                    raise ValueError("unknown chemistry")
                if self.runs and len(self.runs[0]["gc"]) != len(SYSTEMS[b["system"]].species):
                    raise ValueError("The runs in the table have GC columns for the other chemistry. "
                                     "Clear the runs before switching chemistry.")
                new["system"] = b["system"]
                new["custom"], new["network"] = None, Bk.preset(b["system"])
                new["prices"] = {k: v for k, v in SYSTEMS[b["system"]].prices.items() if k != "disposal"}
            if "wcat" in b:
                w = float(b["wcat"])
                if not 0.01 <= w <= 50:
                    raise ValueError("catalyst mass must be between 0.01 and 50 g")
                new["wcat"] = w
            if "a_spec" in b:
                a = float(b["a_spec"])
                if not 1 <= a <= 2000:
                    raise ValueError("BET area must be between 1 and 2000 m²/g")
                new["a_spec"] = a
            if "max_step" in b:
                ms = [float(v) for v in b["max_step"]]
                if len(ms) != 5 or min(ms) <= 0:
                    raise ValueError("every 'largest change per run' must be a positive number")
                new["max_step"] = ms
            lo, hi = list(self.lo), list(self.hi)
            if "lo" in b and "hi" in b:
                lo, hi = [float(v) for v in b["lo"]], [float(v) for v in b["hi"]]
                if len(lo) != 5 or len(hi) != 5:
                    raise ValueError("safety ranges need a min and a max for each of the 5 knobs")
                lo[4], hi[4] = K(lo[4]), K(hi[4])
                lo = np.clip(lo, LOW, HIGH).tolist()
                hi = np.clip(hi, LOW, HIGH).tolist()
                if any(l >= h for l, h in zip(lo, hi)):
                    raise ValueError("each safety range needs min < max")
                new["lo"], new["hi"] = lo, hi
            if "fixed" in b:
                fx = {}
                for k, v in (b["fixed"] or {}).items():
                    i = int(k)
                    if not 0 <= i < 5:
                        raise ValueError("unknown knob")
                    fx[i] = K(v) if i == 4 else float(v)
                    if not lo[i] - 1e-9 <= fx[i] <= hi[i] + 1e-9:
                        raise ValueError(f"the fixed {KNOB_NAMES[i].lower()} is outside its safety range")
                new["fixed"] = fx
            if "prices" in b:
                prices = dict(new.get("prices", self.prices))
                for k, v in b["prices"].items():
                    if k in PRICE_LABELS:
                        prices[k] = float(v)
                new["prices"] = prices
            if "trial_cost" in b:
                new["trial_cost"] = None if b["trial_cost"] in (None, "") else float(b["trial_cost"])
                if new["trial_cost"] is not None and new["trial_cost"] < 0:
                    raise ValueError("the cost of a run cannot be negative")
            if "hours" in b:
                new["hours"] = float(b["hours"])
                if new["hours"] <= 0:
                    raise ValueError("operating hours per year must be positive")
            if "seed" in b:
                new["seed"] = int(b["seed"])
            if "spec" in b:
                sp = {}
                for k, v in (b["spec"] or {}).items():
                    if k in SPEC_LABELS and v not in (None, ""):
                        sp[k] = float(v)
                        if k == "S_C" and not 0 < sp[k] <= 1:
                            raise ValueError("the minimum selectivity must be between 0 and 1")
                        if k == "dT_ad" and sp[k] <= 0:
                            raise ValueError("the maximum temperature rise must be positive")
                new["spec"] = sp
            if "remaining" in b:
                new["remaining"] = int(b["remaining"])
                if new["remaining"] < 1:
                    raise ValueError("runs you can still afford must be at least 1")
            if "version" in b:
                if b["version"] not in VERSIONS:
                    raise ValueError("the advisor version must be v5, v6 or v7")
                new["version"] = b["version"]
            if "deactivation" in b:
                new["deactivation"] = float(b["deactivation"] or 0.0)
                if not 0 <= new["deactivation"] < 50:
                    raise ValueError("activity loss per day must be between 0 and 50 %")
            if "deact_order" in b:
                new["deact_order"] = float(b["deact_order"] or 1.0)
                if not 1 <= new["deact_order"] <= 5:
                    raise ValueError("the order of the ageing must be between 1 and 5")
            for k, v in new.items():
                setattr(self, k, v)
            self._invalidate()
        return self.state()

    # ------------------------------------------------------------------ the reaction, built from blocks
    def use_network(self, b):
        """Make a network of building blocks (smart/blocks.py) the chemistry of the campaign.  A network that is
        exactly one of the two built-in ones uses the built-in system (with its hidden chemistry and the v7
        network repair); anything else is compiled to its own reactor model."""
        chk = Bk.check(b.get("network") or {})
        if not chk["ready"]:
            raise ValueError("The reaction is not complete yet: " + (chk["errors"] + chk["todo"])[0])
        net = chk["network"]
        builtin = Bk.builtin_of(net)
        custom = None if builtin else Bk.to_system(net)
        base = SYSTEMS[builtin] if builtin else custom["system"]
        with self.lock:
            if self.runs and list(base.species) != list(self.species()):
                raise ValueError(f"The runs in the table have GC columns for {', '.join(self.species())}; this reaction has "
                                 f"{', '.join(base.species)}. Clear the runs before changing to it.")
            changed = (builtin or custom["key"]) != self.chem_key()
            if changed:
                self.prices = {k: v for k, v in base.prices.items() if k != "disposal"}
                for r in self.runs:                 # runs of the virtual reactor were made with the old chemistry:
                    r["source"] = "manual"          # from now on they are data like any other
            self.system, self.custom, self.network = builtin or "custom", custom, net
            self._invalidate()
        return dict(state=self.state(), check=finite(chk))

    # ------------------------------------------------------------------ runs
    def _parse_run(self, b):
        try:
            P, VA, VB, VI, T = (float(b[k]) for k in KNOB_KEYS)
            W = float(b.get("W", self.wcat))
            hours = float(b.get("hours") or HOURS_PER_RUN)
            gc = [float(v) for v in b["gc"]]
        except (KeyError, TypeError, ValueError):
            raise ValueError("every set point and every GC value is needed, as numbers")
        if hours <= 0:
            raise ValueError("the run's duration must be positive")
        if len(gc) != len(self.species()):
            raise ValueError(f"this chemistry has {len(self.species())} GC columns ({', '.join(self.species())})")
        if min(gc) < 0 or sum(gc) <= 0:
            raise ValueError("GC values must be zero or positive")
        gc = np.array(gc)
        if gc.sum() > 1.5:
            gc = gc / 100.0                      # given in %
        gc = gc / gc.sum()
        if gc[-1] <= 0:
            raise ValueError("the inert must show in the GC (it is the internal standard)")
        Tk = K(T)
        row = [P, VA, VB, VI, Tk]
        for i, v in enumerate(row):
            if not LOW[i] - 1e-9 <= v <= HIGH[i] + 1e-9:
                lo, hi = (C(LOW[i]), C(HIGH[i])) if i == 4 else (LOW[i], HIGH[i])
                raise ValueError(f"{KNOB_NAMES[i].lower()} must be between {lo:g} and {hi:g} {KNOB_UNITS[i]}")
        if VA + VB + VI < MIN_TOTAL_FLOW - 1e-9:
            raise ValueError(f"total feed must be at least {MIN_TOTAL_FLOW:g} mL/min for the GC")
        if W <= 0:
            raise ValueError("catalyst mass must be positive")
        return dict(P=P, VA=VA, VB=VB, VI=VI, T=Tk, W=W, hours=hours, gc=gc.tolist(), source=b.get("source", "manual"),
                    fresh=str(b.get("fresh", "")).strip().lower() in ("1", "true", "yes"))

    def add_run(self, b):
        with self.lock:
            run = self._parse_run(b)
            if self.fresh_next and self.runs:
                run["fresh"] = True
            self.fresh_next = False
            self.runs.append(run)
            self._invalidate()
        return self.state()

    def update_run(self, b):
        with self.lock:
            i = int(b["i"])
            if not 0 <= i < len(self.runs):
                raise ValueError("no such run")
            new = self._parse_run(b)
            new["fresh"] = bool(self.runs[i].get("fresh"))
            self.runs[i] = new
            self._invalidate()
        return self.state()

    def delete_run(self, b):
        with self.lock:
            i = int(b["i"])
            if not 0 <= i < len(self.runs):
                raise ValueError("no such run")
            gone = self.runs.pop(i)
            if gone.get("fresh") and i < len(self.runs):       # the bed still started there
                self.runs[i]["fresh"] = True
            self._invalidate()
        return self.state()

    def clear(self, b=None):
        with self.lock:
            self.runs = []
            self.fresh_next, self.vr = False, None
            self._invalidate()
        return self.state()

    def import_csv(self, b):
        text = b.get("text", "")
        rows = [r for r in csv.DictReader(io.StringIO(text)) if any((v or "").strip() for v in r.values())]
        if not rows:
            raise ValueError("no rows found in the file")
        species = self.species()
        need = LOG_COLS + [f"gc_{s}" for s in species]
        miss = [c for c in need if c not in rows[0]]
        if miss:
            raise ValueError("missing columns: " + ", ".join(miss) + ". Expected: " + ", ".join(need))
        new = []
        for r in rows:
            new.append(self._parse_run(dict(P=r["pressure_bar"], VA=r["flow_A_mL_min"], VB=r["flow_B_mL_min"],
                                            VI=r["flow_I_mL_min"], T=r["temperature_C"], W=r["catalyst_g"],
                                            hours=(r.get("hours_h") or "").strip() or HOURS_PER_RUN,
                                            fresh=(r.get("fresh_bed") or "").strip(),
                                            gc=[r[f"gc_{s}"] for s in species], source="manual")))
        with self.lock:
            if b.get("replace", True):
                self.runs = new
            else:
                if self.fresh_next and self.runs and new:
                    new[0]["fresh"] = True
                self.runs.extend(new)
            self.fresh_next = False
            self._invalidate()
        return self.state()

    def example(self, b):
        """The 5 screening runs an operator does first, measured on the virtual reactor."""
        with self.lock:
            if "seed" in b:
                self.seed = int(b["seed"])
            self.vr, self.fresh_next = None, False         # a fresh bed for a fresh campaign
            vr = self.reactor()
            rows = screening_runs(base_case(self.seed), self.max_step)
            self.runs = []
            for row in rows:
                r = vr.run(scale(row)[0])
                self.runs.append(dict(P=row[0], VA=row[1], VB=row[2], VI=row[3], T=row[4], W=self.wcat,
                                      hours=r["hours"], gc=r["gc"].tolist(), source="virtual", activity=r["activity"]))
            self._invalidate()
        return self.state()

    # ------------------------------------------------------------------ the analysis
    def _advisor(self):
        """The advisor is kept between calls while the settings are unchanged, so a refit
        after one more run starts from the previous kinetics (1-3 s instead of 10-15 s)."""
        S = self.S()
        phys6, gc = self.arrays()
        X = scale(phys6[:, :5])
        prof = profit_from_gc(S, phys6, gc)
        lo = (np.array(self.lo) - LOW) / (HIGH - LOW)
        hi = (np.array(self.hi) - LOW) / (HIGH - LOW)
        fixed = {i: (v - LOW[i]) / (HIGH[i] - LOW[i]) for i, v in self.fixed.items()}
        key = (self.chem_key(), self.a_spec, self.seed, float(phys6[-1, 5]), tuple(self.max_step), tuple(self.lo),
               tuple(self.hi), tuple(sorted(fixed.items())), tuple(sorted(self.prices.items())),
               tuple(sorted(self.spec.items())), self.version)
        adv = getattr(self, "_adv", None)
        if adv is None or getattr(self, "_adv_key", None) != key:
            v7 = self.version == "v7" and self.system != "custom"      # the repair works on the built-in species only
            adv = SmartAdvisor(S, wcat=phys6[-1, 5], a_spec=self.a_spec, seed=self.seed, lo=lo, hi=hi,
                               fixed=fixed, max_step=self.max_step, spec=self.spec, remaining=self.remaining,
                               correction={"v5": "gp", "v6": "committee", "v7": "hybrid"}[self.version],
                               models=AGEING_MODELS,          # the page also fits the order of the ageing
                               revise=v7, revise_seconds=REVISE_SECONDS if v7 else None)
            self._adv, self._adv_key = adv, key
        adv.remaining = self.remaining
        t0 = time.time()

        def progress(info):
            self.progress = dict(message=str(info.get("message", "")), elapsed=round(time.time() - t0, 1))
            push("/api/progress", lambda: dict(progress=self.progress))

        self.progress = None
        tos, t_next, restarted = self.tos_rows()
        kw = dict(tos=tos, t_next=t_next) if restarted else {}      # a fresh bed part-way: the clock starts again there
        try:
            if getattr(adv, "revise", False):
                adv.update(X, gc, prof, wcat_rows=phys6[:, 5], hours=self.hours_rows(), progress=progress, **kw)
            else:
                adv.update(X, gc, prof, wcat_rows=phys6[:, 5], hours=self.hours_rows(), **kw)
        finally:
            self.progress = None
            push("/api/progress", lambda: dict(progress=None))
        return S, adv, X, prof

    def analyse(self, b=None):
        if not self.model_lock.acquire(blocking=False):
            raise ValueError("The advisor is still working on the previous request. Wait for it to finish.")
        try:
            return self._analyse(b)
        finally:
            self.model_lock.release()

    def _analyse(self, b):
        with self.lock:
            if len(self.runs) < 3:
                raise ValueError("at least 3 runs are needed before the model can say anything useful")
            self.busy = True
            rev = self.rev
        try:
            S, adv, X, prof = self._advisor()
            rng = np.random.default_rng(self.seed)
            x_next, info = adv.suggest(X[-1], rng)
            ib = adv.recommend()
            mu_data, sd_data = adv.predict(X)
            x_last, x_best = X[-1], X[ib]
            an = dict(
                pred=mu_data.tolist(),
                best_idx=ib,
                next=self._next_block(adv, S, X, info, x_next, x_last, x_best, mu_data),
                plan=self._plan_block(info),
                worth=self._worth_block(info, mu_data[ib]),
                today=user_row(unscale(x_best)[0]),
                chemistry=self._chemistry_block(adv, S, X),
                health=self._health_block(adv, S, X, ib),
                arrhenius=self._arrhenius_block(adv, S),
                parity=self._parity_block(adv, S),
                landscape=self._landscape_block(adv, x_next, x_last, x_best, info["model_opt"], b.get("ref", "next") if b else "next"),
                series=dict(measured=prof.tolist(), best=np.maximum.accumulate(prof).tolist(),
                            model=mu_data.tolist(), model_sd=sd_data.tolist()),
                x_next=x_next.tolist(), x_opt=np.asarray(info["model_opt"]).tolist(), seconds=None,
            )
            with self.lock:
                if self.rev != rev:            # the table or the settings changed meanwhile
                    raise ValueError("The runs or settings changed while the advice was being computed. "
                                     "Press Get advice again.")
                self.analysis = an
                an["features"] = self.features()
        finally:
            with self.lock:
                self.busy = False
        return dict(analysis=an, state=self.state())

    def _moves(self, x_from, x_to):
        a, b_ = unscale(x_from)[0], unscale(x_to)[0]
        out = []
        for i in range(5):
            fa, fb = (C(a[i]), C(b_[i])) if i == 4 else (a[i], b_[i])
            d = fb - fa
            out.append(dict(knob=KNOB_KEYS[i], name=KNOB_NAMES[i], unit=KNOB_UNITS[i], frm=rnd(fa, KNOB_DEC[i]),
                            to=rnd(fb, KNOB_DEC[i]), delta=rnd(d, KNOB_DEC[i]),
                            changed=bool(abs(d) >= 0.02 * (HIGH[i] - LOW[i]))))
        return out

    def _next_block(self, adv, S, X, info, x_next, x_last, x_best, mu_data):
        gain = info["pred"] - mu_data[int(np.argmax(mu_data))]
        _, _, parts = adv.predict(x_next[None], parts=True)
        if info.get("mode") == "recover":
            why = ("None of the runs within one step is likely to meet your spec, so this is the step most "
                   "likely to get back within spec while heading toward the predicted best.")
            kind = "recover"
        elif info.get("mode") == "stay":
            why = ("Keep running these settings: nothing within one step is expected to earn more over the runs "
                   "you have left, so the best use of the next run is production at the best point.")
            kind = "stay"
        elif info.get("mode") == "walk":
            why = ("Nothing within one step beats your best run yet, but over the runs you have left the model "
                   "expects more from heading toward the predicted best: this is the step that way.")
            kind = "walk"
        elif gain > 1.64 * info["sd"]:
            why = f"The chemistry model is fairly sure this beats your best run, by about {gain:.1f} per hour."
            kind = "improve"
        elif info["toward_opt"]:
            why = "It is the biggest allowed step toward where the model expects the best profit."
            kind = "walk"
        elif parts["sd_phys"][0] > parts["sd_corr"][0]:
            why = ("The versions of your chemistry that fit your data disagree most about this region, and it "
                   "could beat your best run. This run settles it.")
            kind = "check"
        else:
            why = ("Your data and the textbook physics disagree a little around here. This run checks whether "
                   "the extra profit the model sees is real.")
            kind = "check"
        return dict(**user_row(unscale(x_next)[0]), pred=rnd(info["pred"], 2),
                    lo=rnd(info["pred"] - 1.64 * info["sd"], 2), hi=rnd(info["pred"] + 1.64 * info["sd"], 2),
                    ei=rnd(info["ei"], 3), why=why, kind=kind, moves=self._moves(x_last, x_next),
                    same_as_last=bool(np.max(np.abs(x_next - x_last)) < 1e-6),
                    p_spec=rnd(info.get("p_spec", 1.0), 3), spec=dict(adv.spec),
                    traj_profit=[rnd(v, 2) for v in info.get("traj_profit", [])])

    def _plan_block(self, info):
        return dict(**user_row(unscale(info["model_opt"])[0]), pred=rnd(info["model_opt_pred"], 2),
                    lo=rnd(info["model_opt_pred"] - 1.64 * info["model_opt_sd"], 2),
                    hi=rnd(info["model_opt_pred"] + 1.64 * info["model_opt_sd"], 2),
                    steps_away=int(info["steps_away"]))

    def _worth_block(self, info, best_pred):
        far = max(0.0, info["model_opt_pred"] - 1.64 * info["model_opt_sd"] - best_pred)
        out = dict(ei=rnd(info["ei"], 2), far=rnd(far, 2), hours=self.hours, trial_cost=self.trial_cost)
        if self.trial_cost is not None:
            n = max(int(info["steps_away"]), 1)
            yearly, cost = far * self.hours, self.trial_cost * n
            out.update(runs=n, yearly=rnd(yearly, 0), cost=rnd(cost, 0), verdict="yes" if yearly > cost else "no",
                       text=(f"Over {self.hours:,.0f} operating hours a year the remaining gain is worth about "
                             f"{yearly:,.0f}, against {n} run(s) at {self.trial_cost:,.0f} each = {cost:,.0f}."))
        elif far < 0.02 * max(abs(best_pred), 1):
            out.update(verdict="no", text="The remaining gain is under 2 % of your current profit: you are close "
                                          "to the best these knobs allow.")
        else:
            out.update(verdict="yes", text="Worth running. Enter a cost per run and your operating hours to weigh it in money.")
        return out

    def _rx_list(self, adv, S):
        """The reactions the advisor is working with, as cards for the page, and whether they are
        still the network it was given (v7 may have changed it; then there is no 'true' line to show)."""
        net, start = getattr(adv, "S", S), getattr(adv, "S_start", None)
        if start is None or net is start:
            return self.cards(), False
        given = {r.key(): rx for r, rx in zip(D.reactions_from_system(start), self.cards())}
        out = []
        for j, r in enumerate(D.reactions_from_system(net)):
            eq = r.equation().replace("<=>", "⇌").replace("->", "→")
            rx = given.get(r.key())
            out.append(dict(name=rx["name"] if rx else f"Reaction {j + 1}", eq=eq,
                            role=rx["role"] if rx else "found from your GC data (not in the network you started with)"))
        return out, True

    def _chemistry_block(self, adv, S, X):
        th = adv.kin.split(adv.kin.samples(400, np.random.default_rng(1)))["kin"]
        Ea = th[:, 1::2] * R * T_REF / 1000.0
        P, VA, VB, VI, T = unscale(X[-1])[0]
        reactions = []
        rxs, changed = self._rx_list(adv, S)
        truth = self.truth_known() and not changed
        k_t, E_t = theta_to_physical(S.theta_true)
        for j, rx in enumerate(rxs):
            e_med, e_lo, e_hi = np.median(Ea[:, j]), *np.percentile(Ea[:, j], [10, 90])
            f10 = np.exp(e_med * 1000 / R * (1 / T - 1 / (T + 10)))
            reactions.append(dict(**rx, Ea=rnd(e_med, 0), Ea_lo=rnd(e_lo, 0), Ea_hi=rnd(e_hi, 0),
                                  factor10=rnd(f10, 2), Ea_true=(rnd(E_t[j], 0) if truth else None)))
        notes = []
        e = np.median(Ea, 0)
        j0 = next((j for j, rx in enumerate(rxs) if rx["role"].startswith("wanted")), 0)      # the main reaction
        worse = [] if changed else [rxs[j]["name"].lower() for j in range(len(rxs))
                                    if j != j0 and not rxs[j]["role"].startswith(("wanted", "intermediate")) and e[j] > e[j0]]
        if worse:
            notes.append(f"Heat helps the unwanted {' and '.join(dict.fromkeys(worse))} more than the main reaction: hotter is "
                         f"faster, but you lose product. There is a best temperature.")
        sp = S.species
        main_is_AB_C = (not changed and j0 < S.nr and S.thermo[j0] is not None and
                        {sp[i]: S.nu[i, j0] for i in range(len(sp)) if S.nu[i, j0]} == {"A": -1.0, "B": -1.0, "C": 1.0})
        if main_is_AB_C:
            dH, dS = S.thermo[j0]
            r = VI / max(VA, 1e-9)
            nA, nB = 1.0, VB / VA
            x = 0.9
            tot = nA + nB - x + r
            K_need = x * tot / (P * (nA - x) * max(nB - x, 1e-3))
            T90 = -dH / (R * (np.log(K_need) - dS / R))
            notes.append(f"The main reaction is reversible and gives off heat: at {P:.0f} bar, above about "
                         f"{C(T90):.0f} °C the equilibrium itself stops more than 90 % of A turning into C, however "
                         f"much catalyst you use.")
        elif not changed and j0 < S.nr and S.thermo[j0] is not None:
            notes.append("The main reaction runs both ways and stops at its equilibrium" +
                         (", which moves back toward the feeds as it gets hotter (it gives off heat)." if S.thermo[j0][0] < 0
                          else ", which moves toward the product as it gets hotter (it takes up heat)."))
        if self.system == "custom":
            notes += list(self.custom["lumped"]) + list(self.custom["notes"])
            if self.version == "v7":
                notes.append("The reactions are taken as you built them: v7's check and repair of the reaction network "
                             "works with the two built-in networks only.")
        notes.append("Diluting with inert lowers every partial pressure and slows all reactions; it only pays "
                     "when it improves selectivity.")
        d = adv.kin.describe(T=T)
        if "K_C" not in d:                      # 'plain', or ageing without product blocking ('plain_decay', 'plain_decay_n')
            notes.append("Your GC readings are explained by the rate laws alone: no sign yet of the product "
                         "slowing the reactions" + ("." if "loss_per_day" in d else " or of the catalyst losing activity."))
        else:
            notes.append(f"Your data show the product slowing the reactions (product inhibition): with "
                         f"{d['K_C']:.3g} /bar of product partial pressure the rates halve at about "
                         f"{1 / max(d['K_C'], 1e-9):.1f} bar of C (likely {d['K_C_lo']:.2g}-{d['K_C_hi']:.2g} /bar). "
                         f"This is why pushing conversion to the limit pays less than the rate laws alone suggest.")
        if "loss_per_day" in d:
            if d["loss_per_day"] > 0 and d.get("order", 1.0) > 1.15:
                notes.append(f"The catalyst lost about {100 * d['loss_per_day']:.1f} % of its activity in its first day on stream and has "
                             f"been ageing more slowly since (order of the ageing about {d['order']:.1f}). The advice already allows "
                             f"for it; see Catalyst health for when a fresh bed would pay.")
            elif d["loss_per_day"] > 0:
                notes.append(f"The catalyst is losing activity: about {100 * d['loss_per_day']:.1f} % per day on stream "
                             f"(likely {100 * d['loss_lo']:.1f}-{100 * d['loss_hi']:.1f} %). The advice already allows for it; "
                             f"plan a regeneration or a fresh bed when the loss becomes too costly.")
            else:
                notes.append(f"The catalyst is still breaking in: activity rising about {-100 * d['loss_per_day']:.1f} % per day on stream.")
        elif not adv.kin.has_replicates and len(adv.X) >= 8:
            notes.append("Whether the catalyst is losing activity cannot be told yet: no set point has been repeated. "
                         "A check run (repeat an earlier run) would show it.")
        if getattr(adv, "committee", None) is not None:
            w = adv.committee.weights
            names = {"none": "no correction (the physics alone)", "gp": "the Gaussian process",
                     "nn": "the neural-network ensemble",
                     "direct": "the neural network alone (no physics: profit straight from the knobs)"}
            top = max(w, key=w.get)
            parts = ", ".join(f"{names.get(k, k).split(' (')[0]} {100 * v:.0f} %" for k, v in w.items())
            notes.append(f"Correction to the physics ({self.version} committee): {parts}. The model that best predicts runs "
                         f"it was not trained on gets the most say; here that is {names.get(top, top)}.")
        resid = (adv.kin.predict_gc(physical(adv.X, adv.W), t=adv.t_rows) - adv.gc)[:, :-1]
        Tr = unscale(adv.X)[:, 4]
        return dict(reactions=reactions, notes=notes, miss_pct=rnd(100 * np.median(np.abs(resid)), 2),
                    T_range=[rnd(C(Tr.min()), 0), rnd(C(Tr.max()), 0)], at_T=rnd(C(T), 0),
                    truth_known=truth, model=d["model"],
                    K_C=rnd(d.get("K_C"), 4), loss_per_day=rnd(d.get("loss_per_day"), 4),
                    weights=({k: rnd(v, 3) for k, v in adv.committee.weights.items()}
                             if getattr(adv, "committee", None) is not None else None),
                    has_replicates=bool(adv.kin.has_replicates), network=self._network_block(adv, changed))

    @staticmethod
    def _network_block(adv, changed):
        """v7: the reaction network the advisor works with, what it changed and why (None for v5 / v6)."""
        if not getattr(adv, "revise", False):
            return None
        m = getattr(adv, "misfit", None) or {}
        pretty = lambda lines: [ln.replace("<=>", "⇌").replace("->", "→") for ln in lines]
        return dict(lines=pretty(D.format_network(D.reactions_from_system(adv.S))),
                    given=pretty(D.format_network(D.reactions_from_system(adv.S_start))),
                    changed=bool(changed),
                    revisions=[dict(run=r.get("run"), change=r.get("change"), words=r.get("words")) for r in adv.revisions],
                    log=[dict(run=r.get("run"), outcome=r.get("outcome"), words=r.get("words")) for r in adv.revision_log[-6:]],
                    check=m.get("words"), miss_x_noise=rnd(m.get("x_noise"), 2))

    def _arrhenius_block(self, adv, S):
        Tg = np.linspace(450, 850, 60)
        draws = adv.kin.split(adv.kin.samples(200, np.random.default_rng(0)))["kin"]
        out = dict(x=(1000 / Tg).round(4).tolist(), T_C=[rnd(C(t), 0) for t in Tg], reactions=[])
        rxs, changed = self._rx_list(adv, S)
        for j, rx in enumerate(rxs):
            lg = lambda th: (th[2 * j] - th[2 * j + 1] * (T_REF / Tg - 1)) / np.log(10)
            band = np.array([lg(d) for d in draws])
            lo, hi = np.percentile(band, [5, 95], 0)
            out["reactions"].append(dict(name=rx["name"], eq=rx["eq"], learned=lg(adv.kin.theta_kin).round(3).tolist(),
                                         lo=lo.round(3).tolist(), hi=hi.round(3).tolist(),
                                         truth=(lg(S.theta_true).round(3).tolist() if self.truth_known() and not changed else None)))
        return out

    def _parity_block(self, adv, S):
        pred = adv.kin.predict_gc(physical(adv.X, adv.W), t=adv.t_rows)
        return dict(species=S.species[:-1], meas=adv.gc[:, :-1].round(5).tolist(), pred=pred[:, :-1].round(5).tolist())

    def landscape(self, b):
        """Only the what-if charts, around a different reference (reuses the fitted advisor)."""
        if not self.model_lock.acquire(blocking=False):
            raise ValueError("The advisor is still working on the previous request. Wait for it to finish.")
        try:
            with self.lock:
                an = self.analysis
                if an is None or getattr(self, "_adv", None) is None:
                    raise ValueError("get advice first")
                adv = self._adv
                X = scale(self.arrays()[0][:, :5])
            ls = self._landscape_block(adv, np.array(an["x_next"]), X[-1], X[an["best_idx"]], np.array(an["x_opt"]),
                                       b.get("ref", "next"))
            with self.lock:
                if self.analysis is an:
                    an["landscape"] = ls
            return dict(landscape=ls)
        finally:
            self.model_lock.release()

    def _landscape_block(self, adv, x_next, x_last, x_best, x_opt, ref):
        x_ref = {"next": x_next, "best": x_best, "plan": x_opt}.get(ref, x_next)
        blo, bhi = step_box(x_last, adv.step, adv.lo, adv.hi, adv.fixed)
        out = dict(ref=ref, knobs=[])
        for i in range(5):
            g = np.linspace(adv.lo[i], adv.hi[i], 41)
            Xg = np.tile(x_ref, (len(g), 1))
            Xg[:, i] = g
            ok = feasible(unscale(Xg))
            mu, sd = adv.predict(Xg)
            mu[~ok] = np.nan
            mu[mu < -900] = np.nan                 # the physics gave no answer there
            xs = unscale(Xg)[:, i]
            if i == 4:
                xs = xs - 273.15
            cur = unscale(x_ref)[0][i]
            reach = [blo[i], bhi[i]]
            reach = [LOW[i] + v * (HIGH[i] - LOW[i]) for v in reach]
            if i == 4:
                cur, reach = C(cur), [C(reach[0]), C(reach[1])]
            out["knobs"].append(dict(knob=KNOB_KEYS[i], name=KNOB_NAMES[i], unit=KNOB_UNITS[i],
                                     x=xs.round(2).tolist(), mu=[None if np.isnan(v) else rnd(v, 2) for v in mu],
                                     sd=[rnd(v, 2) for v in sd], cur=rnd(cur, 2), reach=[rnd(reach[0], 2), rnd(reach[1], 2)],
                                     fixed=i in adv.fixed))
        return out

    # ------------------------------------------------------------------ optional: profit vs selectivity
    def tradeoff(self, b=None):
        """The profit vs selectivity trade-off curve of the advisor as last fitted (smart/pareto.py).
        Optional: nothing else on the page uses it, and it changes nothing in the advice."""
        if not self.model_lock.acquire(blocking=False):
            raise ValueError("The advisor is still working on the previous request. Wait for it to finish.")
        try:
            with self.lock:
                if self.analysis is None or getattr(self, "_adv", None) is None:
                    raise ValueError("Get advice first: the curve is drawn from the model the advice was based on.")
                an, rev, adv = self.analysis, self.rev, self._adv
            res = finite(pareto_tradeoff(adv, n_points=12, seed=self.seed))
            for pt in res["points"]:
                pt["T_C"] = rnd(pt.get("T_C"), 0)
            with self.lock:
                if self.rev != rev or self.analysis is not an:
                    raise ValueError("The runs or settings changed meanwhile. Get advice again, then ask for the curve.")
                self.tradeoff_res = res
            return dict(tradeoff=res)
        finally:
            self.model_lock.release()

    def tradeoff_aim(self, b):
        """'Aim for this point': set the minimum selectivity that makes the advisor look for the best
        profit at that purity (the other specs are kept).  The advice must be asked for again."""
        with self.lock:
            res = self.tradeoff_res
            if res is None:
                raise ValueError("Show the trade-off curve first.")
            i = int(b.get("i", -1))
            if not 0 <= i < len(res["points"]):
                raise ValueError("no such point on the curve")
            spec = spec_for_point(res["points"][i], spec=self.spec)
        spec["S_C"] = float(np.clip(round(spec["S_C"], 4), 1e-4, 1.0))
        return self.settings(dict(spec=spec))

    # ------------------------------------------------------------------ the virtual reactor
    def simulate(self, b):
        """Run the suggested next run on the virtual reactor and add it to the table."""
        if self.analysis is None:
            self.analyse()
        with self.lock:
            x = np.array(self.analysis["x_next"])
            W = self.runs[-1]["W"]             # the bed that is loaded, as the advice assumed
            self._virtual_run(x, W)
            self._invalidate()
        return self.state()

    def _virtual_run(self, x, W, **marks):
        """One run of the virtual reactor at scaled settings x, added to the table (call under self.lock)."""
        vr = self.reactor(W)
        fresh = bool(self.fresh_next and self.runs)
        if fresh:
            vr.ln_activity, vr.t_on_stream = 0.0, 0.0          # the new bed
        r = vr.run(x, hours=self.runs[-1].get("hours", HOURS_PER_RUN))
        P, VA, VB, VI, T = unscale(x)[0]
        self.runs.append(dict(P=P, VA=VA, VB=VB, VI=VI, T=T, W=W, hours=r["hours"], gc=r["gc"].tolist(),
                              source="virtual", activity=r["activity"], fresh=fresh, **marks))
        self.fresh_next = False

    # ------------------------------------------------------------------ the catalyst: time on stream, check runs, a fresh bed
    def tos_rows(self):
        """Hours on stream of the bed before every run, the hours before the NEXT run, and whether a fresh
        bed was loaded part-way through the log (the clock then starts again there)."""
        t, tos, restarted = 0.0, [], False
        for i, r in enumerate(self.runs):
            if i and r.get("fresh"):
                t, restarted = 0.0, True
            tos.append(t)
            t += r.get("hours", HOURS_PER_RUN)
        if self.fresh_next and self.runs:
            t, restarted = 0.0, True
        return np.array(tos, float), float(t), restarted

    def beds(self):
        """The number of the bed (from 0) every run was done on."""
        b, out = 0, []
        for i, r in enumerate(self.runs):
            if i and r.get("fresh"):
                b += 1
            out.append(b)
        return out

    def _check_target(self):
        """Index of the run a check run repeats: the first run of the bed that is loaded (None until that
        bed has two runs, since a repeat straight after the original shows nothing)."""
        if self.fresh_next or len(self.runs) < 2:
            return None
        beds = self.beds()
        first = beds.index(beds[-1])
        return first if len(beds) - first >= 2 else None

    def check_pairs(self, tol=0.02, gap=2):
        """Runs that repeat an earlier run of the same bed (every knob within tol of its range, at least
        `gap` runs later): the operator's check runs.  For each pair: the two conversions of A and the
        activity ratio they imply, ln(1 - X_later) / ln(1 - X_first): exact for a first-order reaction,
        a fair guide otherwise.  It needs no model, so it is shown before any advice is asked for."""
        if len(self.runs) < 3:
            return []
        phys6, _ = self.arrays()
        z = (phys6[:, :5] - LOW) / (HIGH - LOW)
        XA = self.kpis()[1]
        tos, beds, out = self.tos_rows()[0], self.beds(), []
        for j in range(gap, len(z)):
            for i in range(0, j - gap + 1):
                if beds[i] == beds[j] and abs(phys6[i, 5] - phys6[j, 5]) < 1e-9 and np.max(np.abs(z[i] - z[j])) <= tol:
                    ok = 0.005 < XA[i] < 0.995 and 0.005 < XA[j] < 0.995
                    ratio = float(np.log(1 - XA[j]) / np.log(1 - XA[i])) if ok else None
                    out.append(dict(first=i + 1, repeat=j + 1, hours=rnd(tos[j] - tos[i], 1), XA_first=rnd(XA[i], 4),
                                    XA_repeat=rnd(XA[j], 4), ratio=rnd(ratio, 3)))
                    break
        return out

    def catalyst_state(self):
        """What is known about the bed without any model: its hours on stream, the check runs, the next check."""
        n = len(self.runs)
        tos, t_now, _ = self.tos_rows()
        beds, pairs = self.beds(), self.check_pairs()
        cur = (beds[-1] if n else 0) + (1 if self.fresh_next and n else 0)
        n_bed = sum(1 for b in beds if b == cur)
        checks = [q["repeat"] for q in pairs if beds[q["repeat"] - 1] == cur]
        since = n - max(checks) if checks else n_bed
        i = self._check_target()
        target = None
        if i is not None:
            r = self.runs[i]
            target = dict(run=i + 1, **user_row([r["P"], r["VA"], r["VB"], r["VI"], r["T"]]), W=rnd(r["W"], 3),
                          hours=rnd(self.runs[-1].get("hours", HOURS_PER_RUN), 2))
        truth = None
        if self.truth_known() and all(r.get("activity") is not None for r in self.runs):
            now = 1.0 if self.fresh_next else (self.vr.activity() if self.vr is not None else None)
            truth = dict(now=rnd(now, 4), runs=[rnd(r["activity"], 4) for r in self.runs])
        return dict(bed=cur + 1, fresh_next=bool(self.fresh_next and n), t_now=rnd(t_now, 1), tos=[rnd(v, 1) for v in tos],
                    beds=[b + 1 for b in beds], pairs=pairs, n_bed=n_bed, since_check=since,
                    check_due=bool(i is not None and since >= CHECK_EVERY), check_run=target, check_every=CHECK_EVERY,
                    change_cost=self.change_cost, change_hours=self.change_hours, min_activity=self.min_activity,
                    truth=truth, deactivation=self.deactivation, deact_order=self.deact_order, virtual=bool(n and self.truth_known()))

    def catalyst(self, b):
        """A fresh bed was loaded (action 'change', or 'undo'), and the three numbers of the when-to-change rule."""
        with self.lock:
            new = {}
            act = b.get("action")
            if act == "change":
                if not self.runs:
                    raise ValueError("There are no runs yet, so the bed is fresh already.")
                new["fresh_next"] = True
            elif act == "undo":
                new["fresh_next"] = False
            elif act is not None:
                raise ValueError("unknown action")
            if "change_cost" in b:
                v = b["change_cost"]
                new["change_cost"] = None if v in ("", None) else float(v)
                if new["change_cost"] is not None and new["change_cost"] < 0:
                    raise ValueError("the cost of a catalyst change cannot be negative")
            if "change_hours" in b:
                new["change_hours"] = float(b["change_hours"] or 0.0)
                if not 0 <= new["change_hours"] <= 10000:
                    raise ValueError("the hours lost for a catalyst change must be between 0 and 10000")
            if "min_activity" in b:
                new["min_activity"] = float(b["min_activity"])
                if not 5 <= new["min_activity"] <= 99:
                    raise ValueError("the lowest activity you accept must be between 5 and 99 %")
            for k, v in new.items():
                setattr(self, k, v)
            self._invalidate()
        return self.state()

    def check_run(self, b=None):
        """A check run on the virtual reactor: the first run of the bed, repeated.  What has changed since
        the first time is the catalyst, so the pair shows its ageing."""
        with self.lock:
            i = self._check_target()
            if i is None:
                raise ValueError("A check run repeats the first run of the bed, so the bed needs at least two runs first.")
            if not self.truth_known():
                raise ValueError(f"These are your own runs: repeat run {i + 1} on your reactor and add its GC reading.")
            r0 = self.runs[i]
            x = scale(np.array([[r0["P"], r0["VA"], r0["VB"], r0["VI"], r0["T"]]]))[0]
            self._virtual_run(x, r0["W"])
            self._invalidate()
        return self.state()

    def _health_block(self, adv, S, X, ib):
        """What the fitted model says about the activity of the bed, what the ageing costs at today's best
        settings, and when a fresh bed would pay (activity limit, and money when a change has a cost)."""
        kf = adv.kin
        tos, t_now, _ = self.tos_rows()
        hrs = float(np.median(self.hours_rows()))
        n = len(self.runs)
        d = kf.describe()
        need = MIN_RUNS["plain_decay"]
        out = dict(model=d["model"], has_replicates=bool(kf.has_replicates), t_now=rnd(t_now, 1), hours_per_run=rnd(hrs, 1),
                   min_runs=need, activity=None, loss=None, runs=None, curve=None, cost=None, threshold=None, change=None, advice=[])
        if "loss_per_day" not in d:
            if not kf.has_replicates:
                out.update(status="no_check", headline="Not known yet",
                           text="Ageing can only be told apart from the chemistry by repeating a run: if the same settings "
                                "give less conversion later, the catalyst has changed. No run has been repeated yet.")
            elif n < need:
                out.update(status="early", headline="Too early to say",
                           text=f"A run has been repeated, but the model needs at least {need} runs before it will separate "
                                f"ageing from the rate constants. The check runs below show what the repeat says by itself.")
            else:
                out.update(status="steady", headline="No ageing seen",
                           text=f"The repeated run agrees with the first time within what the GC's error and the rate laws "
                                f"allow, over {t_now:,.0f} h on stream. The advice treats the catalyst as stable.")
            return out
        parts = kf.split(kf.samples(400, np.random.default_rng(1)))
        dd = parts["d"]                                                        # first loss rate of the activity, per hour
        qq = parts["q"] if "q" in parts else np.zeros_like(dd)                 # order of the ageing - 1 (0 = the same share every day)
        d_med, q_med = float(np.median(dd)), float(np.median(qq))
        order = d.get("order")
        a_now = [float(v[0]) for v in kf.activity([t_now])]
        a_runs = kf.activity(tos)
        out["activity"] = dict(now=rnd(100 * a_now[0], 1), lo=rnd(100 * a_now[1], 1), hi=rnd(100 * a_now[2], 1))
        out["loss"] = dict(per_day=rnd(100 * d["loss_per_day"], 2), lo=rnd(100 * d["loss_lo"], 2), hi=rnd(100 * d["loss_hi"], 2),
                           order=rnd(order, 2), order_lo=rnd(d.get("order_lo"), 2), order_hi=rnd(d.get("order_hi"), 2))
        out["runs"] = dict(a=(100 * a_runs[0]).round(2).tolist(), lo=(100 * a_runs[1]).round(2).tolist(),
                           hi=(100 * a_runs[2]).round(2).tolist())
        if d_med <= 0:
            out.update(status="breaking_in", headline="Still breaking in",
                       text=f"Activity is rising about {-100 * d['loss_per_day']:.1f} % per day on stream. "
                            f"The advice allows for it; nothing to do.")
            return out
        pace = (f"The catalyst aged fast at first and is ageing more slowly now: it lost about {100 * d['loss_per_day']:.1f} % of its "
                f"activity in its first day, and the loss has been slowing since (order of the ageing about {order:.1f}, likely "
                f"{d['order_lo']:.1f} to {d['order_hi']:.1f}; 1 would be the same share every day)." if order is not None and order > 1.15
                else f"The catalyst is losing about {100 * d['loss_per_day']:.1f} % of its activity per day on stream "
                     f"(likely {100 * d['loss_lo']:.1f} to {100 * d['loss_hi']:.1f} %).")
        out.update(status="ageing", headline=f"About {100 * a_now[0]:.0f} % of a fresh bed",
                   text=pace + f" After {t_now:,.0f} h it is at about {100 * a_now[0]:.0f} % of a fresh bed (likely "
                               f"{100 * a_now[1]:.0f} to {100 * a_now[2]:.0f} %). Every prediction and the next suggestion already allow for it.")
        a_min = self.min_activity / 100.0
        t_all = time_to_activity(a_min, dd, qq)                                # one per plausible chemistry; inf = never
        cap = 2000.0 * hrs
        t_thr = float(min(np.median(t_all), cap))
        horizon = float(min(max(2.0 * t_now, 1.25 * t_thr, 10.0 * hrs), 2000.0 * hrs))
        tg = np.linspace(0.0, horizon, 61)
        am, al, ah = kf.activity(tg)
        out["curve"] = dict(t=tg.round(1).tolist(), a=(100 * am).round(2).tolist(), lo=(100 * al).round(2).tolist(),
                            hi=(100 * ah).round(2).tolist())
        left = t_thr - t_now
        left_lo, left_hi = (float(min(v, cap)) - t_now for v in np.percentile(t_all, [10, 90]))
        out["threshold"] = dict(pct=self.min_activity, hours=rnd(t_thr, 0), hours_left=rnd(left, 0),
                                runs_left=int(max(left, 0.0) // hrs), runs_left_lo=int(max(left_lo, 0.0) // hrs),
                                runs_left_hi=int(min(max(left_hi, 0.0) // hrs, 9999)), passed=bool(left <= 0))
        # the other reading: the same data fitted with the same share lost every day (the first law).  It reaches a
        # high limit later than the fitted order does (which loses fast at first) and a low limit earlier.
        d_first = None
        if order is not None:
            base_model = "decay" if kf.model == "decay_n" else "plain_decay"
            w = kf._warm.get(base_model)
            if w is not None:
                d_first = float(kf.split(np.atleast_2d(w), base_model)["d"][0])
        first_line = None
        if d_first is not None and d_first > 0:
            t_first = float(min(time_to_activity(a_min, d_first, 0.0), cap))
            out["curve"]["first_law"] = (100 * np.exp(ln_activity(d_first, 0.0, tg))).round(2).tolist()
            out["threshold"].update(hours_first_law=rnd(t_first, 0), runs_left_first_law=int(max(t_first - t_now, 0.0) // hrs))
            if abs(t_first - t_thr) > hrs:
                first_line = (f"The other reading: if it lost the same share every day instead (which fits your check runs less well), it "
                              f"would reach {self.min_activity:.0f} % after about {t_first:,.0f} h, "
                              + (f"{int(max(t_first - t_now, 0.0) // hrs)} more run(s) from now" if t_first > t_now else "which has passed")
                              + ". Expect the truth between the two: on virtual catalysts each reading was a few points off when the "
                                "other was the true one.")
        q = out["threshold"]
        limit_line = (f"It is already below the {self.min_activity:.0f} % you accept: plan the change of catalyst now." if left <= 0
                      else f"At this pace it reaches the {self.min_activity:.0f} % you accept after about {t_thr:,.0f} h on stream: "
                           f"about {q['runs_left']} more run(s) of {hrs:g} h (likely {q['runs_left_lo']} to {q['runs_left_hi']}).")
        cost_line = None
        # what the ageing costs at today's best settings, and the most profitable moment for a fresh bed
        xb = X[ib]
        t_low = float(time_to_activity(0.05, d_med, q_med))                    # down to about 5 % activity, at most 400 runs
        t_end = float(min(max(min(t_low, 400.0 * hrs), 2.0 * t_now, 10.0 * hrs), cap))
        tg2 = np.linspace(0.0, t_end, 241)
        mu = np.asarray(adv.predict(np.repeat(xb[None], len(tg2), 0), t=tg2)[0], float)
        p_fresh, p_now = float(mu[0]), float(np.interp(t_now, tg2, mu))
        out["cost"] = dict(fresh=rnd(p_fresh, 2), now=rnd(p_now, 2), per_hour=rnd(p_fresh - p_now, 2),
                           per_year=rnd((p_fresh - p_now) * self.hours, 0), run=ib + 1)
        if p_fresh - p_now > 0.005:
            cost_line = (f"At your best settings so far (run {ib + 1}) the bed now earns about {p_fresh - p_now:.2f} less per "
                         f"hour than a fresh one would: {(p_fresh - p_now) * self.hours:,.0f} over a year of {self.hours:,.0f} h.")
        if self.change_cost is None:
            out["advice"].append(limit_line)
            out["advice"].append("Enter what a change of catalyst costs to see the most profitable moment for it.")
        else:
            cum = np.concatenate([[0.0], np.cumsum(0.5 * (mu[1:] + mu[:-1]) * np.diff(tg2))])
            avg = (cum[1:] - self.change_cost) / (tg2[1:] + self.change_hours)       # money per hour over one whole cycle
            k = int(np.argmax(avg))
            tau = float(tg2[1:][k])
            never = k == len(avg) - 1
            out["change"] = dict(cost=self.change_cost, hours_down=self.change_hours, best_hours=rnd(tau, 0),
                                 best_runs=int(round(tau / hrs)), hours_left=rnd(tau - t_now, 0),
                                 runs_left=int(max(tau - t_now, 0.0) // hrs), avg=rnd(float(avg[k]), 2),
                                 activity_then=rnd(100 * float(np.exp(ln_activity(d_med, q_med, tau))), 0), now=bool(tau <= t_now), never=bool(never),
                                 t=tg2[1:].round(1).tolist()[::4], avg_curve=np.round(avg, 3).tolist()[::4])
            lead = (f"With a change costing {self.change_cost:,.0f} and {self.change_hours:g} h of lost production, ")
            if never:
                out["advice"].append(lead + "a fresh bed does not pay within the time looked at: keep this one.")
            elif tau <= t_now:
                out["advice"].append(lead + f"the most profitable moment to change was after about {tau:,.0f} h on stream "
                                            f"({out['change']['best_runs']} runs): that has passed, so change the catalyst now.")
            else:
                out["advice"].append(lead + f"the most profitable moment to change is after about {tau:,.0f} h on stream "
                                            f"({out['change']['best_runs']} runs, activity about {out['change']['activity_then']:.0f} %): "
                                            f"{out['change']['runs_left']} more run(s) from now. Changing earlier wastes catalyst; "
                                            f"later, the lost product costs more than the new bed.")
            if never or tau > t_now:
                out["advice"].append((f"Your own limit of {self.min_activity:.0f} % has been passed already. By the money alone it still "
                                      f"pays to run on; change now only if the limit is there for another reason."
                                      if left <= 0 else limit_line))
        if first_line:
            out["advice"].append(first_line)
        if cost_line:
            out["advice"].append(cost_line)
        if order is not None:
            out["advice"].append("How the ageing slows down is fitted from your check runs, so the forecast allows for it. Hotter "
                                 "runs and more A in the feed age a catalyst faster than the model knows: keep doing check runs.")
        else:
            n_rep = kf.most_repeats(physical(adv.X, adv.W))
            out["advice"].append("For now the model takes the same share of activity to be lost every day. Many real catalysts age "
                                 "fast at first and then more slowly (a public 162-day record shows it: see validation/); the "
                                 "forecast is then off, too early for a low activity limit and too late for a high one. "
                                 + (f"With {MIN_TIMES_FOR_ORDER - 1} check runs of the same run ({max(n_rep - 1, 0)} so far) the model "
                                    f"also fits how the ageing slows down. " if n_rep < MIN_TIMES_FOR_ORDER else
                                    "Your check runs do not show the ageing slowing down so far. ")
                                 + "Keep doing check runs.")
        return out

    # ------------------------------------------------------------------ heat of reaction, for the page
    def heat(self):
        """The heat report of the reaction in use (smart/blocks.heat_report), kept until the reaction changes."""
        key = self.chem_key()
        if self._heat is None or self._heat[0] != key:
            try:
                self._heat = (key, finite(Bk.check(self.network)["heat"]))
            except Exception:
                self._heat = (key, None)
        return self._heat[1]

    # ------------------------------------------------------------------ what the model takes into account
    def features(self):
        """Every piece of physics and of reactor practice the advisor uses, with what it is doing in THIS
        campaign.  state: 'on' = in use now, 'wait' = ready but needs data or a setting, 'off' = does not
        apply to this reaction or advisor version."""
        an = self.analysis
        base = self._base()
        ch = an["chemistry"] if an else None
        n = len(self.runs)
        out = []

        def add(key, name, state, fact, where, how):
            out.append(dict(key=key, name=name, state=state, fact=fact, where=where, how=how))

        cards = self.cards()
        add("balance", "Mass balance", "on",
            f"{len(cards)} reaction(s) between {len(base.species) - 1} species and the inert: nothing is created or lost.",
            "#reaction", "Every prediction obeys the reactions you built: what goes in comes out as product, by-product or unreacted feed.")
        if ch:
            j0 = next((j for j, r in enumerate(ch["reactions"]) if r["role"].startswith("wanted")), 0)
            r0 = ch["reactions"][j0]
            add("kinetics", "Rate laws and temperature", "on",
                f"Fitted to your {n} runs. {r0['name']}: activation energy {r0['Ea']:.0f} kJ/mol (likely {r0['Ea_lo']:.0f} to {r0['Ea_hi']:.0f}).",
                "#learned", "Reaction speeds follow rate laws with an Arrhenius temperature dependence. One GC reading teaches every reaction at once.")
        else:
            add("kinetics", "Rate laws and temperature", "wait", "Fitted as soon as you ask for advice (3 runs or more).",
                "#learned", "Reaction speeds follow rate laws with an Arrhenius temperature dependence. One GC reading teaches every reaction at once.")
        heat = self.heat()
        hb = (heat or {}).get("blocks") or []
        rev = [b for b in hb if b["reversible"]]
        if rev:
            b = rev[0]
            fact = f"{b['equation']} {b['word']} ({b['dH_kJ']:+.0f} kJ/mol) and runs both ways"
            fact += (f": above about {b['T90_C']:.0f} °C less than 90 % can react, whatever the catalyst." if b.get("T90_C") is not None
                     else ": its equilibrium sets a ceiling the advisor does not try to beat.")
        elif hb:
            exo = sum(1 for b in hb if b["word"] == "gives off heat")
            endo = sum(1 for b in hb if b["word"] == "takes in heat")
            fact = (f"{exo} reaction(s) give off heat and {endo} take it in. None runs both ways here, so the heats are used "
                    f"for the temperature rise only.")
        else:
            fact = "Set for every block of the reaction."
        add("heat", "Heat of reaction and equilibrium", "on" if hb else "wait", fact, "#rx-heat",
            "Each reaction gives off or takes in heat. For a reaction that runs both ways the heat fixes how its equilibrium "
            "moves with temperature (van 't Hoff), a limit no catalyst can beat.")
        dT = self.kpis()[3] if n else []
        lim = self.spec.get("dT_ad")
        top = f"Highest so far: {max(dT):.0f} K if no heat were removed. " if dT else ""
        add("rise", "Temperature rise in the bed", "on" if lim else "wait",
            top + (f"Only runs likely to stay under your limit of {lim:g} K are suggested." if lim
                   else "No limit set: give one under 'Goals and limits' and the advisor keeps to it, with inert if needed."),
            "#runs", "From the heats of reaction and each GC reading the model works out how much the gas would heat up with "
                     "no cooling: the hot-spot risk an isothermal model cannot see.")
        if ch and ch.get("K_C") is not None:
            add("inhibition", "Product blocking the catalyst", "on",
                f"Seen in your runs: the rates halve at about {1 / max(ch['K_C'], 1e-9):.1f} bar of product.", "#learned",
                "The model tests whether the product slows the reactions by sitting on the catalyst sites, and how that changes with temperature.")
        else:
            add("inhibition", "Product blocking the catalyst", "wait",
                "Not seen in your runs so far." if ch else "Looked for once there are 4 runs.", "#learned",
                "The model tests whether the product slows the reactions by sitting on the catalyst sites, and how that changes with temperature.")
        he = an["health"] if an else None
        how_age = ("A repeated run shows whether the catalyst has lost activity. The model then fits the loss per day and, with "
                   "three check runs or more, how the ageing slows down; it allows for it in every prediction and says when a "
                   "fresh bed would pay.")
        if he and he["status"] == "ageing":
            slowing = he["loss"].get("order") is not None and he["loss"]["order"] > 1.15
            add("ageing", "Catalyst ageing", "on",
                (f"Aged fast at first and is slowing down (order {he['loss']['order']:.1f}): " if slowing
                 else f"Losing about {he['loss']['per_day']:.1f} % a day: ") + f"now at about {he['activity']['now']:.0f} % of a fresh bed.",
                "#health", how_age)
        elif he and he["status"] in ("steady", "breaking_in"):
            add("ageing", "Catalyst ageing", "on", he["headline"] + f" over {he['t_now']:,.0f} h on stream.", "#health", how_age)
        else:
            add("ageing", "Catalyst ageing", "wait", "Needs a check run: repeat the first run of the bed.", "#health", how_age)
        names = {"none": "physics alone", "gp": "Gaussian process", "nn": "neural networks", "direct": "neural network on its own"}
        how_corr = ("Where your runs disagree with the physics, a correction is learned from the difference. v6 and v7 let "
                    "several learners compete and trust each by how well it predicts runs it has not seen.")
        if ch and ch.get("weights"):
            add("correction", "Learning what the physics misses", "on",
                "Say of each learner: " + ", ".join(f"{names.get(k, k)} {100 * v:.0f} %" for k, v in ch["weights"].items()) + ".",
                "#learned", how_corr)
        elif ch:
            add("correction", "Learning what the physics misses", "on",
                "A Gaussian process corrects the physics where your runs disagree with it (v5).", "#learned", how_corr)
        else:
            add("correction", "Learning what the physics misses", "wait", "Starts with the first advice.", "#learned", how_corr)
        how_rep = ("After every run v7 asks whether its reactions still explain the GC readings and, on strong evidence, "
                   "adds, removes or replaces one reaction.")
        if self.version != "v7":
            add("repair", "Checking the reactions themselves", "off", f"Not in {self.version}: choose v7 under Advisor.", "#learned", how_rep)
        elif self.system == "custom":
            add("repair", "Checking the reactions themselves", "off",
                "Works with the two ready-made networks only; a reaction you built is taken as you built it.", "#learned", how_rep)
        elif ch and ch.get("network"):
            nw = ch["network"]
            add("repair", "Checking the reactions themselves", "on",
                (f"Changed {len(nw['revisions'])} time(s) in this campaign. " if nw["revisions"] else "") + (nw.get("check") or "Checked after every run."),
                "#learned", how_rep)
        else:
            add("repair", "Checking the reactions themselves", "wait", "Checked each time you ask for advice.", "#learned", how_rep)
        lumped = self.custom["lumped"] if self.system == "custom" else []
        add("hidden", "Intermediates the GC cannot see", "on" if lumped else "off",
            lumped[0] if lumped else "This reaction has none.", "#reaction",
            "An intermediate that reacts away before the outlet is folded into the steps around it, so the model never needs a reading of it.")
        add("operation", "How a real reactor is run", "on",
            f"Catalyst fixed at {self.wcat:g} g, never a knob. Each knob moves at most one step per run, the feed stays above "
            f"{MIN_TOTAL_FLOW:g} mL/min for the GC, and the inert flow is a knob of its own.", "#runs",
            "Suggestions are runs an operator can really do next: one allowed step from the last run, inside the safe box.")
        add("money", "Profit, not just yield", "on",
            "Product value minus the cost of feed, inert, compression, catalyst and disposal of by-products, per hour."
            + (f" Best run so far: {max(self.kpis()[0]):.1f} per hour." if n else ""), "#advice",
            "The advisor steers by money per hour, so it will give up some conversion when the by-products cost more than the extra product earns.")
        sp = []
        if self.spec.get("S_C"):
            sp.append(f"selectivity at least {self.spec['S_C']:g}")
        if lim:
            sp.append(f"temperature rise at most {lim:g} K")
        add("specs", "Product and safety limits", "on" if sp else "wait",
            ("Kept to: " + " and ".join(sp) + ".") if sp else "None set (optional).", "#advice",
            "Only runs likely to meet your limits are suggested, judged over all the versions of the chemistry that fit your runs.")
        how_plan = ("The advisor rolls its model several runs forward: a step that earns little now is taken when it opens a better "
                    "region and there are enough runs left to cash it in.")
        if an:
            pl = an["plan"]
            add("planner", "Planning several runs ahead", "on",
                f"{self.remaining} run(s) left. The best point the model sees is {pl['steps_away']} step(s) from your last run.", "#advice", how_plan)
            nx = an["next"]
            add("uncertainty", "Honest error bars", "on",
                f"The next run is expected to earn {nx['pred']:.1f} per hour (likely {nx['lo']:.1f} to {nx['hi']:.1f}).", "#advice",
                "Every prediction comes with a range, from the chemistries that fit your runs and the GC's own error, checked against the advisor's past misses.")
        else:
            add("planner", "Planning several runs ahead", "wait", f"{self.remaining} run(s) left to plan with.", "#advice", how_plan)
            add("uncertainty", "Honest error bars", "wait", "Shown with every piece of advice.", "#advice",
                "Every prediction comes with a range, from the chemistries that fit your runs and the GC's own error, checked against the advisor's past misses.")
        return out

    # ------------------------------------------------------------------ exports
    def export_log(self):
        species = self.species()
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["run"] + LOG_COLS + [f"gc_{s}" for s in species] + ["hours_h", "fresh_bed"])
        for i, r in enumerate(self.runs, 1):
            w.writerow([i, r["P"], r["VA"], r["VB"], r["VI"], round(C(r["T"]), 2), r["W"]] + [round(v, 5) for v in r["gc"]]
                       + [round(r.get("hours", HOURS_PER_RUN), 2), int(bool(i > 1 and r.get("fresh")))])
        return buf.getvalue()

    def export_next(self):
        if self.analysis is None:
            raise ValueError("get advice first")
        nx = self.analysis["next"]
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(LOG_COLS + ["expected_profit_per_h", "low", "high"])
        w.writerow([nx["P"], nx["VA"], nx["VB"], nx["VI"], nx["T"], self.runs[-1]["W"], nx["pred"], nx["lo"], nx["hi"]])
        return buf.getvalue()

# =================================================================================== the reaction finder
FINDER_EXAMPLES = [
    dict(file="mystery_noisy.csv", answer="mystery_reactions.txt", mode="discover",
         title="Mystery reactions, with GC noise",
         text="30 runs of a kinetic study, calculated from three reactions that are not the built-in ones, with the "
              "GC's noise added. Press 'Find the reactions' (about 1-2 minutes) and compare with the answer."),
    dict(file="mystery_exact.csv", answer="mystery_reactions.txt", mode="discover",
         title="Mystery reactions, exact",
         text="The same 30 runs calculated exactly from the reactions (no noise)."),
    dict(file="complex_noisy.csv", answer="candidates_truth.txt", mode="rank",
         title="Complex network, with GC noise",
         text="30 runs calculated from A + B ⇌ C, C + B → E, A → D with GC noise. Rank the four example candidates "
              "(the true network, one quite close, one relatively the same, one very different)."),
    dict(file="complex_exact.csv", answer="candidates_truth.txt", mode="rank",
         title="Complex network, exact",
         text="The same 30 runs calculated exactly (no noise)."),
    dict(file="complex_real.csv", answer="candidates_truth.txt", mode="rank",
         title="Complex network on the virtual 'real' reactor",
         text="The same 30 runs measured on the virtual reactor: product and reactant block catalyst sites (physics "
              "the plain rate laws do not have), plus GC noise."),
    dict(file="complex_short_campaign.csv", answer="candidates_truth.txt", mode="rank",
         title="Start of a campaign: only 8 runs",
         text="The 5 screening runs plus 3 step-limited runs on the virtual reactor. Ranking the candidates takes "
              "about 10 s; the automatic search may need several new starts here (minutes)."),
    dict(file="zero_order_noisy.csv", answer="candidates_close.txt", mode="discover",
         title="A rate law that does not follow its equation",
         text="30 runs where the over-reaction C + B → E runs at r = k P_C (zero order in B), with GC noise. "
              "Can the automatic search find the order? (2-3 minutes)"),
]
# The showcase (make_finder_showcase.py): one network, eight ways to make the job harder, with what the finder
# returned for each, good or bad, in examples/discovery/showcase/finder_showcase.xlsx.
SHOWCASE = [
    ("clean", "A designed kinetic study", "30 runs over the whole window, normal GC noise. The finder found the true "
     "network (about 1.5 minutes)."),
    ("few_runs", "Start of a campaign (8 runs)", "The 5 screening runs and 3 step-limited runs. The finder found the true "
     "network (under a minute)."),
    ("noisy_gc", "A GC 5x noisier than assumed", "The finder found the three true reactions plus an extra one that only "
     "explains scatter, and says nothing fits within the noise (about 6 minutes)."),
    ("one_temperature", "Every run at 300 C", "The finder found the true reactions, but activation energies cannot be "
     "measured at one temperature, and it says so (seconds)."),
    ("weak_reaction", "A weak side reaction", "D stays below 0.4 mol-%. The finder chose another reaction that makes D; "
     "the data cannot tell it from the true one (under a minute)."),
    ("half_order", "A rate law of order 0.5", "Outside the orders the search tries (0, 1, 2). It returns a wrong network "
     "and says it does not fit; rank the answer file as a candidate to see the truth fit (about 5 minutes)."),
    ("ageing", "A catalyst that ages", "Half the activity lost over the 30 runs. No network fits and the finder says so; "
     "this search can run past the time limit (15 minutes or more)."),
    ("two_routes", "Two routes to the same product", "D made from A directly and from C. The finder separated the two "
     "routes (seconds)."),
]
FINDER_EXAMPLES += [dict(file=f"showcase/{k}.csv", answer=f"showcase/{k}_answer.txt", mode="discover",
                         title=f"Showcase {i}: {t}", text=x) for i, (k, t, x) in enumerate(SHOWCASE, 1)]
FINDER_CANDIDATES = [
    dict(key="truth", file="candidates_truth.txt", name="True network"),
    dict(key="close", file="candidates_close.txt", name="Quite close"),
    dict(key="similar", file="candidates_similar.txt", name="Relatively the same"),
    dict(key="far", file="candidates_far.txt", name="Very different"),
]
FINDER_MAX_SECONDS = 900.0              # longest automatic search the page waits for


def _finder_child():
    """The reaction finder in a process of its own (started by Finder._run as
    'python -c "import reactor_ui; reactor_ui._finder_child()"'): the job arrives pickled on stdin;
    progress lines and the result go back as one JSON object per line on stdout.  A plain child
    process rather than multiprocessing, which on Windows would re-run the script that started
    the server (or a test) inside the child."""
    import pickle
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    warnings.filterwarnings("ignore")
    out = sys.stdout
    sys.stdout = sys.stderr                     # nothing but the protocol on the real stdout

    def send(obj):
        out.write(json.dumps(finite(obj)) + "\n")
        out.flush()

    try:
        mode, data, cands, start, max_seconds = pickle.load(sys.stdin.buffer)
        progress = lambda info: send(dict(log=[float(info.get("elapsed_s", 0.0)), str(info.get("message", ""))]))
        if mode == "rank":
            res = D.rank_candidates([(name, D.parse_network(text)) for name, text in cands], data, progress=progress)
        else:
            res = D.discover(data, start=start, progress=progress, max_seconds=max_seconds)
        send(dict(done=res))
    except ValueError as e:
        send(dict(error=str(e)))
    except Exception as e:
        send(dict(error=f"{type(e).__name__}: {e}"))


def _pretty(lines):
    return [ln.replace("<=>", "⇌").replace("->", "→") for ln in lines]


class Finder:
    """Runs the reaction finder (smart/discovery.py) in the background for the page: one job at a
    time, with its progress messages, so a search of a minute or two does not block the page."""

    def __init__(self, campaign):
        self.camp = campaign
        self.lock = threading.Lock()
        self.run_lock = threading.Lock()       # one next-run search at a time
        self.job = None
        self.n = 0

    # ------------------------------------------------------------------ inputs
    def examples(self, b=None):
        ex = []
        for e in FINDER_EXAMPLES:
            fp = os.path.join(EX_DIR, e["file"])
            if os.path.isfile(fp):
                ex.append(dict(file=e["file"], title=e["title"], text=e["text"], mode=e["mode"]))
        cands = []
        for c in FINDER_CANDIDATES:
            fp = os.path.join(EX_DIR, c["file"])
            if os.path.isfile(fp):
                with open(fp, encoding="utf-8") as fh:
                    cands.append(dict(key=c["key"], name=c["name"], text=fh.read().strip()))
        return dict(examples=ex, candidates=cands, max_seconds=FINDER_MAX_SECONDS)

    def example_file(self, name):
        """The text of one example file, by its name (with or without its folder, e.g. 'showcase/clean.csv' or
        'clean.csv'); only the files listed above are served."""
        known = {os.path.basename(p): p for p in [e["file"] for e in FINDER_EXAMPLES] + [e["answer"] for e in FINDER_EXAMPLES]
                 + [c["file"] for c in FINDER_CANDIDATES] + ["mystery_reactions.txt"]}
        rel = known.get(os.path.basename(str(name)))
        if rel is None or str(name) not in (rel, os.path.basename(rel)):
            raise ValueError("no such example file")
        with open(os.path.join(EX_DIR, rel), encoding="utf-8") as fh:
            return fh.read()

    def _data(self, b):
        src = b.get("source", "example")
        if src == "example":
            e = next((e for e in FINDER_EXAMPLES if e["file"] == b.get("example")), None)
            if e is None:
                raise ValueError("choose one of the example files")
            return D.load_data(os.path.join(EX_DIR, e["file"])), e["title"], e
        if src == "upload":
            text = b.get("text") or ""
            if not text.strip():
                raise ValueError("the uploaded file is empty")
            return D.load_data(text), b.get("name") or "your file", None
        if src == "runs":
            with self.camp.lock:
                n = len(self.camp.runs)
                if n < 3:
                    raise ValueError("there are fewer than 3 runs in the table: load or type some runs first")
                other = [sp for sp in self.camp.species() if sp not in D.SPECIES_TABLE]
                if other:
                    raise ValueError(f"The reaction finder works with the species A to E; the reaction in use also has "
                                     f"{', '.join(other)}. Use the Mechanism builder below for these runs: it reads any species.")
                text = self.camp.export_log()
                a_spec = self.camp.a_spec
            return D.load_data(text, a_spec=a_spec), f"the {n} runs in the table", None
        raise ValueError("unknown data source")

    @staticmethod
    def _network(text, name):
        try:
            net = D.parse_network(text)
        except ValueError as e:                # ReactionError is a ValueError: say which candidate
            raise ValueError(f"'{name}': {e}") from None
        if not net:
            raise ValueError(f"'{name}' has no reactions")
        return net

    # ------------------------------------------------------------------ the job
    def start(self, b):
        mode = b.get("mode")
        if mode not in ("discover", "rank"):
            raise ValueError("choose 'find the reactions' or 'rank candidates'")
        data, label, ex = self._data(b)
        cands, start = [], None
        if mode == "rank":
            seen = set()
            for i, c in enumerate(b.get("candidates") or [], 1):
                text = (c.get("text") or "").strip()
                if not text:
                    continue
                name = (c.get("name") or "").strip() or f"candidate {i}"
                while name in seen:
                    name += " (2)"
                seen.add(name)
                self._network(text, name)              # a typing error shows now, not in the background
                cands.append((name, text))
            if not cands:
                raise ValueError("type at least one candidate network (one reaction per line, e.g. A + B <=> C)")
        elif (b.get("start") or "").strip():
            self._network(b["start"], "the network to repair")
            start = b["start"]
        with self.lock:
            if self.job is not None and self.job["status"] == "running":
                raise ValueError("The reaction finder is still working on the previous request: wait, or press Stop.")
            self.n += 1
            job = dict(id=self.n, mode=mode, status="running", log=[], started=time.time(), finished=None,
                       label=label, n_runs=int(len(data["gc"])), result=None, error=None, cancel=False,
                       repair=start is not None, example=ex["file"] if ex else None)
            self.job = job
        in_background(self._run_inline if BROWSER else self._run, job, data, cands, start, ex)
        return self.status()

    def _run_inline(self, job, data, cands, start, ex):
        """The browser version has no processes: the same search as _finder_child, in this thread, with its progress
        handed to the page as it goes.  Stop cannot interrupt it there (FINDER_MAX_SECONDS is short instead)."""
        def progress(info):
            with self.lock:
                job["log"].append(dict(t=round(float(info.get("elapsed_s", 0.0)), 1), msg=str(info.get("message", ""))))
                del job["log"][:-300]
            push("/api/finder/status", self.status)

        def finish(**kw):
            with self.lock:
                job.update(finished=time.time(), **kw)
            push("/api/finder/status", self.status)

        try:
            if job["mode"] == "rank":
                res = D.rank_candidates([(name, D.parse_network(text)) for name, text in cands], data, progress=progress)
            else:
                res = D.discover(data, start=start, progress=progress, max_seconds=FINDER_MAX_SECONDS)
            res = json.loads(json.dumps(finite(res)))         # exactly what the child process would have sent
            finish(status="done", result=self._view(res, data, job["mode"], ex), raw=res, data=data)
        except ValueError as e:
            finish(status="error", error=str(e))
        except Exception as e:
            finish(status="error", error=f"{type(e).__name__}: {e}")

    def _run(self, job, data, cands, start, ex):
        """Runs the search in a separate process (_finder_child), so that it neither slows the
        advice (Python runs one thread at a time) nor has to be waited for when Stop is pressed."""
        import pickle
        import subprocess

        def finish(**kw):
            with self.lock:
                job.update(finished=time.time(), **kw)

        proc = None
        try:
            here = os.path.dirname(os.path.abspath(__file__))
            proc = subprocess.Popen([sys.executable, "-c", f"import sys; sys.path.insert(0, {here!r}); "
                                     "import reactor_ui; reactor_ui._finder_child()"],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=here)
            with self.lock:
                job["proc"] = proc
                cancelled = job["cancel"]
            if cancelled:
                proc.kill()
            proc.stdin.write(pickle.dumps((job["mode"], data, cands, start, FINDER_MAX_SECONDS)))
            proc.stdin.close()
            for line in proc.stdout:
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if "log" in msg:
                    with self.lock:
                        job["log"].append(dict(t=round(msg["log"][0], 1), msg=msg["log"][1]))
                        del job["log"][:-300]
                elif "done" in msg:
                    res = msg["done"]
                    return finish(status="done", result=self._view(res, data, job["mode"], ex), raw=res, data=data)
                elif "error" in msg:
                    return finish(status="error", error=msg["error"])
            if job["cancel"]:
                return finish(status="stopped", error="Stopped.")
            finish(status="error", error="the reaction finder stopped unexpectedly")
        except Exception as e:                  # keep the page alive whatever happens
            if job["cancel"]:
                return finish(status="stopped", error="Stopped.")
            finish(status="error", error=f"{type(e).__name__}: {e}")
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill()

    def stop(self, b=None):
        with self.lock:
            j = self.job
            if j is not None and j["status"] == "running":
                j["cancel"] = True
                if j.get("proc") is not None:
                    j["proc"].kill()          # the reading thread then sees the end of the output
        return self.status()

    def status(self, b=None):
        with self.lock:
            j = self.job
            if j is None:
                return dict(job=None)
            end = j["finished"] or time.time()
            pub = {k: v for k, v in j.items() if k not in ("raw", "data", "log", "cancel", "proc")}
            pub["log"] = list(j["log"][-12:])
            pub["elapsed"] = round(end - j["started"], 1)
            pub["stopping"] = bool(j["cancel"]) and j["status"] == "running"
            return dict(job=pub)

    # ------------------------------------------------------------------ what the page shows
    @staticmethod
    def _fit_view(f):
        keep = ("name", "rank", "equations", "reactions", "verdict", "x_noise", "bic", "delta_bic", "weight",
                "tied_with_best", "fits_noise", "model", "model_words", "n_params", "n_reactions", "unexplained",
                "not_made", "differs_by", "inhibition")
        out = {k: f.get(k) for k in keep if k in f}
        out["equations"] = _pretty(f.get("equations", []))
        out["miss"] = {sp: dict(x_noise=rnd(m["x_noise"], 2), mol_pct=rnd(m["mol_pct"], 3))
                       for sp, m in (f.get("miss") or {}).items()}
        out["rate_constants"] = [dict(reaction=r["reaction"].replace("<=>", "⇌").replace("->", "→"),
                                      rate_law=r["rate_law"], k=r["k_ref"], k_lo=r["k_ref_low"], k_hi=r["k_ref_high"],
                                      units=r["k_units"], Ea=rnd(r["Ea_kJ"], 1), Ea_sd=rnd(r["Ea_sd_kJ"], 1))
                                 for r in f.get("rate_constants", [])]
        return finite(out)

    def _view(self, res, data, mode, ex):
        fits = res["ranking"] if mode == "rank" else [res["best"]] + list(res.get("runners_up", []))
        best = fits[0]
        sp = list(data["species"][:-1])
        pred = np.asarray(best.get("predicted_gc") or np.zeros_like(data["gc"]))
        out = dict(mode=mode, networks=[self._fit_view(f) for f in fits[:8]], best=best["name"],
                   decided=bool(res.get("decided", True)), undecided=list(res.get("undecided", [])),
                   summary=list(res.get("summary", [])), cautions=list(res.get("cautions", [])),
                   notes=list(res.get("notes", [])), detected={k: rnd(v, 3) for k, v in (res.get("detected") or {}).items()},
                   n_runs=int(res.get("n_runs", len(data["gc"]))), n_settings=res.get("n_settings"),
                   seconds=rnd(res.get("seconds"), 1), n_fits=res.get("n_fits"), restarts=res.get("restarts"),
                   path=list(res.get("path", [])) if mode == "discover" else [],
                   stopped_early=bool(res.get("stopped_early", False)), complete=res.get("complete"),
                   parity=dict(species=sp, meas=np.asarray(data["gc"])[:, :len(sp)].round(5).tolist(),
                               pred=pred[:, :len(sp)].round(5).tolist()),
                   answer=None)
        if ex and ex.get("answer"):
            ans = D.read_network_file(os.path.join(EX_DIR, ex["answer"]))
            found = D.parse_network(best["reactions"]) if best.get("reactions") else []
            out["answer"] = dict(file=ex["answer"], equations=_pretty(D.format_network(ans)),
                                 match=bool(found) and D.network_key(found) == D.network_key(ans))
        return finite(out)

    def next_run(self, b):
        """The next run that would best tell the two best networks apart (discovery.discriminating_run)."""
        with self.lock:
            j = self.job
            if j is None or j["status"] != "done":
                raise ValueError("run the reaction finder first")
            raw, data = j["raw"], j["data"]
        n_nets = len(raw.get("ranking") or [raw.get("best")] + list(raw.get("runners_up", [])))
        if n_nets < 2:
            raise ValueError("there is only one network: give at least two candidates to compare")
        if not self.run_lock.acquire(blocking=False):
            raise ValueError("still working on the previous next-run search")
        try:
            step = bool(b.get("from_last"))
            nr = D.discriminating_run(raw, data, x_last=data["phys"][-1, :5] if step else None,
                                      max_step=np.array(self.camp.max_step, float) if step else None)
        finally:
            self.run_lock.release()
        keep = ("run", "networks", "predicted", "difference_x_noise", "separation", "separation_uncertain",
                "expected_bic_gap", "best_so_far", "step_limited", "message")
        return dict(next_run=finite({k: nr.get(k) for k in keep}))



class Builder:
    """The mechanism builder on the page (smart/mechanisms.py): reactions typed row by row with a
    mechanism type from a drop-down, any species names, intermediate steps with * sites.  Checks a
    mechanism, previews it at a set point, and fits / ranks saved mechanisms against a run log
    (in a background thread, with progress, because elementary steps can take minutes)."""

    def __init__(self, campaign):
        self.camp = campaign
        self.lock = threading.Lock()
        self.run_lock = threading.Lock()
        self.job = None
        self.n = 0

    def _fitted(self, name):
        with self.lock:
            j = self.job
            if j is None or j["status"] != "done":
                raise ValueError("fit and rank the list first")
            for f in j["fits"]:
                if f["name"] == name:
                    return f, j["data"]
        raise ValueError(f"no fitted mechanism called '{name}'")

    def analyse(self, b):
        """Rate analysis of a fitted mechanism at a set point (mechanisms.analyse)."""
        f, data = self._fitted(b.get("name"))
        k = b.get("knobs") or {}
        try:
            row = [float(k.get("P", 10)), float(k.get("VA", 20)), float(k.get("VB", 20)), float(k.get("VI", 10)),
                   K(k.get("T", 330)), float(b.get("wcat") or np.median(data["phys"][:, 5]))]
        except (TypeError, ValueError):
            raise ValueError("every knob needs a number") from None
        a = M.analyse(f["mechanism"], f["theta"], row, a_spec=data.get("a_spec", M.A_SPEC))
        r3 = lambda v: rnd(v, 3) if v is not None and np.isfinite(v) else None
        out = dict(name=f["name"], feed_A=a["feed_A"], product=a["product"], masi=a["masi"],
                   outlet=dict(y={s: rnd(100 * v, 3) for s, v in a["outlet"]["y"].items()},
                               conversion=r3(100 * a["outlet"]["conversion"]), selectivity=r3(100 * a["outlet"]["selectivity"]),
                               yield_=r3(100 * a["outlet"]["yield_"])),
                   orders=[{k2: (r3(v) if not isinstance(v, str) else v) for k2, v in o.items()} for o in a["orders"]],
                   Ea_app={k2: r3(v) for k2, v in a["Ea_app"].items()},
                   control=[{k2: (r3(v) if not isinstance(v, str) else v) for k2, v in c.items()} for c in a["control"]],
                   equilibrium=[dict(e, Q_over_K=r3(e["Q_over_K"])) for e in a["equilibrium"]],
                   coverages=[dict(name=c["name"], mid=rnd(c["mid"], 4), outlet=rnd(c["outlet"], 4)) for c in a["coverages"]])
        return dict(analysis=finite(out))

    def next_run(self, b):
        """The next run that would best tell the best-supported mechanisms apart."""
        with self.lock:
            j = self.job
            if j is None or j["status"] != "done":
                raise ValueError("fit and rank the list first")
            fits, data = j["fits"], j["data"]
        if len(fits) < 2:
            raise ValueError("there is only one mechanism: save at least two to compare")
        if not self.run_lock.acquire(blocking=False):
            raise ValueError("still working on the previous next-run search")
        try:
            nr = M.discriminating_run(fits, data, wide=bool(b.get("wide")), a_spec=data.get("a_spec", M.A_SPEC))
        finally:
            self.run_lock.release()
        nr["predicted"] = [{s: rnd(100 * v, 3) for s, v in p.items()} for p in nr["predicted"]]
        nr["run"] = {k: rnd(v, 2) for k, v in nr["run"].items()}
        nr["separation"] = rnd(nr["separation"], 2)
        return dict(next_run=finite(nr))

    def library(self, b=None):
        ex = []
        for e in MECH_EXAMPLES:
            if not os.path.isfile(os.path.join(MECH_DIR, e["file"])):
                continue
            cands = []
            for fn in sorted(os.listdir(MECH_DIR)):
                if fn.startswith(e["prefix"] + "_") and fn.endswith(".txt"):
                    with open(os.path.join(MECH_DIR, fn), encoding="utf-8") as fh:
                        txt = fh.read()
                    mech = M.parse_mechanism(txt, name=fn[len(e["prefix"]) + 1:-4])
                    cands.append(dict(name=mech.name, mechanism=mech.to_dict()))
            ex.append(dict(file=e["file"], title=e["title"], text=e["text"], candidates=cands))
        templates = [dict(key=t["key"], name=t["name"], about=t["about"],
                          mechanism=M.parse_mechanism(t["text"], name=t["name"]).to_dict()) for t in M.TEMPLATES]
        types = [dict(key=k, **v) for k, v in M.MECHANISMS.items()]
        return dict(types=types, templates=templates, examples=ex)

    def example_file(self, name):
        if name not in [e["file"] for e in MECH_EXAMPLES]:
            raise ValueError("no such example file")
        with open(os.path.join(MECH_DIR, name), encoding="utf-8") as fh:
            return fh.read()

    @staticmethod
    def _mech(d, label="the mechanism"):
        try:
            return M.mechanism_from_dict(d)
        except ValueError as e:
            raise ValueError(f"{label}: {e}") from None

    def check(self, b):
        m = self._mech(b.get("mechanism") or {})
        out = m.describe()
        out.update(feed_A=m.feed_A, feed_B=m.feed_B or "", product=m.product, text=m.text(),
                   gas=[s for s in m.gas], surface=list(m.surf), formulas=M.formulas_text(m.formulas))
        return dict(check=out)

    def preview(self, b):
        """Outlet composition at one set point with the starting-guess kinetics (or a fitted set)."""
        m = self._mech(b.get("mechanism") or {})
        k = b.get("knobs") or {}
        try:
            row = [float(k.get("P", 10)), float(k.get("VA", 20)), float(k.get("VB", 20)), float(k.get("VI", 10)),
                   K(k.get("T", 330)), float(b.get("wcat") or self.camp.wcat)]
        except (TypeError, ValueError):
            raise ValueError("every knob needs a number") from None
        theta = b.get("theta")
        theta = np.asarray(theta, float) if theta is not None and len(theta) == len(m.params) else None
        F, F0, cov = m.simulate(np.array([row]), theta, a_spec=float(b.get("a_spec") or self.camp.a_spec), coverages=True)
        if not np.isfinite(F).all():
            raise ValueError("the model gave no answer at this set point (the surface found no steady state)")
        y = F[0] / F[0].sum()
        X = 1 - F[0, m.iA] / F0[0, m.iA]
        return dict(preview=finite(dict(
            gas=[dict(name=s, y=rnd(100 * v, 3), measured=s in m.measured) for s, v in zip(m.gas, y)],
            surface=[dict(name=s, theta=rnd(v, 4)) for s, v in zip(m.surf, cov[0])],
            conversion=rnd(100 * X, 2), fitted=theta is not None)))

    def _data(self, b):
        src = b.get("source", "example")
        if src == "example":
            return M.load_log(self.example_file(b.get("example"))), b.get("example")
        if src == "upload":
            text = b.get("text") or ""
            if not text.strip():
                raise ValueError("the uploaded file is empty")
            return M.load_log(text), b.get("name") or "your file"
        if src == "runs":
            with self.camp.lock:
                n = len(self.camp.runs)
                if n < 3:
                    raise ValueError("there are fewer than 3 runs in the table")
                text, a_spec = self.camp.export_log(), self.camp.a_spec
            return M.load_log(text, a_spec=a_spec), f"the {n} runs in the table"
        raise ValueError("unknown data source")

    def start(self, b):
        cands = b.get("mechanisms") or []
        mechs, seen = [], set()
        for i, d in enumerate(cands, 1):
            name = (d.get("name") or "").strip() or f"mechanism {i}"
            while name in seen:
                name += " (2)"
            seen.add(name)
            d = dict(d, name=name)
            mechs.append(self._mech(d, f"'{name}'"))
        if not mechs:
            raise ValueError("save at least one mechanism to the list first")
        data, label = self._data(b)
        for mm in mechs:
            M.align(mm, data)                                   # data / mechanism mismatches show now
        with self.lock:
            if self.job is not None and self.job["status"] == "running":
                raise ValueError("still fitting the previous list: wait, or press Stop")
            self.n += 1
            job = dict(id=self.n, status="running", log=[], started=time.time(), finished=None, label=label,
                       n_runs=int(data["n"]), result=None, error=None, cancel=False, total=len(mechs))
            self.job = job
        in_background(self._run, job, mechs, data)
        return self.status()

    def _run(self, job, mechs, data):
        try:
            fits = []
            for k, mm in enumerate(mechs, 1):
                if job["cancel"]:
                    raise InterruptedError
                t0 = time.time()
                with self.lock:
                    job["log"].append(dict(t=round(t0 - job["started"], 1), msg=f"fitting '{mm.name}' ({k} of {len(mechs)}, "
                                                                               f"{len(mm.params)} parameters)…"))
                push("/api/mech/status", self.status)
                f = M.fit(mm, data, n_starts=2 if not mm.nsf else 1)
                fits.append(f)
                with self.lock:
                    job["log"].append(dict(t=round(time.time() - job["started"], 1),
                                           msg=f"'{mm.name}': typical miss {f['x_noise']:.2f} × GC noise ({time.time() - t0:.0f} s)"))
                push("/api/mech/status", self.status)
            ranked = M.rank_fits(fits)
            res = [self._view(f) for f in ranked]
            with self.lock:
                job.update(status="done", result=finite(dict(fits=res, n_runs=int(data["n"]))), finished=time.time(),
                           fits=ranked, data=data)
        except InterruptedError:
            with self.lock:
                job.update(status="stopped", error="stopped", finished=time.time())
        except Exception as e:
            with self.lock:
                job.update(status="error", error=f"{type(e).__name__}: {e}" if not isinstance(e, ValueError) else str(e),
                           finished=time.time())
        finally:
            push("/api/mech/status", self.status)

    @staticmethod
    def _view(f):
        m = f["mechanism"]
        meas = f["measured"]
        par = dict(species=f["species"][:-1], meas=np.round(meas[:, :-1], 5).tolist(),
                   pred=np.round(f["predicted"][:, :-1], 5).tolist())
        return dict(name=f["name"], x_noise=rnd(f["x_noise"], 3), delta_bic=rnd(f["delta_bic"], 1), weight=rnd(f["weight"], 4),
                    verdict=f["verdict"], fits=f["fits"], n_params=f["n_params"],
                    miss={s: rnd(v, 2) for s, v in f["miss"].items()},
                    rate_laws=[r["rate_law"] for r in m.describe()["reactions"]],
                    equations=[st.equation() for st in m.steps],
                    table=[{k: (float(f"{v:.4g}") if isinstance(v, float) and np.isfinite(v) else v) for k, v in r.items()}
                           for r in f["table"]],
                    theta=[float(v) for v in f["theta"]], parity=par, mechanism=m.to_dict())

    def stop(self, b=None):
        with self.lock:
            if self.job is not None and self.job["status"] == "running":
                self.job["cancel"] = True
        return self.status()

    def status(self, b=None):
        with self.lock:
            j = self.job
            if j is None:
                return dict(job=None)
            out = {k: j[k] for k in ("id", "status", "label", "n_runs", "error", "total")}
            out.update(log=list(j["log"]), elapsed=round((j["finished"] or time.time()) - j["started"], 1),
                       stopping=j["cancel"], result=j["result"])
        return dict(job=out)


def blocks_check(b):
    """What the page shows about a network of building blocks while it is being put together."""
    return dict(check=finite(Bk.check((b or {}).get("network") or {})))


def blocks_library(b=None):
    return finite(Bk.library())


class Session:
    """One visitor's campaign, reaction finder and mechanism builder.  Locally there is one (the page is the
    campaign); in the public demo (HOSTED) every browser tab gets its own, kept for SESSION_TTL seconds."""

    def __init__(self):
        self.camp = Campaign()
        self.finder = Finder(self.camp)
        self.builder = Builder(self.camp)
        self.last = time.time()

    def running_jobs(self):
        return sum(1 for obj in (self.finder, self.builder)
                   if obj.job is not None and obj.job.get("status") == "running")

    def close(self):
        """Stop what is still running for a visitor who has gone (their search process is killed)."""
        for obj in (self.finder, self.builder):
            try:
                obj.stop()
            except Exception:
                pass


DEFAULT = Session()
CAMP, FINDER, BUILDER = DEFAULT.camp, DEFAULT.finder, DEFAULT.builder
# Which object of a session answers each request: "camp", "finder", "builder", or None for a plain function.
ROUTE_NAMES = {
    "/api/settings": ("camp", "settings"), "/api/runs/add": ("camp", "add_run"), "/api/runs/update": ("camp", "update_run"),
    "/api/runs/delete": ("camp", "delete_run"), "/api/runs/clear": ("camp", "clear"), "/api/runs/import": ("camp", "import_csv"),
    "/api/example": ("camp", "example"), "/api/analyse": ("camp", "analyse"), "/api/simulate": ("camp", "simulate"),
    "/api/landscape": ("camp", "landscape"), "/api/tradeoff": ("camp", "tradeoff"), "/api/tradeoff/aim": ("camp", "tradeoff_aim"),
    "/api/finder/start": ("finder", "start"), "/api/finder/stop": ("finder", "stop"), "/api/finder/next_run": ("finder", "next_run"),
    "/api/mech/check": ("builder", "check"), "/api/mech/preview": ("builder", "preview"), "/api/mech/start": ("builder", "start"),
    "/api/mech/stop": ("builder", "stop"), "/api/mech/analyse": ("builder", "analyse"), "/api/mech/next_run": ("builder", "next_run"),
    "/api/blocks/check": (None, blocks_check), "/api/blocks/use": ("camp", "use_network"),
    "/api/catalyst": ("camp", "catalyst"), "/api/check_run": ("camp", "check_run"),
}


def route(sess, path):
    spec = ROUTE_NAMES.get(path)
    if spec is None:
        return None
    obj, fn = spec
    return fn if obj is None else getattr(getattr(sess, obj), fn)


ROUTES = {p: route(DEFAULT, p) for p in ROUTE_NAMES}      # the single campaign, as before

# ---------------------------------------------------------------------- the public demo (HOSTED)
MAX_SESSIONS = 30                      # visitors kept at once; the one idle longest goes first
MAX_JOBS = 2                           # reaction-finder / mechanism-builder searches running at once, all visitors
MAX_BODY = 2_000_000                   # bytes in one request
HOSTED_FINDER_SECONDS = 300.0          # longest automatic reaction search in the demo (900 s on your own machine)
HEAVY_ROUTES = {"/api/analyse", "/api/simulate", "/api/landscape", "/api/tradeoff", "/api/tradeoff/aim",
                "/api/finder/next_run", "/api/mech/preview", "/api/mech/analyse", "/api/mech/next_run"}
HEAVY = threading.BoundedSemaphore(2)  # heavy computations at once, all visitors together
HEAVY_WAIT = 150.0                     # seconds a request waits for a free slot before the page is told to retry
BUSY_MESSAGE = ("The public demo is busy with other visitors' requests. Try again in a minute, "
                "or run it on your own machine (see the README).")
SESSIONS = {}
SESSIONS_LOCK = threading.Lock()
SID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


def session_for(sid):
    """The visitor's session.  Without HOSTED, or without a valid id, the single default campaign."""
    if not HOSTED or not sid or not SID_RE.match(sid):
        return DEFAULT
    now = time.time()
    gone = []
    with SESSIONS_LOCK:
        s = SESSIONS.get(sid)
        if s is None:
            gone = [SESSIONS.pop(k) for k in [k for k, v in SESSIONS.items() if now - v.last > SESSION_TTL]]
            while len(SESSIONS) >= MAX_SESSIONS:
                gone.append(SESSIONS.pop(min(SESSIONS, key=lambda k: SESSIONS[k].last)))
            s = SESSIONS[sid] = Session()
        s.last = now
    for g in gone:
        g.close()
    return s


def running_jobs():
    with SESSIONS_LOCK:
        sessions = list(SESSIONS.values())
    return sum(s.running_jobs() for s in sessions + [DEFAULT])
MIME = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "application/javascript; charset=utf-8",
        ".svg": "image/svg+xml", ".png": "image/png"}


JSON = "application/json; charset=utf-8"


def json_body(obj):
    try:
        return json.dumps(obj, allow_nan=False)
    except ValueError:                              # a stray NaN somewhere must never take the page down
        return json.dumps(finite(obj))


def respond(method, path, query="", sid=None, raw=b""):
    """Answer one request from the page: (status, content type, body, file name for a download or None), or None
    when the path is not one of the page's requests.  The web server (Handler) and the browser version (web/, the
    same Python running in the visitor's browser) both answer through here; the page's own files (ui/) are served
    by the web server or the browser version itself.  sid names the visitor's campaign in the public demo (the
    X-Session header, or ?sid= on a download link)."""
    sid = sid or (parse_qs(query).get("sid") or [None])[0]
    try:
        if method == "GET":
            return _respond_get(path, sid)
        return _respond_post(path, sid, raw)
    except ValueError as e:
        return 400, JSON, json_body(dict(error=str(e))), None
    except Exception as e:                          # keep the page alive whatever happens
        if HOSTED:
            print(f"error on {path}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return 500, JSON, json_body(dict(error=f"{type(e).__name__}: {e}")), None


def _respond_get(path, sid):
    def ok(obj):
        return 200, JSON, json_body(obj), None

    if path.startswith("/examples/mechanisms/"):
        name = os.path.basename(path)
        return 200, "text/csv", BUILDER.example_file(name), name
    if path.startswith("/examples/discovery/"):
        name = os.path.basename(path)
        return 200, "text/csv" if name.endswith(".csv") else "text/plain; charset=utf-8", FINDER.example_file(name), name
    if not path.startswith("/api/"):
        return None
    sess = session_for(sid)
    camp, finder, builder = sess.camp, sess.finder, sess.builder
    if path == "/api/state":
        return ok(camp.state())
    if path == "/api/analysis":
        if camp.analysis is None:
            raise ValueError("no advice yet")
        return ok(dict(analysis=camp.analysis))
    if path == "/api/export/log.csv":
        return 200, "text/csv", camp.export_log(), "reactor_log.csv"
    if path == "/api/export/next_run.csv":
        return 200, "text/csv", camp.export_next(), "next_run.csv"
    if path == "/api/progress":
        return ok(dict(progress=camp.progress))
    if path == "/api/finder/examples":
        return ok(finder.examples())
    if path == "/api/finder/status":
        return ok(finder.status())
    if path == "/api/mech/library":
        return ok(builder.library())
    if path == "/api/blocks/library":
        return ok(blocks_library())
    if path == "/api/mech/status":
        return ok(builder.status())
    return None


def _respond_post(path, sid, raw):
    if HOSTED and len(raw) > MAX_BODY:
        return 413, JSON, json_body(dict(error=f"the request is too large for the public demo (over {MAX_BODY // 1_000_000} MB)")), None
    try:
        body = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw) if raw else {}
    except (json.JSONDecodeError, UnicodeDecodeError):
        return 400, JSON, json_body(dict(error="bad JSON")), None
    if not isinstance(body, dict):
        return 400, JSON, json_body(dict(error="bad JSON")), None
    fn = route(session_for(sid), path)
    if fn is None:
        return None
    if HOSTED and path in ("/api/finder/start", "/api/mech/start") and running_jobs() >= MAX_JOBS:
        raise ValueError("The public demo is already running the most searches it can for other visitors. "
                         "Try again in a few minutes, or run it on your own machine (see the README).")
    heavy = HOSTED and path in HEAVY_ROUTES
    if heavy and not HEAVY.acquire(timeout=HEAVY_WAIT):
        return 503, JSON, json_body(dict(error=BUSY_MESSAGE)), None
    try:
        t0 = time.time()
        out = fn(body)
        if isinstance(out, dict) and "analysis" in out:
            out["analysis"]["seconds"] = round(time.time() - t0, 1)
        return 200, JSON, json_body(out), None
    finally:
        if heavy:
            HEAVY.release()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, body, ctype, status=200, download=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        self.end_headers()
        self.wfile.write(body)

    def _reply(self, reply):
        if reply is None:
            return self._send("not found", "text/plain", 404)
        status, ctype, body, download = reply
        self._send(body, ctype, status, download=download)

    def do_GET(self):
        url = urlparse(self.path)
        path = url.path
        if path == "/healthz":
            return self._send("ok", "text/plain")
        if path.startswith(("/api/", "/examples/")):
            return self._reply(respond("GET", path, url.query, self.headers.get("X-Session")))
        name = os.path.basename("/index.html" if path in ("/", "/index.html") else path)   # the page's own files
        fp = os.path.join(UI_DIR, name)
        ext = os.path.splitext(name)[1]
        if ext in MIME and os.path.isfile(fp):
            with open(fp, "rb") as fh:
                return self._send(fh.read(), MIME[ext])
        self._send("not found", "text/plain", 404)

    def do_POST(self):
        url = urlparse(self.path)
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return self._send(json_body(dict(error="bad Content-Length")), JSON, 400)
        if HOSTED and n > MAX_BODY:                 # refused from the headers, before the body is read
            self.close_connection = True
            return self._send(json_body(dict(error=f"the request is too large for the public demo (over {MAX_BODY // 1_000_000} MB)")), JSON, 413)
        raw = self.rfile.read(n) if n > 0 else b""
        self._reply(respond("POST", url.path, url.query, self.headers.get("X-Session"), raw))


def main():
    global HOSTED, FINDER_MAX_SECONDS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT") or 8765))
    ap.add_argument("--host", default=None, help="default 127.0.0.1 (0.0.0.0 with --hosted)")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--rig", choices=sorted(RIGS), help="use the operating ranges of this real rig instead of the twin's")
    ap.add_argument("--hosted", action="store_true",
                    help="public demo: one private campaign per browser tab, limits on heavy work, a guided tour")
    a = ap.parse_args()
    HOSTED = HOSTED or a.hosted
    host = a.host or ("0.0.0.0" if HOSTED else "127.0.0.1")
    if HOSTED:
        FINDER_MAX_SECONDS = min(FINDER_MAX_SECONDS, HOSTED_FINDER_SECONDS)
        a.no_browser = True
    srv = ThreadingHTTPServer((host, a.port), Handler)
    url = f"http://{host}:{a.port}/"
    print(f"Reactor Advisor is running at {url}" + ("   (public demo mode)" if HOSTED else "") + "   (Ctrl+C to stop)", flush=True)
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
