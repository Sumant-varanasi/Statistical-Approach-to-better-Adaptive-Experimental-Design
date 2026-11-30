"""
Mechanism builder: any number of reactions, each with a rate law TYPE picked from a list, free
species names, and intermediate steps (gas-phase intermediates and adsorbed ones written with *).

Why this exists
---------------
The reaction finder (discovery.py) works with a fixed set of species (A, B, C, D, E and the
inert I) and power-law rate laws.  That was enough to show the idea.  A real catalytic
reaction is usually a sequence of steps on the catalyst surface: the gases adsorb, react as
adsorbed intermediates, and the products leave.  This module lets the user write that down:

  * as many reactions as wanted, with any species names (A, B, H2, X, CO, ...)
  * a rate law TYPE for each reaction, picked from MECHANISMS (power law, Langmuir-Hinshelwood,
    Langmuir-Hinshelwood with a splitting molecule, Eley-Rideal, Mars-van Krevelen, zero order,
    or an elementary surface step)
  * gas-phase intermediates (made by one reaction and used by another, e.g. A -> X -> C), which
    the GC may or may not see
  * adsorbed intermediates, written with a '*' (one '*' = one catalyst site):
        A + * <=> A*           A adsorbs on a free site
        B + * <=> B*
        A* + B* -> C* + *      the surface reaction (the slow step)
        C* <=> C + *           the product leaves the surface
    The surface fills and empties far faster than the gas moves through the bed, so at every
    point of the bed the coverages of A*, B*, C* and of free sites sit at their quasi-steady
    state (the usual pseudo-steady-state assumption of microkinetic models).  They are solved
    numerically there (Newton's method), so nobody has to derive a rate law by hand.

What the reactor model is (the same as smart/systems.py)
--------------------------------------------------------
Plug flow, isothermal, isobaric, ideal gas, integrated over the catalyst surface S = a_s W_cat:
    dF_i/dS = sum_j nu_ij r_j                 gas species (mol/s), r_j in mol m^-2 s^-1
    0 = sum_j nu_kj r_j,  sum_k theta_k = 1   adsorbed species (fraction of sites), at every point
MFC A feeds the species named as 'feed A', MFC B the species named as 'feed B' (optional), the
third MFC the inert I.  Rate constants follow Arrhenius, adsorption constants van 't Hoff with a
typical adsorption heat, equilibrium constants come either from a reaction enthalpy and entropy
typed in by the user (fixed) or are fitted (ln K at T_ref and the reaction enthalpy).

Fitting and comparing
---------------------
Exactly the same yardstick as the reaction finder: maximum a posteriori least squares on every
GC mole fraction (sigma = 2 % + 0.2 mol-%), wide priors on every parameter, Laplace
uncertainty, and BIC with chi2 weighted by the GC's own noise.  So a network written here and a
network from the finder are judged the same way.

ALL NUMBERS ARE PLACEHOLDERS, like the rest of the twin.
"""
import csv
import io
import re
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.stats import chi2 as _chi2_dist, qmc
from .systems import A_SPEC, R, T_REF, LOW, HIGH, mfc_to_molar
from .kinetics import GC_REL, GC_ABS, GC_NOISE_REL, GC_NOISE_ABS, PRIOR_E

INERT = "I"
SITE = "*"
ZERO_CUT = 1e-3           # a zero-order reactant stops driving the rate below 0.1 mol-%
GENERIC_K, GENERIC_EA = 1e-6, 100e3      # per gram at 100 m2/g, J/mol (same start as discovery.py)
FAST_K, FAST_EA = 1e-2, 40e3             # adsorption / desorption steps: fast (near equilibrium), small barrier
PRIOR_SD_A, PRIOR_SD_B = 3.0, 10.0       # sd of ln k and of Ea/(R T_ref) (as kinetics.py)
PRIOR_LNKADS, PRIOR_SD_LNKADS = np.log(0.3), 2.5     # adsorption constant ~0.3 /bar, a factor of 12 either way
PRIOR_SD_LNKEQ, PRIOR_SD_H = 4.0, 10.0               # fitted equilibrium constants: very wide
INDISTINGUISHABLE, CLEAR_GAP = 6.0, 10.0              # BIC differences (as discovery.py)
FIT_LEVEL = 0.01
LOG_COLS = ["pressure_bar", "flow_A_mL_min", "flow_B_mL_min", "flow_I_mL_min", "temperature_C", "catalyst_g"]


MAX_RHS = 6000            # most bed integrations need a few hundred rate evaluations; beyond this, no answer


class MechanismError(ValueError):
    """A reaction or network that cannot be used, with a message in plain words."""


class _Runaway(Exception):
    pass


# =================================================================================== the drop-down list
MECHANISMS = {
    "power_law": dict(
        label="Power law (mass action)",
        formula="r = k · P_A^a · P_B^b …   (orders = coefficients unless changed)",
        when="Quick first model; gas-phase steps; when nothing is known about the surface. Fits well "
             "inside a narrow window, extrapolates poorly when the surface fills up.",
        reversible=True, params="k, Ea (+ K_eq if both ways)"),
    "lh": dict(
        label="Langmuir–Hinshelwood (both adsorbed)",
        formula="r = k · K_A P_A · K_B P_B / (1 + K_A P_A + K_B P_B + K_C P_C …)^m",
        when="The most common case on metals and oxides: every reactant adsorbs, the adsorbed species "
             "react, and all gases compete for the same sites. Gives a rate maximum when a reactant's "
             "pressure rises (it crowds out the other) and product inhibition.",
        reversible=True, params="k, Ea, one K per adsorbing gas (shared by all reactions)"),
    "lh_dissociative": dict(
        label="Langmuir–Hinshelwood, one gas splits (H₂, O₂)",
        formula="r = k · K_A P_A · (K_H P_H)^½ / (1 + K_A P_A + (K_H P_H)^½ …)^m",
        when="Hydrogenations (H2 splits into 2 H* on the metal) and oxidations with O2 splitting. "
             "Shows up as a half order in that gas.",
        reversible=False, params="k, Ea, one K per adsorbing gas"),
    "eley_rideal": dict(
        label="Eley–Rideal (one adsorbed, one from the gas)",
        formula="r = k · K_A P_A · P_B / (1 + K_A P_A + K_C P_C …)",
        when="One reactant sits on the surface and the other hits it straight from the gas. Rate keeps "
             "rising with the gas-phase reactant (no maximum), saturates in the adsorbed one.",
        reversible=True, params="k, Ea, one K per adsorbing gas"),
    "mvk": dict(
        label="Mars–van Krevelen (redox, lattice oxygen)",
        formula="r = k_red k_ox P_R P_O^n / (k_ox P_O^n + ν k_red P_R)",
        when="Selective oxidation on reducible oxides (V, Mo, Ce, Bi-Mo): the molecule takes oxygen from "
             "the catalyst lattice (k_red), the oxidant refills it (k_ox). First reactant = the molecule "
             "oxidised, second = the oxidant. n = ½ for O₂ splitting.",
        reversible=False, params="k_red, Ea_red, k_ox, Ea_ox"),
    "zero_order": dict(
        label="Zero order (surface saturated)",
        formula="r = k   (stops when a reactant runs out)",
        when="A reactant that covers the whole surface at all conditions tested; the rate depends only on "
             "temperature. A limiting case of Langmuir–Hinshelwood at high pressure.",
        reversible=False, params="k, Ea"),
    "elementary": dict(
        label="Elementary surface step (intermediate step, uses * sites)",
        formula="r = k_f · Π P · Π θ  −  (k_f/K) · Π P · Π θ   (θ = fraction of sites covered)",
        when="When the steps themselves are written out (adsorption, surface reaction, desorption). "
             "Write a free site as *, an adsorbed species as A*, two sites as 2 *. No rate law to derive: "
             "the surface coverages are solved along the bed.",
        reversible=True, params="k, Ea per step (+ K, ΔH if both ways)"),
}
OVERALL_TYPES = ("power_law", "lh", "lh_dissociative", "eley_rideal", "mvk", "zero_order")
ADSORBING_TYPES = ("lh", "lh_dissociative", "eley_rideal")


def is_surface(name):
    return name.endswith(SITE)


def n_sites(name):
    return name.count(SITE) if is_surface(name) else 0


# =================================================================================== one reaction
_ARROWS = (("<=>", True), ("<->", True), ("⇌", True), ("->", False), ("=>", False), ("→", False))
_TERM = re.compile(r"^(\d*)\s*([A-Za-z][A-Za-z0-9_]*\**|\*)$")
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def _side(text, raw, where):
    if not text.strip():
        raise MechanismError(f"'{raw}': nothing is written {where} the arrow.")
    out = {}
    for term in text.split("+"):
        m = _TERM.match(term.strip())
        if not m:
            raise MechanismError(f"Could not read '{term.strip()}' in '{raw}'. Write species joined by '+', with "
                                 "whole-number coefficients: 'A + 2 B -> C', a free site as '*', an adsorbed species as 'A*'.")
        c, name = int(m.group(1) or 1), m.group(2)
        if c < 1:
            raise MechanismError(f"'{raw}': a coefficient must be 1 or more.")
        out[name] = out.get(name, 0) + c
    return out


def _side_text(side):
    return " + ".join((f"{c} " if c != 1 else "") + s for s, c in side.items())


def _species_list(text):
    return [s.strip() for s in re.split(r"[,\s]+", str(text or "")) if s.strip()]


class Step:
    """One reaction of a mechanism.

    reactants, products   {species: coefficient}
    reversible            '<=>' (True) or '->' (False)
    kind                  a key of MECHANISMS
    orders                power law only: {species: exponent} (default: the coefficients)
    adsorb                Langmuir-Hinshelwood / Eley-Rideal: the gases that compete for the sites
                          (default: every reactant and product of the reaction)
    dissociative          lh_dissociative: the gas that splits (default: the second reactant)
    sites                 m, the power of the site term (default: sum of the reactant coefficients;
                          1 for Eley-Rideal)
    n_ox                  Mars-van Krevelen: order in the oxidant (default 0.5)
    dH, dS                optional reaction enthalpy (J/mol) and entropy (J/mol/K) for a reversible
                          reaction; then K_eq is fixed by them, otherwise ln K_eq and dH are fitted
    """

    def __init__(self, reactants, products, reversible=False, kind="power_law", orders=None, adsorb=None,
                 dissociative=None, sites=None, n_ox=0.5, dH=None, dS=None, name=""):
        self.reactants = {s: int(c) for s, c in reactants.items()}
        self.products = {s: int(c) for s, c in products.items()}
        self.reversible = bool(reversible)
        self.kind = kind
        self.name = name or ""
        self.orders_given = dict(orders or {})
        self.adsorb_given = list(adsorb or [])
        self.dissociative = dissociative
        self.sites_given = sites
        self.n_ox = float(n_ox)
        self.dH = None if dH in (None, "") else float(dH)
        self.dS = None if dS in (None, "") else float(dS)
        self._check()

    # ------------------------------------------------------------------ checks
    def equation(self):
        return f"{_side_text(self.reactants)} {'<=>' if self.reversible else '->'} {_side_text(self.products)}"

    def species(self):
        return list(dict.fromkeys(list(self.reactants) + list(self.products)))

    def gas(self, side=None):
        names = self.species() if side is None else list(side)
        return [s for s in names if not is_surface(s)]

    def _check(self):
        eq = self.equation()
        if self.kind not in MECHANISMS:
            raise MechanismError(f"'{eq}': unknown mechanism type '{self.kind}'. Choose one of: "
                                 + ", ".join(MECHANISMS) + ".")
        if not self.reactants or not self.products:
            raise MechanismError(f"'{eq}': a reaction needs at least one species on each side of the arrow.")
        for s in self.species():
            if s == INERT:
                raise MechanismError(f"'{eq}': {INERT} is the inert gas; it does not react.")
            if s != SITE and not _NAME.match(s.rstrip(SITE)):
                raise MechanismError(f"'{eq}': '{s}' is not a valid species name.")
        both = [s for s in self.reactants if s in self.products]
        if both:
            raise MechanismError(f"'{eq}': {both[0]} appears on both sides of the arrow; write the net reaction.")
        surf = [s for s in self.species() if is_surface(s)]
        info = MECHANISMS[self.kind]
        if self.kind == "elementary":
            if not surf:
                raise MechanismError(f"'{eq}': an elementary surface step needs catalyst sites: write a free site as * and "
                                     "an adsorbed species as A* (e.g. 'A + * <=> A*'). For a reaction of gases only, pick "
                                     "another type, e.g. power law.")
            left = sum(c * n_sites(s) for s, c in self.reactants.items())
            right = sum(c * n_sites(s) for s, c in self.products.items())
            if left != right:
                raise MechanismError(f"'{eq}': the catalyst sites do not balance ({left} on the left, {right} on the right). "
                                     "Every * must appear on both sides, e.g. 'A* + B* -> C* + *'.")
        elif surf:
            raise MechanismError(f"'{eq}' contains adsorbed species ({', '.join(surf)}). Only an 'elementary surface step' "
                                 f"can use * sites; '{info['label']}' already describes the surface inside its rate law.")
        if self.reversible and not info["reversible"]:
            raise MechanismError(f"'{eq}': '{info['label']}' is written one way only. Use '->', or write the steps as "
                                 "elementary surface steps.")
        if self.kind == "mvk" and len(self.reactants) != 2:
            raise MechanismError(f"'{eq}': Mars–van Krevelen needs exactly two reactants: the molecule that is oxidised "
                                 "first, then the oxidant (e.g. 'A + B -> C' with B the oxygen carrier).")
        if self.kind == "lh_dissociative":
            d = self.dissociative or (list(self.reactants)[1] if len(self.reactants) > 1 else list(self.reactants)[0])
            if d not in self.reactants:
                raise MechanismError(f"'{eq}': the gas that splits ({d}) must be a reactant.")
            self.dissociative = d
        if self.kind == "power_law":
            for s, v in self.orders_given.items():
                if s not in self.gas():
                    raise MechanismError(f"'{eq}': an order is given for {s}, which is not a gas in this reaction.")
                lo = 0.0 if s in self.reactants else -2.0
                if not (lo <= v <= 3):
                    raise MechanismError(f"'{eq}': the order of {s} must be between {lo:g} and 3 (got {v:g}).")
            if self.reversible:
                low = [s for s, c in self.reactants.items() if self.orders.get(s, 0) < c]
                if low:
                    raise MechanismError(f"'{eq}': in a reversible reaction the order of a reactant cannot be below its "
                                         f"coefficient ({low[0]}); use '->' or a higher order.")
        if self.kind in ADSORBING_TYPES:
            for s in self.adsorb_given:
                if is_surface(s) or s == INERT:
                    raise MechanismError(f"'{eq}': '{s}' cannot be in the list of adsorbing gases.")
        if self.sites_given not in (None, "") and not (1 <= int(self.sites_given) <= 3):
            raise MechanismError(f"'{eq}': the number of sites must be 1, 2 or 3.")
        if (self.dH is None) != (self.dS is None):
            raise MechanismError(f"'{eq}': give both the reaction enthalpy and entropy to fix K_eq, or neither to fit it.")
        if self.dH is not None and not self.reversible:
            raise MechanismError(f"'{eq}': an enthalpy and entropy only matter for a reaction that runs both ways ('<=>').")

    # ------------------------------------------------------------------ derived properties
    @property
    def orders(self):
        o = {s: float(c) for s, c in self.reactants.items() if not is_surface(s)}
        if self.kind == "power_law":
            o.update({s: float(v) for s, v in self.orders_given.items()})
        return o

    @property
    def adsorb(self):
        """Gases in the site term (reactants always included for LH / ER: they must adsorb to react)."""
        if self.kind not in ADSORBING_TYPES:
            return []
        if self.kind == "eley_rideal":
            first = self.gas(self.reactants)[0]
            base = [first] + (self.adsorb_given or self.gas(self.products))
        else:
            base = self.gas(self.reactants) + (self.adsorb_given or self.gas(self.products))
        return list(dict.fromkeys(s for s in base if s != INERT))

    @property
    def sites(self):
        if self.sites_given not in (None, ""):
            return int(self.sites_given)
        if self.kind == "eley_rideal":
            return 1
        return max(1, min(3, sum(self.reactants.values())))

    def is_fast_step(self):
        """Adsorption or desorption (a gas and a site meet / part): gets a 'fast' prior."""
        if self.kind != "elementary":
            return False
        g_l, g_r = self.gas(self.reactants), self.gas(self.products)
        return (bool(g_l) and SITE in self.reactants) or (bool(g_r) and SITE in self.products)

    def adsorption_direction(self):
        """+1 when gas goes onto the surface, -1 when it leaves, 0 otherwise (sign of the expected -dH)."""
        if self.kind != "elementary":
            return 0
        g_l, g_r = bool(self.gas(self.reactants)), bool(self.gas(self.products))
        return 1 if g_l and not g_r else -1 if g_r and not g_l else 0

    # ------------------------------------------------------------------ text
    def rate_law(self, j):
        """The rate law in symbols, e.g. 'r2 = k2 K_A P_A K_B P_B / (1 + K_A P_A + K_B P_B)^2'."""
        def P(s, n=1.0):
            return f"P_{s}" + (f"^{n:g}" if n != 1 else "")
        rv = self.reversible
        if self.kind == "power_law":
            fw = " ".join(P(s, n) for s, n in self.orders.items() if n != 0) or "1"
            return f"r{j} = k{j} {fw}" + (f" (1 - Q{j}/K{j})" if rv else "")
        if self.kind == "zero_order":
            return f"r{j} = k{j}   (while {', '.join(self.gas(self.reactants))} is present)"
        if self.kind == "mvk":
            a, o = list(self.reactants)
            nu = self.reactants[o] / self.reactants[a]
            return (f"r{j} = k{j}red k{j}ox {P(a)} {P(o, self.n_ox)} / (k{j}ox {P(o, self.n_ox)} + "
                    + (f"{nu:g} " if nu != 1 else "") + f"k{j}red {P(a)})")
        if self.kind == "elementary":
            th = lambda side: " ".join((f"θ_{s.rstrip(SITE) or 'free'}" if is_surface(s) else P(s)) +
                                       (f"^{c}" if c != 1 else "") for s, c in side.items())
            return f"r{j} = k{j} {th(self.reactants)}" + (f" - (k{j}/K{j}) {th(self.products)}" if rv else "")
        d = self.dissociative if self.kind == "lh_dissociative" else None
        num = []
        for s, c in self.reactants.items():
            if self.kind == "eley_rideal" and s != self.adsorb[0]:
                num.append(P(s, c))
            elif s == d:
                num.append(f"(K_{s} P_{s})^{c / 2:g}")
            else:
                num.append(f"K_{s} P_{s}" if c == 1 else f"(K_{s} P_{s})^{c}")
        den = " + ".join(["1"] + [(f"(K_{s} P_{s})^0.5" if s == d else f"K_{s} P_{s}") for s in self.adsorb])
        m = self.sites
        return f"r{j} = k{j} {' '.join(num)}" + (f" (1 - Q{j}/K{j})" if rv else "") + f" / ({den})" + (f"^{m}" if m != 1 else "")

    def text(self):
        """The reaction in the text format parse_step reads."""
        opts = [f"type={self.kind}"]
        if self.kind == "power_law" and self.orders_given:
            opts.append("orders " + ", ".join(f"{s}={v:g}" for s, v in self.orders_given.items()))
        if self.kind in ADSORBING_TYPES and self.adsorb_given:
            opts.append("adsorb=" + ",".join(self.adsorb_given))
        if self.kind == "lh_dissociative":
            opts.append(f"dissociative={self.dissociative}")
        if self.sites_given not in (None, ""):
            opts.append(f"sites={int(self.sites_given)}")
        if self.kind == "mvk" and self.n_ox != 0.5:
            opts.append(f"n_ox={self.n_ox:g}")
        if self.dH is not None:
            opts.append(f"dH={self.dH:g} ; dS={self.dS:g}")
        return self.equation() + " ; " + " ; ".join(opts)

    def to_dict(self):
        return dict(lhs=_side_text(self.reactants), arrow="<=>" if self.reversible else "->", rhs=_side_text(self.products),
                    type=self.kind, orders=", ".join(f"{s}={v:g}" for s, v in self.orders_given.items()),
                    adsorb=",".join(self.adsorb_given), dissociative=self.dissociative or "",
                    sites="" if self.sites_given in (None, "") else int(self.sites_given),
                    n_ox=self.n_ox, dH="" if self.dH is None else self.dH, dS="" if self.dS is None else self.dS,
                    name=self.name)


def _orders(text, raw):
    out = {}
    for item in re.split(r"[,\s]+", str(text or "").replace(" =", "=").replace("= ", "=").strip()):
        if not item:
            continue
        name, _, val = item.partition("=")
        try:
            out[name] = float(val)
        except ValueError:
            raise MechanismError(f"Could not read the order '{item}' in '{raw}'. Write it as 'A=2'.") from None
    return out


def parse_step(text):
    """'A + B -> C ; type=lh ; adsorb=A,B,C' -> Step.  Options after ';':
    type=..., orders A=1,B=0, adsorb=A,B,C, dissociative=H2, sites=2, n_ox=0.5, dH=-80000, dS=-120, name=..."""
    raw = str(text).split("#")[0].strip()
    if not raw:
        raise MechanismError("Empty line: write a reaction such as 'A + B -> C'.")
    eq, *opts = [p.strip() for p in raw.split(";")]
    arrow = next(((a, rv) for a, rv in _ARROWS if a in eq), None)
    if arrow is None:
        raise MechanismError(f"Could not read '{raw}': a reaction needs an arrow, '->' (one way) or '<=>' (both ways).")
    lhs, _, rhs = eq.partition(arrow[0])
    kw = dict(kind="power_law")
    for o in opts:
        if not o:
            continue
        m = re.match(r"^orders?\b[:\s]*(.*)$", o, re.I)
        if m:
            kw["orders"] = _orders(m.group(1), raw)
            continue
        key, sep, val = o.partition("=")
        key, val = key.strip().lower(), val.strip()
        if not sep:
            raise MechanismError(f"Could not read '{o}' in '{raw}': write options as key=value, e.g. 'type=lh'.")
        if key in ("type", "kind", "mechanism"):
            kw["kind"] = val
        elif key == "adsorb":
            kw["adsorb"] = _species_list(val)
        elif key in ("dissociative", "splits"):
            kw["dissociative"] = val
        elif key == "sites":
            kw["sites"] = int(val)
        elif key == "n_ox":
            kw["n_ox"] = float(val)
        elif key == "dh":
            kw["dH"] = float(val)
        elif key == "ds":
            kw["dS"] = float(val)
        elif key == "name":
            kw["name"] = val
        else:
            raise MechanismError(f"Unknown option '{key}' in '{raw}'.")
    return Step(_side(lhs, raw, "before"), _side(rhs, raw, "after"), arrow[1], **kw)


def step_from_dict(d):
    """A Step from the page's row: lhs, arrow, rhs, type and the optional fields."""
    arrow = str(d.get("arrow") or "->").strip()
    rv = arrow in ("<=>", "<->", "⇌")
    raw = f"{d.get('lhs', '')} {arrow} {d.get('rhs', '')}"
    blank = lambda v: v is None or str(v).strip() == ""
    return Step(_side(str(d.get("lhs", "")), raw, "before"), _side(str(d.get("rhs", "")), raw, "after"), rv,
                kind=d.get("type") or "power_law",
                orders=_orders(d.get("orders"), raw) if not blank(d.get("orders")) else None,
                adsorb=_species_list(d.get("adsorb")) if not blank(d.get("adsorb")) else None,
                dissociative=None if blank(d.get("dissociative")) else str(d["dissociative"]).strip(),
                sites=None if blank(d.get("sites")) else int(d["sites"]),
                n_ox=0.5 if blank(d.get("n_ox")) else float(d["n_ox"]),
                dH=None if blank(d.get("dH")) else float(d["dH"]),
                dS=None if blank(d.get("dS")) else float(d["dS"]), name=d.get("name") or "")


_FORMULA = re.compile(r"([A-Z][a-z]?)(\d*)")


def formula_counts(f):
    """'C2H4' -> {'C': 2, 'H': 4}.  Plain element symbols and counts, no brackets."""
    f = str(f).strip()
    if not f or "".join(a + b for a, b in _FORMULA.findall(f)) != f:
        raise MechanismError(f"Could not read the formula '{f}': write element symbols with counts, e.g. C2H4, H2, CO2.")
    out = {}
    for el_, k in _FORMULA.findall(f):
        out[el_] = out.get(el_, 0) + int(k or 1)
    return out


def parse_formulas(text):
    """'A=C2H4, B=H2, C=C2H6' -> {'A': 'C2H4', ...} (checked)."""
    out = {}
    for item in re.split(r"[,;\s]+", str(text or "").strip()):
        if not item:
            continue
        name, sep, f = item.partition("=")
        if not sep or not name or not f:
            raise MechanismError(f"Could not read '{item}' in the formulas: write them as A=C2H4, B=H2.")
        formula_counts(f)
        out[name.strip()] = f.strip()
    return out


def formulas_text(d):
    return ", ".join(f"{k}={v}" for k, v in d.items())


# =================================================================================== a mechanism (network of steps)
class Mechanism:
    """
    m = Mechanism(steps, feed_A="A", feed_B="B", product="C", unmeasured=["X"])
    m.gas, m.surf                gas species (inert last) and adsorbed species (free site first)
    m.params                     list of parameter specs (name, mean, sd, lower, kind)
    m.prior_mean                 the starting guess
    m.simulate(phys6, theta)     outlet and inlet gas flows (mol/s) for operating rows (P bar, VA, VB, VI mL/min, T K, W g)
    m.predict_gc(phys6, theta)   GC mole fractions of the measured gases (inert last)
    m.roles()                    what every species is (fed, product, intermediate, adsorbed)
    """

    def __init__(self, steps, feed_A=None, feed_B=None, product=None, unmeasured=(), name="mechanism", extra_gas=(),
                 formulas=None):
        self.steps = [s if isinstance(s, Step) else parse_step(s) for s in steps]
        self.name = name
        self.formulas = parse_formulas(formulas) if isinstance(formulas, str) else dict(formulas or {})
        if not self.steps:
            raise MechanismError("The mechanism is empty: add at least one reaction.")
        names = list(dict.fromkeys(s for st in self.steps for s in st.species()))
        gas = [s for s in names if not is_surface(s)]
        surf = [s for s in names if is_surface(s)]
        # feeds: default = the first two gases that are reactants somewhere and never made
        cand = [s for st in self.steps for s in st.gas(st.reactants)]
        cand = list(dict.fromkeys([s for s in cand if s not in {p for st in self.steps for p in st.products}] + cand))
        self.feed_A = feed_A or cand[0]
        no_b = isinstance(feed_B, str) and feed_B.strip().lower() in ("", "none", "-")
        self.feed_B = None if no_b else feed_B
        if feed_B is None:
            others = [s for s in cand if s != self.feed_A]
            self.feed_B = others[0] if others else None
        for f, lab in ((self.feed_A, "feed A"), (self.feed_B, "feed B")):
            if f is not None and f not in gas:
                raise MechanismError(f"The {lab} species '{f}' is not a gas in any reaction (the gases are {', '.join(gas)}).")
        if self.feed_A == self.feed_B:
            raise MechanismError("Feed A and feed B must be different species.")
        for s in extra_gas:
            if s not in gas and s != INERT:
                gas.append(s)
        feeds = [self.feed_A] + ([self.feed_B] if self.feed_B else [])
        self.gas = feeds + [s for s in gas if s not in feeds] + [INERT]
        self.surf = ([SITE] if SITE in surf or any(st.kind == "elementary" for st in self.steps) else []) + \
                    [s for s in surf if s != SITE]
        self.ng, self.nsf = len(self.gas), len(self.surf)
        self.m = self.ng + self.nsf
        prods = [s for s in self.gas if s not in feeds and s != INERT]
        if not prods and not product:
            raise MechanismError("Nothing is made from the feeds: every gas in the mechanism is fed. Check which species "
                                 "MFC A and MFC B feed.")
        made_gas = [s for s in prods if any(s in st.products for st in self.steps)]
        self.product = product or (made_gas[0] if made_gas else prods[0])
        if self.product not in self.gas:
            raise MechanismError(f"The wanted product '{self.product}' is not a gas in the mechanism.")
        if self.product in feeds:
            raise MechanismError(f"The wanted product '{self.product}' is also fed by an MFC: pick a gas the reactions make.")
        self.unmeasured = [s for s in unmeasured if s]
        for s in self.unmeasured:
            if s not in self.gas or s == INERT:
                raise MechanismError(f"'{s}' is marked as not seen by the GC but is not a gas of the mechanism.")
        self.measured = [s for s in self.gas if s not in self.unmeasured]
        self.extra_gas = [s for s in extra_gas if s in self.gas]
        self._check_elements()
        self._build()

    def _element_counts(self, name):
        """Element counts of a species from the formulas (an adsorbed A* has the formula of A; a free
        site has none).  None when no formula is known."""
        if name == SITE:
            return {}
        base = name.rstrip(SITE)
        f = self.formulas.get(name) or self.formulas.get(base)
        return None if f is None else formula_counts(f)

    def _check_elements(self):
        """With formulas given: every reaction whose species all have formulas must balance."""
        for s in self.formulas:
            if s not in self.gas and s.rstrip(SITE) not in [x.rstrip(SITE) for x in self.gas + self.surf]:
                raise MechanismError(f"A formula is given for '{s}', which is not in the mechanism.")
        self.balance_checked, self.balance_skipped = [], []
        if not self.formulas:
            return
        for j, st in enumerate(self.steps, 1):
            counts = {s: self._element_counts(s) for s in st.species()}
            if any(v is None for v in counts.values()):
                self.balance_skipped.append(j)
                continue
            left, right = {}, {}
            for side, tot in ((st.reactants, left), (st.products, right)):
                for s, c in side.items():
                    for el_, k in counts[s].items():
                        tot[el_] = tot.get(el_, 0) + c * k
            bad = [e for e in set(left) | set(right) if left.get(e, 0) != right.get(e, 0)]
            if bad:
                e = sorted(bad)[0]
                raise MechanismError(f"Reaction {j} ({st.equation()}) does not balance: {left.get(e, 0)} {e} on the left, "
                                     f"{right.get(e, 0)} on the right.")
            self.balance_checked.append(j)

    # ------------------------------------------------------------------ bookkeeping
    def roles(self):
        """{species: plain-word role}."""
        made = {s for st in self.steps for s in st.products} | {s for st in self.steps if st.reversible for s in st.reactants}
        used = {s for st in self.steps for s in st.reactants} | {s for st in self.steps if st.reversible for s in st.products}
        out = {}
        for s in self.gas:
            if s == INERT:
                out[s] = "inert (internal standard)"
            elif s == self.feed_A:
                out[s] = "fed by MFC A"
            elif s == self.feed_B:
                out[s] = "fed by MFC B"
            elif s in self.extra_gas:
                out[s] = "seen by the GC, made by no reaction"
            elif s in made and s in used:
                out[s] = "gas-phase intermediate" + (" (not seen by the GC)" if s in self.unmeasured else "")
            else:
                out[s] = ("wanted product" if s == self.product else "product") + (" (not seen by the GC)" if s in self.unmeasured else "")
        for s in self.surf:
            out[s] = "free catalyst site" if s == SITE else "adsorbed intermediate"
        return out

    def warnings(self):
        """Plain-word remarks that do not stop the model from running."""
        out = []
        avail = {self.feed_A, self.feed_B, SITE} - {None}
        changed = True
        while changed:                                   # what can ever be formed from the feeds
            changed = False
            for st in self.steps:
                sides = [(st.reactants, st.products)] + ([(st.products, st.reactants)] if st.reversible else [])
                for a, b in sides:
                    if all(s in avail for s in a) and not set(b) <= avail:
                        avail |= set(b)
                        changed = True
        for j, st in enumerate(self.steps, 1):
            miss = [s for s in st.reactants if s not in avail]
            if miss:
                out.append(f"Reaction {j} ({st.equation()}) can never run: {', '.join(miss)} is neither fed nor made by another reaction.")
        if self.surf:
            lone = [s for s in self.surf if s != SITE and
                    not (any(s in st.products for st in self.steps) and any(s in st.reactants for st in self.steps))
                    and not any(st.reversible and s in st.species() for st in self.steps)]
            for s in lone:
                out.append(f"The adsorbed species {s} is made but never leaves the surface (or the reverse): it will "
                           "pile up and block the sites. Add the step that consumes it.")
        if self.feed_B is None:
            out.append("Only one gas is fed (MFC B is not used): runs must have flow_B = 0.")
        if self.formulas and self.balance_skipped:
            out.append("Element balance not checked for reaction(s) " + ", ".join(map(str, self.balance_skipped)) +
                       ": give a formula for every species in them (an adsorbed A* uses the formula of A).")
        elif not self.formulas:
            out.append("No formulas given, so the element balance is not checked. Add them (e.g. A=C2H4, B=H2, C=C2H6) "
                       "to catch a typo in a reaction.")
        n = len(self.params)
        if n > 20:
            out.append(f"{n} parameters to fit: a kinetic study of fewer than about {2 * n} runs will not pin them all "
                       "down (the fit falls back on the priors). Consider fixing K_eq with dH and dS.")
        return out

    def _build(self):
        gi = {s: i for i, s in enumerate(self.gas)}
        si = {s: i for i, s in enumerate(self.surf)}
        nr = len(self.steps)
        self.nr = nr
        self.nu_g = np.zeros((self.ng, nr))
        self.nu_s = np.zeros((self.nsf, nr))
        self.fwdP, self.fwdS = np.zeros((nr, self.ng)), np.zeros((nr, self.nsf))
        self.bckP, self.bckS = np.zeros((nr, self.ng)), np.zeros((nr, self.nsf))
        params = []
        ads_species = list(dict.fromkeys(s for st in self.steps for s in st.adsorb))
        self.ads_index = {}
        self.idx = []
        for j, st in enumerate(self.steps):
            for s, c in st.reactants.items():
                if is_surface(s):
                    self.nu_s[si[s], j] -= c
                else:
                    self.nu_g[gi[s], j] -= c
            for s, c in st.products.items():
                if is_surface(s):
                    self.nu_s[si[s], j] += c
                else:
                    self.nu_g[gi[s], j] += c
            # forward exponents
            if st.kind in ("power_law",):
                for s, v in st.orders.items():
                    self.fwdP[j, gi[s]] = v
            elif st.kind in ADSORBING_TYPES:
                for s, c in st.reactants.items():
                    self.fwdP[j, gi[s]] = c / 2.0 if (st.kind == "lh_dissociative" and s == st.dissociative) else c
            elif st.kind == "elementary":
                for s, c in st.reactants.items():
                    if is_surface(s):
                        self.fwdS[j, si[s]] = c
                    else:
                        self.fwdP[j, gi[s]] = c
            # reverse exponents (approach to equilibrium: forward - reactants + products)
            if st.reversible:
                self.bckP[j], self.bckS[j] = self.fwdP[j].copy(), self.fwdS[j].copy()
                for s, c in st.reactants.items():
                    if is_surface(s):
                        self.bckS[j, si[s]] -= c
                    else:
                        self.bckP[j, gi[s]] -= c
                for s, c in st.products.items():
                    if is_surface(s):
                        self.bckS[j, si[s]] += c
                    else:
                        self.bckP[j, gi[s]] += c
            k, Ea = (FAST_K, FAST_EA) if st.is_fast_step() else (GENERIC_K, GENERIC_EA)
            sym = f"k{j + 1}" + ("red" if st.kind == "mvk" else "")
            d = dict(a=len(params))
            params.append(dict(name=f"ln {sym}", mean=np.log(k / A_SPEC), sd=PRIOR_SD_A, lower=-np.inf, kind="lnk", step=j))
            d["b"] = len(params)
            params.append(dict(name=f"Ea{j + 1}" + ("red" if st.kind == "mvk" else "") + "/RT_ref", mean=Ea / (R * T_REF),
                               sd=PRIOR_SD_B, lower=0.0, kind="b", step=j))
            if st.kind == "mvk":
                d["a2"] = len(params)
                params.append(dict(name=f"ln k{j + 1}ox", mean=np.log(GENERIC_K / A_SPEC), sd=PRIOR_SD_A, lower=-np.inf, kind="lnk", step=j))
                d["b2"] = len(params)
                params.append(dict(name=f"Ea{j + 1}ox/RT_ref", mean=GENERIC_EA / (R * T_REF), sd=PRIOR_SD_B, lower=0.0, kind="b", step=j))
            if st.reversible and st.dH is None:
                d["lnK"] = len(params)
                params.append(dict(name=f"ln K{j + 1}(T_ref)", mean=0.0, sd=PRIOR_SD_LNKEQ, lower=-np.inf, kind="lnKeq", step=j))
                d["h"] = len(params)
                params.append(dict(name=f"-dH{j + 1}/RT_ref", mean=PRIOR_E * st.adsorption_direction(), sd=PRIOR_SD_H,
                                   lower=-np.inf, kind="h", step=j))
            self.idx.append(d)
        for s in ads_species:
            self.ads_index[s] = len(params)
            params.append(dict(name=f"ln K_{s}", mean=PRIOR_LNKADS, sd=PRIOR_SD_LNKADS, lower=-np.inf, kind="lnKads", step=None))
        self.params = params
        self.prior_mean = np.array([p["mean"] for p in params])
        self.prior_sd = np.array([p["sd"] for p in params])
        self.lower = np.array([p["lower"] for p in params])
        self._gi, self._si = gi, si
        self.iA = gi[self.feed_A]
        self.iB = gi[self.feed_B] if self.feed_B else None
        self.meas_idx = np.array([gi[s] for s in self.measured])

    # ------------------------------------------------------------------ rates
    def rates(self, Pg, th, T, theta, jac=False):
        """Rates (n, nr) in mol m^-2 s^-1.  Pg (n, ng) bar, th (n, nsf) coverages, T (n,) K,
        theta (n, p) parameter rows.  jac=True also returns d r / d theta_surface (n, nr, nsf)
        (only elementary steps depend on the coverages; their rates are power laws in them)."""
        n = len(T)
        lnP = np.log(np.maximum(Pg, 1e-30))
        lnth = np.log(np.maximum(th, 1e-300)) if self.nsf else None
        Ptot = np.maximum(Pg.sum(1), 1e-30)
        tt = T_REF / T - 1.0
        lnKads = {s: theta[:, i] + PRIOR_E * tt for s, i in self.ads_index.items()}
        r = np.zeros((n, self.nr))
        D = np.zeros((n, self.nr, self.nsf)) if jac and self.nsf else None
        gross = np.zeros((n, self.nr)) if jac else None          # forward + backward: the scale of each step
        for j, st in enumerate(self.steps):
            d = self.idx[j]
            lnk = theta[:, d["a"]] - theta[:, d["b"]] * tt
            if st.kind == "mvk":
                a, o = list(st.reactants)
                nu = st.reactants[o] / st.reactants[a]
                kr, ko = np.exp(lnk), np.exp(theta[:, d["a2"]] - theta[:, d["b2"]] * tt)
                PA, PO = np.maximum(Pg[:, self._gi[a]], 0.0), np.maximum(Pg[:, self._gi[o]], 0.0) ** st.n_ox
                den = ko * PO + nu * kr * PA
                r[:, j] = np.where(den > 0, kr * ko * PA * PO / np.where(den > 0, den, 1.0), 0.0)
                if gross is not None:
                    gross[:, j] = r[:, j]
                continue
            C = lnk.copy()
            if st.kind in ADSORBING_TYPES:
                for s, c in st.reactants.items():
                    if st.kind == "eley_rideal" and s != st.adsorb[0]:
                        continue
                    C = C + (c / 2.0 if (st.kind == "lh_dissociative" and s == st.dissociative) else c) * lnKads[s]
            ex = C + lnP @ self.fwdP[j]
            if self.nsf:
                ex = ex + lnth @ self.fwdS[j]
            fw = np.exp(np.minimum(ex, 700.0))
            rj, bk = fw, None
            if st.reversible:
                if st.dH is not None:
                    lnKeq = -st.dH / (R * T) + st.dS / R
                else:
                    lnKeq = theta[:, d["lnK"]] + theta[:, d["h"]] * tt
                eb = C - lnKeq + lnP @ self.bckP[j]
                if self.nsf:
                    eb = eb + lnth @ self.bckS[j]
                bk = np.exp(np.minimum(eb, 700.0))
                rj = fw - bk
            if D is not None and st.kind == "elementary":
                dl = fw[:, None] * self.fwdS[j] - (0.0 if bk is None else bk[:, None] * self.bckS[j])
                D[:, j, :] = dl / np.maximum(th, 1e-300)
            fac = 1.0
            if st.kind == "zero_order":
                for s in st.gas(st.reactants):
                    y = np.maximum(Pg[:, self._gi[s]], 0.0) / Ptot
                    fac = fac * y / (y + ZERO_CUT)
            if st.kind in ADSORBING_TYPES:
                den = np.ones(n)
                for s in st.adsorb:
                    KP = np.exp(lnKads[s]) * np.maximum(Pg[:, self._gi[s]], 0.0)
                    den = den + (np.sqrt(KP) if (st.kind == "lh_dissociative" and s == st.dissociative) else KP)
                fac = fac / den ** st.sites
            r[:, j] = rj * fac
            if gross is not None:                                 # forward + backward (after the site term)
                gross[:, j] = (fw + (0.0 if bk is None else bk)) * fac
        return (r, D, gross) if jac else r

    def coverages(self, Pg, T, theta, guess=None, tol=1e-12, max_iter=200):
        """Quasi-steady-state surface coverages (n, nsf) at gas pressures Pg: every adsorbed
        species is made as fast as it is used, and the sites add up to one,
            sum_j nu_kj r_j(theta) = 0   for every adsorbed species k,   sum_k sites_k theta_k = 1.
        Solved on ln theta (coverages span many orders of magnitude) by pseudo-transient
        continuation: implicit time steps of the surface's own dynamics that grow into Newton
        steps (the step doubles while the residual does not rise), so it converges from a clean
        surface where plain Newton may not.  Vectorised over rows, warm-started from `guess`.
        The tolerance is tight on purpose: the bed integrator differentiates the rates
        numerically, and coverages solved more loosely than its perturbations make those
        derivatives noisy and the integration up to ten times slower.
        Returns (coverages, converged mask)."""
        n = len(T)
        if not self.nsf:
            return np.zeros((n, 0)), np.ones(n, bool)
        sites = np.array([max(n_sites(s), 1) for s in self.surf], float)
        cold = guess is None
        if cold:
            guess = np.full((n, self.nsf), 1e-6)
            guess[:, 0] = 1.0
        u = np.log(np.clip(guess, 1e-300, 1.0))
        absnu = np.abs(self.nu_s)
        wdt = np.ones(self.nsf)
        wdt[0] = 0.0                                                      # the site balance is algebraic
        dt = np.full(n, 1e-2 if cold else 1e2)        # cold start: small steps of the surface dynamics first
        prev = np.full(n, np.inf)
        u_old = u.copy()
        ok = np.zeros(n, bool)
        for _ in range(max_iter):
            th = np.exp(u)
            r, D, gross = self.rates(Pg, th, T, theta, jac=True)
            Fs = r @ self.nu_s.T                                          # (n, nsf) net formation
            scale = gross @ absnu.T + 1e-300                              # how fast species k is made AND used
            G = np.einsum("kj,njl->nkl", self.nu_s, D) * th[:, None, :]   # d Fs / d ln theta
            Fs[:, 0] = th @ sites - 1.0                                   # replace the free-site row by the site balance
            scale[:, 0] = 1.0
            G[:, 0, :] = sites * th
            res = np.nan_to_num(Fs / scale, nan=1e3, posinf=1e3, neginf=-1e3)
            norm = np.abs(res).max(1)
            ok = norm < tol
            if ok.all():
                break
            worse = norm > 1.5 * prev
            if worse.any():                                               # the step made it worse: undo it, smaller step
                u[worse] = u_old[worse]
                dt[worse] *= 0.25
                prev[worse] = np.inf
                continue
            dt = np.minimum(dt * 2.0, 1e15)                               # bigger steps while the residual does not rise
            prev = norm
            u_old = u.copy()
            Mx = G / scale[:, :, None] - (wdt[None, :] / dt[:, None])[:, :, None] * np.eye(self.nsf)[None]
            try:
                du = np.linalg.solve(Mx, -res[..., None])[..., 0]
            except np.linalg.LinAlgError:
                du = -(np.linalg.pinv(Mx) @ res[..., None])[..., 0]
            du = np.nan_to_num(du, nan=0.0, posinf=0.0, neginf=0.0)
            du = np.clip(du, -5.0, 5.0)
            du[ok] = 0.0
            u = np.clip(u + du, -690.0, 0.0)                              # a coverage cannot exceed 1
        return np.exp(u), ok

    # ------------------------------------------------------------------ the bed
    def inlet(self, VA, VB, VI):
        VA, VB, VI = (np.atleast_1d(np.asarray(v, float)) for v in (VA, VB, VI))
        n = max(map(len, (VA, VB, VI)))
        F0 = np.zeros((n, self.ng))
        F0[:, self.iA] = mfc_to_molar(np.broadcast_to(VA, (n,)))
        if self.iB is not None:
            F0[:, self.iB] = mfc_to_molar(np.broadcast_to(VB, (n,)))
        F0[:, -1] = mfc_to_molar(np.broadcast_to(VI, (n,)))
        return F0

    def simulate(self, phys6, theta=None, a_spec=A_SPEC, rtol=1e-7, atol=1e-11, coverages=False):
        """Outlet and inlet gas flows (n, ng) in mol/s for operating rows phys6 (n, 6):
        P bar, VA, VB, VI mL/min, T K, W g.  theta: (p,) or (n, p); default = the prior mean.
        All rows are integrated in one stacked stiff solve (LSODA, banded Jacobian), so rows that
        share a call share the solver's steps (smooth finite-difference derivatives).  With
        adsorbed intermediates the coverages are solved at every point of the bed
        (self.coverages, warm-started from the previous point), so only the gases are integrated.
        coverages=True also returns the outlet surface coverages (n, nsf)."""
        ph = np.atleast_2d(np.asarray(phys6, float))
        n = len(ph)
        P, VA, VB, VI, T, W = ph.T
        th = self.prior_mean if theta is None else np.asarray(theta, float)
        th = np.broadcast_to(np.atleast_2d(th), (n, len(self.params))) if np.ndim(th) == 1 or len(np.atleast_2d(th)) == 1 else th
        th = np.ascontiguousarray(th)
        F0 = self.inlet(VA, VB, VI)
        FT0 = F0.sum(1)
        sc = np.broadcast_to(np.asarray(a_spec, float), (n,)) * W / FT0
        y0 = F0 / FT0[:, None]
        ng = self.ng
        nug = self.nu_g.T
        warm = dict(c=None, bad=np.zeros(n, bool))

        def state(Y):
            f = np.maximum(Y, 0.0)
            Pg = P[:, None] * f / np.maximum(f.sum(1, keepdims=True), 1e-300)
            if not self.nsf:
                return Pg, np.zeros((n, 0))
            cov, ok = self.coverages(Pg, T, th, warm["c"])
            if not ok.all():                              # retry the rows that failed from a clean surface
                c2, ok2 = self.coverages(Pg[~ok], T[~ok], th[~ok], None)
                cov[~ok], ok[~ok] = c2, ok2
            warm["c"] = cov
            warm["bad"] |= ~ok
            return Pg, cov

        calls = [0]

        def rhs(s, yv):
            calls[0] += 1
            if calls[0] > MAX_RHS:                        # a runaway (absurd kinetics during a fit): give up on it
                raise _Runaway
            Pg, cov = state(yv.reshape(n, ng))
            return (sc[:, None] * (self.rates(Pg, cov, T, th) @ nug)).ravel()

        try:
            with np.errstate(all="ignore"):
                sol = solve_ivp(rhs, (0.0, 1.0), y0.ravel(), method="LSODA", rtol=rtol, atol=atol, lband=ng - 1, uband=ng - 1)
        except _Runaway:
            sol = None
        if sol is None or not sol.success or not np.isfinite(sol.y[:, -1]).all():
            F = np.full((n, ng), np.nan)
            cov = np.full((n, self.nsf), np.nan)
        else:
            Y = sol.y[:, -1].reshape(n, ng)
            F = np.maximum(Y, 0.0) * FT0[:, None]
            cov = state(Y)[1]
            F[warm["bad"]] = np.nan                       # no steady surface found somewhere in the bed: no answer
        return (F, F0, cov) if coverages else (F, F0)

    def predict_gc(self, phys6, theta=None, a_spec=A_SPEC):
        """GC mole fractions of the measured gases (columns = self.measured, inert last)."""
        F, _ = self.simulate(phys6, theta, a_spec)
        Fm = F[:, self.meas_idx]
        return Fm / Fm.sum(1, keepdims=True)

    # ------------------------------------------------------------------ text and dicts
    def text(self):
        head = [f"feed A = {self.feed_A}"] + ([f"feed B = {self.feed_B}"] if self.feed_B else ["feed B = none"]) + \
               [f"product = {self.product}"] + ([f"unmeasured = {', '.join(self.unmeasured)}"] if self.unmeasured else []) + \
               ([f"formulas = {formulas_text(self.formulas)}"] if self.formulas else [])
        return "\n".join(head + [st.text() for st in self.steps]) + "\n"

    def to_dict(self):
        return dict(name=self.name, feed_A=self.feed_A, feed_B=self.feed_B or "", product=self.product,
                    unmeasured=list(self.unmeasured), formulas=formulas_text(self.formulas),
                    reactions=[st.to_dict() for st in self.steps])

    def describe(self):
        """Per reaction: equation, type, rate law; and the species with their roles."""
        return dict(reactions=[dict(n=j, equation=st.equation(), type=st.kind, label=MECHANISMS[st.kind]["label"],
                                    rate_law=st.rate_law(j), intermediate_step=st.kind == "elementary")
                               for j, st in enumerate(self.steps, 1)],
                    species=[dict(name=s, role=r, measured=(s in self.measured) if not is_surface(s) else False,
                                  surface=is_surface(s)) for s, r in self.roles().items()],
                    n_params=len(self.params), params=[p["name"] for p in self.params], warnings=self.warnings(),
                    balanced=list(self.balance_checked))


def parse_mechanism(text, name="mechanism", extra_gas=()):
    """A mechanism from text: optional header lines 'feed A = A', 'feed B = H2' (or 'none'),
    'product = C', 'unmeasured = X, Y', then one reaction per line (parse_step's format)."""
    steps, kw = [], {}
    for ln in str(text).splitlines():
        s = ln.split("#")[0].strip()
        if not s:
            continue
        m = re.match(r"^(feed\s*a|feed\s*b|product|unmeasured|not\s+measured|formulas?)\s*[=:]\s*(.*)$", s, re.I)
        if m and "->" not in s and "<=>" not in s:
            key, val = re.sub(r"\s+", " ", m.group(1).lower()), m.group(2).strip()
            if key == "feed a":
                kw["feed_A"] = val
            elif key == "feed b":
                kw["feed_B"] = "" if val.lower() in ("none", "-", "") else val
            elif key == "product":
                kw["product"] = val
            elif key.startswith("formula"):
                kw["formulas"] = val
            else:
                kw["unmeasured"] = _species_list(val)
            continue
        steps.append(parse_step(s))
    return Mechanism(steps, feed_A=kw.get("feed_A"), feed_B=kw.get("feed_B"), product=kw.get("product"),
                     unmeasured=kw.get("unmeasured", ()), name=name, extra_gas=extra_gas, formulas=kw.get("formulas"))


def mechanism_from_dict(d, extra_gas=()):
    """A mechanism from the page: {reactions: [rows], feed_A, feed_B, product, unmeasured, name}."""
    rows = [r for r in d.get("reactions", []) if str(r.get("lhs", "")).strip() or str(r.get("rhs", "")).strip()]
    if not rows:
        raise MechanismError("The mechanism is empty: add at least one reaction.")
    steps = []
    for k, r in enumerate(rows, 1):
        try:
            steps.append(step_from_dict(r))
        except MechanismError as e:
            raise MechanismError(f"Reaction {k}: {e}") from None
    fb = d.get("feed_B")
    no_b = isinstance(fb, str) and fb.strip().lower() in ("none", "-")
    return Mechanism(steps, feed_A=(d.get("feed_A") or None), feed_B="" if no_b else (fb or None),
                     product=d.get("product") or None, unmeasured=d.get("unmeasured") or (), name=d.get("name") or "mechanism",
                     extra_gas=extra_gas, formulas=d.get("formulas") or None)


# =================================================================================== data
def load_log(source, a_spec=A_SPEC):
    """A run log as CSV text or a path: pressure_bar, flow_A_mL_min, flow_B_mL_min, flow_I_mL_min,
    temperature_C, catalyst_g, then one gc_<species> column per gas the GC sees (any names, gc_I
    required), optionally hours_h.  Returns dict(phys (n, 6) with T in K, species [names, inert
    last], y (n, k) mole fractions renormalised, a_spec)."""
    text = source
    if isinstance(source, str) and "\n" not in source and source.lower().endswith(".csv"):
        with open(source, encoding="utf-8-sig") as fh:
            text = fh.read()
    rows = list(csv.reader(io.StringIO(str(text).lstrip("﻿"))))
    rows = [r for r in rows if any(c.strip() for c in r)]
    if len(rows) < 2:
        raise MechanismError("The log is empty: it needs a header line and at least one run.")
    head = [h.strip() for h in rows[0]]
    miss = [c for c in LOG_COLS if c not in head]
    if miss:
        raise MechanismError(f"The log is missing the column(s) {', '.join(miss)}.")
    gcols = [h for h in head if h.startswith("gc_")]
    if "gc_I" not in gcols:
        raise MechanismError("The log needs a gc_I column (the inert is the GC's internal standard).")
    species = [h[3:] for h in gcols if h != "gc_I"] + [INERT]
    gcols = [f"gc_{s}" for s in species]
    phys, y = [], []
    for k, r in enumerate(rows[1:], 2):
        try:
            v = [float(r[head.index(c)]) for c in LOG_COLS]
            g = [float(r[head.index(c)] or 0) for c in gcols]
        except (ValueError, IndexError):
            raise MechanismError(f"Line {k} of the log has a value that is not a number.") from None
        v[4] += 273.15
        phys.append(v)
        y.append(g)
    y = np.maximum(np.array(y), 0.0)
    y = y / y.sum(1, keepdims=True)
    return dict(phys=np.array(phys), species=species, y=y, a_spec=float(a_spec), n=len(phys))


def log_csv(phys, species, y):
    """phys (n, 6) with T in K, species incl. the inert last, y (n, k) -> CSV text load_log reads."""
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["run"] + LOG_COLS + [f"gc_{s}" for s in species])
    for i, (p, yy) in enumerate(zip(phys, y), 1):
        w.writerow([i, f"{p[0]:.1f}", f"{p[1]:.1f}", f"{p[2]:.1f}", f"{p[3]:.1f}", f"{p[4] - 273.15:.0f}", f"{p[5]:g}"]
                   + [f"{v:.6f}" for v in yy])
    return out.getvalue()


def align(mech, data):
    """The mechanism as it must be fitted to these data: gases the GC sees that no reaction makes are
    added (they cannot be explained, and count against the fit), gases the mechanism has but the GC
    does not report are treated as not measured.  Returns (mechanism, column index of every
    measured species in the data)."""
    extra = [s for s in data["species"] if s not in mech.gas]
    unmeas = [s for s in mech.gas if s not in data["species"]]
    m = Mechanism(mech.steps, mech.feed_A, mech.feed_B or "", mech.product, unmeasured=unmeas, name=mech.name, extra_gas=extra,
                  formulas=mech.formulas) \
        if (extra or set(unmeas) != set(mech.unmeasured)) else mech
    cols = np.array([data["species"].index(s) for s in m.measured])
    if mech.feed_B is None and np.any(data["phys"][:, 2] > 0):
        raise MechanismError("The mechanism has no feed B but the log has runs with flow_B > 0.")
    return m, cols


# =================================================================================== fitting and ranking
def fit(mech, data, n_starts=3, max_nfev=60, seed=0, theta0=None):
    """Fit the mechanism to the log (MAP least squares on every GC mole fraction).  Returns a dict:
    theta, sd, chi2 (GC noise), bic, x_noise (typical miss in units of the GC noise), per-species
    misses, fits (chi-square test at 1 %), predicted and measured GC, readable parameters."""
    m, cols = align(mech, data)
    phys, y = data["phys"], data["y"][:, cols]
    n = len(phys)
    yk = y[:, :-1]                                        # the inert is redundant (fractions sum to 1)
    sig = GC_REL * yk + GC_ABS
    noise = GC_NOISE_REL * yk + GC_NOISE_ABS
    mu, psd, lb = m.prior_mean, m.prior_sd, m.lower
    p = len(mu)
    a_spec = data.get("a_spec", A_SPEC)
    eps = 1e-4
    cache = {}

    def res_jac(th, free):
        """Residuals (GC misses then priors) and their Jacobian in the free parameters; all
        perturbed copies are simulated in one stacked call."""
        key = th.tobytes() + free.tobytes()
        if key in cache:
            return cache[key]
        fi = np.flatnonzero(free)
        TH = np.repeat(th[None], len(fi) + 1, 0)
        TH[1 + np.arange(len(fi)), fi] += eps
        Y = m.predict_gc(np.tile(phys, (len(TH), 1)), np.repeat(TH, n, 0), a_spec).reshape(len(TH), n, -1)[..., :-1]
        r0 = np.nan_to_num(((Y[0] - yk) / sig).ravel(), nan=1e3)
        J = np.nan_to_num(((Y[1:] - Y[0][None]) / eps / sig[None]).reshape(len(fi), -1).T, nan=0.0)
        out = (np.r_[r0, (th - mu) / psd], np.vstack([J, np.diag(1.0 / psd)[:, fi]]))
        cache.clear()
        cache[key] = out
        return out

    def solve(x0, free, nfev):
        fi = np.flatnonzero(free)
        full = lambda z: np.concatenate([z, x0[~free]])[np.argsort(np.r_[fi, np.flatnonzero(~free)])]
        try:
            res = least_squares(lambda z: res_jac(full(z), free)[0], np.maximum(x0[fi], lb[fi]),
                                jac=lambda z: res_jac(full(z), free)[1], bounds=(lb[fi], np.full(len(fi), np.inf)),
                                method="trf", x_scale="jac", max_nfev=nfev, xtol=1e-6, ftol=1e-6)
        except (ValueError, np.linalg.LinAlgError, RuntimeError):
            return None, np.inf
        return full(res.x), res.cost

    every = np.ones(p, bool)
    # stage 1 for surface mechanisms: hold the fast (adsorption / desorption) rate constants and all
    # step enthalpies at their starting values and fit the equilibrium constants and the slow steps -
    # the usual way into a microkinetic fit (those held numbers barely change the steady state)
    held = np.array([(pp["kind"] in ("lnk", "b") and pp["step"] is not None and m.steps[pp["step"]].is_fast_step())
                     or pp["kind"] == "h" for pp in m.params])
    staged = bool(m.nsf) and held.any() and not held.all()
    rng = np.random.default_rng(seed)
    starts = [mu.copy() if theta0 is None else np.asarray(theta0, float)]
    starts += [np.maximum(mu + psd * rng.normal(0, 0.5, p), lb) for _ in range(max(n_starts - 1, 0))]
    best, best_cost = None, np.inf
    for x0 in starts:
        if staged:
            x1, _ = solve(x0, ~held, max_nfev)
            x0 = x0 if x1 is None else x1
        x, cost = solve(x0, every, max_nfev)
        if x is not None and cost < best_cost:
            best, best_cost = x, cost
    if best is None:
        raise MechanismError("The fit failed for every starting point (the model gave no answer).")
    th = best
    r, J = res_jac(th, every)
    Yp = m.predict_gc(phys, th, a_spec)
    z = (Yp[:, :-1] - yk) / noise
    nd = z.size
    chi2 = float(np.nansum(z ** 2))
    chi2_fit = float(np.sum(r[:nd] ** 2))
    dof = max(nd - p, 1)
    H = J.T @ J
    try:
        cov = np.linalg.inv(H) * max(1.0, chi2_fit / dof)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(H) * max(1.0, chi2_fit / dof)
    sd = np.sqrt(np.maximum(np.diag(cov), 0.0))
    miss = {s: float(np.sqrt(np.mean(z[:, k] ** 2))) for k, s in enumerate(m.measured[:-1])}
    return dict(name=mech.name, mechanism=m, theta=th, sd=sd, cov=cov, chi2=chi2, n_data=nd, n_params=p,
                bic=chi2 + p * np.log(nd), x_noise=float(np.sqrt(chi2 / nd)), miss=miss,
                fits=bool(_chi2_dist.sf(chi2, dof) > FIT_LEVEL), predicted=Yp, measured=y, species=list(m.measured),
                table=parameter_table(m, th, sd), n_runs=n)


def theta_from_values(m, values, a_spec=A_SPEC):
    """A parameter vector from values in physical units, starting from the prior mean:
    'k1' (per gram at 300 °C), 'Ea1' (J/mol), 'k1red' / 'k1ox' / 'Ea1red' / 'Ea1ox' for
    Mars-van Krevelen, 'K1' (equilibrium constant at 300 °C) and 'dH1' (J/mol) for a fitted
    equilibrium, 'K_A' (adsorption constant of A at 300 °C, 1/bar)."""
    th = m.prior_mean.copy()
    for key, v in values.items():
        hit = False
        for i, p in enumerate(m.params):
            nm = p["name"]
            if p["kind"] == "lnk" and nm[3:] == key:
                th[i] = np.log(v / a_spec)
            elif p["kind"] == "b" and nm.replace("/RT_ref", "") == key:
                th[i] = v / (R * T_REF)
            elif p["kind"] == "lnKads" and nm[3:] == key:
                th[i] = np.log(v)
            elif p["kind"] == "lnKeq" and nm[3:].replace("(T_ref)", "") == key:
                th[i] = np.log(v)
            elif p["kind"] == "h" and nm[1:].replace("/RT_ref", "") == key:
                th[i] = -v / (R * T_REF)
            else:
                continue
            hit = True
        if not hit:
            raise MechanismError(f"'{key}' is not a parameter of this mechanism (they are {', '.join(p['name'] for p in m.params)}).")
    return th


def parameter_table(m, theta, sd=None, a_spec=A_SPEC):
    """Readable parameters: rate constants per gram at T_ref, activation energies in kJ/mol,
    adsorption constants in 1/bar, equilibrium constants and reaction enthalpies."""
    sd = np.zeros(len(theta)) if sd is None else sd
    out = []
    for i, p in enumerate(m.params):
        v, s = float(theta[i]), float(sd[i])
        if p["kind"] == "lnk":
            out.append(dict(name=p["name"][3:] + " at 300 °C", value=float(np.exp(v) * a_spec), unit="mol/(g·s·barⁿ)",
                            lo=float(np.exp(v - s) * a_spec), hi=float(np.exp(v + s) * a_spec)))
        elif p["kind"] == "b":
            f = R * T_REF / 1000.0
            out.append(dict(name=p["name"].replace("/RT_ref", ""), value=v * f, unit="kJ/mol", lo=(v - s) * f, hi=(v + s) * f))
        elif p["kind"] == "lnKads":
            out.append(dict(name=p["name"][3:] + " at 300 °C", value=float(np.exp(v)), unit="1/bar",
                            lo=float(np.exp(v - s)), hi=float(np.exp(v + s))))
        elif p["kind"] == "lnKeq":
            out.append(dict(name=p["name"][3:], value=float(np.exp(v)), unit="bar^Δn", lo=float(np.exp(v - s)), hi=float(np.exp(v + s))))
        else:
            f = -R * T_REF / 1000.0
            out.append(dict(name=p["name"].replace("-", "").replace("/RT_ref", "") , value=v * f, unit="kJ/mol",
                            lo=(v + s) * f, hi=(v - s) * f))
    return out


def rank(mechs, data, **kw):
    """Fit every mechanism to the same log and order them by BIC.  Adds delta_bic, weight (the
    BIC evidence weights) and a plain-word verdict to every result."""
    return rank_fits([fit(mm, data, **kw) for mm in mechs])


def rank_fits(fits):
    """Order fits of the same log by BIC and add delta_bic, weight and a verdict."""
    fits = list(fits)
    fits.sort(key=lambda f: f["bic"])
    b0 = fits[0]["bic"]
    w = np.exp(-0.5 * np.array([f["bic"] - b0 for f in fits]))
    w /= w.sum()
    for f, wk in zip(fits, w):
        f["delta_bic"] = float(f["bic"] - b0)
        f["weight"] = float(wk)
        if f["delta_bic"] == 0:
            f["verdict"] = "best supported" + ("" if f["fits"] else ", but does not fit within the GC noise")
        elif f["delta_bic"] < INDISTINGUISHABLE:
            f["verdict"] = "the data cannot tell it apart from the best"
        elif f["delta_bic"] < CLEAR_GAP:
            f["verdict"] = "worse (positive evidence against)"
        else:
            f["verdict"] = "clearly worse (very strong evidence against)"
    return fits


# =================================================================================== what a chemist asks of a fitted mechanism
def _local(m, Pg, T, theta, guess=None):
    """Rates (n, nr), gross rates and coverages at given gas pressures (no bed)."""
    T = np.atleast_1d(np.asarray(T, float))
    Pg = np.atleast_2d(Pg)
    th = np.broadcast_to(np.atleast_2d(theta), (len(T), len(m.params)))
    cov, ok = m.coverages(Pg, T, th, guess)
    r, _, gross = m.rates(Pg, cov, T, th, jac=True)
    return r, gross, cov, ok


def analyse(mech, theta, row, a_spec=A_SPEC, d=0.02):
    """Everything a chemist would measure or want to know at one set point, from a (fitted) mechanism.

    row: P bar, flow A, flow B, inert mL/min, T K, catalyst g.
    Returns a dict:
      outlet           mole-% of every gas at the outlet, conversion of feed A, molar selectivity
                       and yield of the wanted product
      mid              where the local numbers are taken: the gas half-way along the bed (so
                       products and intermediates are present, like a real bed)
      orders           apparent reaction orders of A's consumption and of the product's formation in
                       every gas present (d ln r / d ln P_i, all else fixed) - what a
                       partial-pressure-variation experiment measures
      Ea_app           apparent activation energies (kJ/mol) of the same two rates - what an
                       Arrhenius plot measures
      control          degree of rate control of every rate constant on the product's formation
                       (Campbell: d ln r / d ln k_j with the equilibrium constants fixed).  Near 1:
                       that step is the bottleneck; near 0: it does not matter; negative: speeding
                       it up slows the product (e.g. it makes a by-product or blocks sites).
                       Local (mid-bed gas), plus 'yield' and 'conversion': the same derivative of
                       the whole bed's outlet yield and conversion (what a better catalyst for that
                       step would buy at this set point).
      equilibrium      for every reversible step, Q/K = backward/forward rate: near 1 = quasi-
                       equilibrated (fast), near 0 = far from equilibrium (kinetically relevant)
      coverages        fraction of sites held by each adsorbed species (mid-bed and outlet), and
                       the most abundant surface intermediate
    """
    m = mech
    row = np.asarray(row, float)
    theta = np.asarray(theta, float)
    P, T = row[0], row[4]
    F, F0, cov_out = m.simulate(row[None], theta, a_spec, coverages=True)
    if not np.isfinite(F).all():
        raise MechanismError("The mechanism gave no answer at this set point.")
    half = row.copy()
    half[5] = row[5] / 2.0
    Fm, _ = m.simulate(half[None], theta, a_spec)
    ym = Fm[0] / Fm[0].sum()
    Pg = P * ym
    iA, iP = m.iA, m.gas.index(m.product)

    def two_rates(Pg_rows, T_rows, th_rows):
        r, _, _, ok = _local(m, Pg_rows, T_rows, th_rows)
        rA = -(r @ m.nu_g[iA])
        rP = r @ m.nu_g[iP]
        return rA, rP, ok

    r0, gross0, cov_mid, _ = _local(m, Pg[None], T, theta)
    rA0, rP0 = float(-(r0[0] @ m.nu_g[iA])), float(r0[0] @ m.nu_g[iP])
    # orders: perturb each gas present
    gases = [s for s in m.gas if s != INERT and Pg[m.gas.index(s)] > 1e-9 * P]
    rows, lab = [], []
    for s in gases:
        for f in (1 + d, 1 - d):
            q = Pg.copy()
            q[m.gas.index(s)] *= f
            rows.append(q)
            lab.append(s)
    rows = np.array(rows) if rows else np.zeros((0, m.ng))
    rA, rP, _ = two_rates(rows, np.full(len(rows), T), theta[None]) if len(rows) else (np.zeros(0), np.zeros(0), None)
    lnr = lambda v: np.log(v) if v > 0 else np.nan
    orders = []
    for k, s in enumerate(gases):
        g = np.log((1 + d) / (1 - d))
        orders.append(dict(species=s, A=(lnr(rA[2 * k]) - lnr(rA[2 * k + 1])) / g,
                           product=(lnr(rP[2 * k]) - lnr(rP[2 * k + 1])) / g))
    # apparent activation energies
    dT = 2.0
    rAT, rPT, _ = two_rates(np.vstack([Pg, Pg]), np.array([T + dT, T - dT]), theta[None])
    inv = 1.0 / (T - dT) - 1.0 / (T + dT)
    Ea = dict(A=R * (lnr(rAT[0]) - lnr(rAT[1])) / inv / 1000.0, product=R * (lnr(rPT[0]) - lnr(rPT[1])) / inv / 1000.0)
    # degree of rate control: perturb every ln k (keeps K fixed, as Campbell's definition)
    kidx = [(i, p["name"][3:]) for i, p in enumerate(m.params) if p["kind"] == "lnk"]
    TH = np.repeat(theta[None], 2 * len(kidx), 0)
    for k, (i, _) in enumerate(kidx):
        TH[2 * k, i] += d
        TH[2 * k + 1, i] -= d
    rAk, rPk, _ = two_rates(np.repeat(Pg[None], len(TH), 0), np.full(len(TH), T), TH)
    control = []
    for k, (i, name) in enumerate(kidx):
        st = m.steps[m.params[i]["step"]]
        control.append(dict(constant=name, reaction=st.equation(),
                            product=(lnr(rPk[2 * k]) - lnr(rPk[2 * k + 1])) / (2 * d),
                            A=(lnr(rAk[2 * k]) - lnr(rAk[2 * k + 1])) / (2 * d)))
    # approach to equilibrium of reversible steps
    eq = []
    for j, st in enumerate(m.steps):
        if st.reversible:
            g, r = gross0[0, j], r0[0, j]
            beta = (g - r) / (g + r) if g + r > 0 else np.nan
            eq.append(dict(reaction=st.equation(), Q_over_K=float(beta),
                           state="quasi-equilibrated" if beta > 0.9 else "far from equilibrium" if beta < 0.1 else "in between"))
    # whole-bed: how the outlet yield of the product and the conversion respond to each rate constant
    THb = np.vstack([theta[None], TH])
    Fb, F0b = m.simulate(np.repeat(row[None], len(THb), 0), THb, a_spec)
    yld = (Fb[:, iP] - F0b[:, iP]) / F0b[:, iA]
    cvb = 1 - Fb[:, iA] / F0b[:, iA]
    for k, c in enumerate(control):
        c["yield"] = (lnr(yld[1 + 2 * k]) - lnr(yld[2 + 2 * k])) / (2 * d)
        c["conversion"] = (lnr(cvb[1 + 2 * k]) - lnr(cvb[2 + 2 * k])) / (2 * d)
    surf = [dict(name=s, mid=float(cov_mid[0, k]), outlet=float(cov_out[0, k])) for k, s in enumerate(m.surf)]
    masi = max(surf, key=lambda x: x["mid"])["name"] if surf else None
    conv = 1 - F[0, iA] / F0[0, iA]
    made = F[0, iP] - F0[0, iP]
    used = F0[0, iA] - F[0, iA]
    return dict(
        outlet=dict(y={s: float(v) for s, v in zip(m.gas, F[0] / F[0].sum())}, conversion=float(conv),
                    selectivity=float(made / used) if used > 0 else float("nan"), yield_=float(made / F0[0, iA])),
        mid=dict(y={s: float(v) for s, v in zip(m.gas, ym)}, rate_A=rA0 * a_spec, rate_product=rP0 * a_spec),
        orders=orders, Ea_app=Ea, control=control, equilibrium=eq, coverages=surf, masi=masi,
        feed_A=m.feed_A, product=m.product)


def discriminating_run(fits, data=None, wide=False, n_cand=256, n_draws=6, top=3, wcat=None, seed=0, a_spec=A_SPEC):
    """The next run that would best tell the best-supported mechanisms apart.

    fits: results of fit()/rank() on the same log (ranked).  The mechanisms with at least 1 % of
    the evidence (at most `top`) are compared.  Candidate set points are spread over the range of
    the runs already made (wide=True: anywhere the rig can go, LOW-HIGH in smart/systems.py); for
    each, every mechanism predicts the GC with its fitted kinetics, and the spread of predictions
    over n_draws parameter sets drawn from each fit's uncertainty is added to the GC noise.  The
    winner maximises the evidence-weighted separation
        sum over pairs  w_i w_j  sum_species (y_i - y_j)^2 / (2 sigma_GC^2 + var_i + var_j)
    (the Box-Hill idea).  Returns the set point, what each mechanism predicts there, and the
    separation in units of the GC noise."""
    fs = [f for f in fits if f.get("weight", 1.0) >= 0.01][:top]
    if len(fs) < 2:
        fs = list(fits[:2])
    if len(fs) < 2:
        raise MechanismError("Give at least two mechanisms to compare.")
    phys = data["phys"] if data is not None else None
    if wide or phys is None:
        lo, hi = LOW.copy(), HIGH.copy()
    else:
        k5 = phys[:, :5]
        lo, hi = np.maximum(k5.min(0), LOW), np.minimum(k5.max(0), HIGH)
        hi = np.maximum(hi, lo + 1e-6)
    W = float(wcat if wcat is not None else (np.median(phys[:, 5]) if phys is not None else 1.0))
    u = qmc.Sobol(5, seed=seed).random(n_cand)
    x = lo + u * (hi - lo)
    x[:, 0] = np.exp(np.log(lo[0]) + u[:, 0] * np.log(hi[0] / lo[0]))
    if any(f["mechanism"].feed_B is None for f in fs):
        x[:, 2] = 0.0
    x[:, 1:4] = np.round(x[:, 1:4] * 2) / 2
    x[:, 4] = np.round(x[:, 4])
    cand = np.column_stack([x, np.full(n_cand, W)])
    species = list(fs[0]["species"])
    rng = np.random.default_rng(seed)
    means, varis = [], []
    for f in fs:
        m = f["mechanism"]
        cols = [m.measured.index(s) for s in species]
        try:
            Lc = np.linalg.cholesky(f["cov"] + 1e-12 * np.eye(len(f["theta"])))
            draws = f["theta"] + (Lc @ rng.standard_normal((len(f["theta"]), n_draws))).T
        except np.linalg.LinAlgError:
            draws = np.repeat(f["theta"][None], n_draws, 0)
        TH = np.vstack([f["theta"][None], draws])
        Y = m.predict_gc(np.tile(cand, (len(TH), 1)), np.repeat(TH, n_cand, 0), a_spec)
        Y = Y.reshape(len(TH), n_cand, -1)[..., cols]
        means.append(Y[0])
        varis.append(np.nanvar(Y[1:], axis=0))
    w = np.array([f.get("weight", 1.0) for f in fs])
    score = np.zeros(n_cand)
    sep = np.zeros(n_cand)
    for i in range(len(fs)):
        for j in range(i + 1, len(fs)):
            ybar = 0.5 * (means[i] + means[j])
            sg = GC_NOISE_REL * ybar + GC_NOISE_ABS
            dd = (means[i] - means[j]) ** 2 / (2 * sg ** 2 + varis[i] + varis[j])
            dd = np.nan_to_num(dd[:, :-1], nan=0.0).sum(1)              # the inert carries no extra information
            score += w[i] * w[j] * dd
            if i == 0 and j == 1:
                sep = np.sqrt(dd)
    k = int(np.argmax(score))
    gap = np.abs(means[0][k] - means[1][k]) / (GC_NOISE_REL * 0.5 * (means[0][k] + means[1][k]) + GC_NOISE_ABS)
    s_big = species[int(np.nanargmax(gap[:-1]))]
    return dict(run=dict(P=float(cand[k, 0]), VA=float(cand[k, 1]), VB=float(cand[k, 2]), VI=float(cand[k, 3]),
                         T_C=float(cand[k, 4] - 273.15), wcat=W),
                mechanisms=[f["name"] for f in fs], species=species,
                predicted=[{s: float(v) for s, v in zip(species, mu[k])} for mu in means],
                separation=float(sep[k]), biggest=s_big,
                message=(f"At this set point '{fs[0]['name']}' and '{fs[1]['name']}' differ by {sep[k]:.1f}× the GC noise "
                         f"(most in {s_big}). " + ("One run should settle it." if sep[k] > 3 else
                         "A repeat or two will be needed." if sep[k] > 1 else
                         "Even here they barely differ: widen the range (rig limits) or accept that the data cannot separate them.")),
                wide=bool(wide))


# =================================================================================== the possible mechanisms of the fixed bed
TEMPLATES = [
    dict(key="project", name="The project's complex network (power law)",
         text="feed A = A\nfeed B = B\nproduct = C\n"
              "A + B <=> C ; type=power_law ; dH=-120000 ; dS=-170\n"
              "C + B -> E ; type=power_law\nA -> D ; type=power_law\n",
         about="What the advisor uses today: A + B ⇌ C (reversible, exothermic), the over-reaction C + B → E and "
               "cracking A → D, each with a power-law rate."),
    dict(key="lh", name="Langmuir–Hinshelwood A + B → C with a side reaction",
         text="feed A = A\nfeed B = B\nproduct = C\nA + B -> C ; type=lh\nA -> D ; type=lh\n",
         about="Both reactants adsorb on the same sites and react there; the product competes for the sites. The two "
               "reactions share one adsorption constant per gas."),
    dict(key="er", name="Eley–Rideal A + B → C",
         text="feed A = A\nfeed B = B\nproduct = C\nA + B -> C ; type=eley_rideal\nA -> D ; type=power_law\n",
         about="A is adsorbed, B reacts with it straight from the gas: the rate keeps rising with B."),
    dict(key="consecutive", name="Through a gas-phase intermediate: A → X → C",
         text="feed A = A\nfeed B = B\nproduct = C\nA + B -> X ; type=lh\nX + B -> C ; type=lh\nA -> D ; type=power_law\n",
         about="A half-hydrogenated (or half-oxidised) intermediate X leaves the surface, re-adsorbs and reacts on. "
               "Untick 'GC sees it' for X if your GC cannot measure it."),
    dict(key="microkinetic", name="Elementary steps with adsorbed intermediates",
         text="feed A = A\nfeed B = B\nproduct = C\n"
              "A + * <=> A* ; type=elementary\nB + * <=> B* ; type=elementary\n"
              "A* + B* -> C* + * ; type=elementary\nC* <=> C + * ; type=elementary\n",
         about="The Langmuir–Hinshelwood mechanism written as its steps: adsorption of A and B, surface reaction, "
               "desorption of C. Nothing is assumed about which step is slow; the coverages are solved."),
    dict(key="dissociative", name="Hydrogenation with H₂ splitting on the metal",
         text="feed A = A\nfeed B = H2\nproduct = C\nA + H2 -> C ; type=lh_dissociative ; dissociative=H2\n"
              "C + H2 -> E ; type=lh_dissociative ; dissociative=H2\n",
         about="H2 adsorbs as 2 H*: half order in H2. The second reaction over-hydrogenates the product."),
    dict(key="dissociative_steps", name="Hydrogenation as elementary steps (H₂ → 2 H*, A* + H* → AH*)",
         text="feed A = A\nfeed B = H2\nproduct = C\nunmeasured = \n"
              "H2 + 2 * <=> 2 H* ; type=elementary\nA + * <=> A* ; type=elementary\n"
              "A* + H* -> AH* + * ; type=elementary\nAH* + H* -> C + 2 * ; type=elementary\n",
         about="Two hydrogen additions through the adsorbed intermediate AH* (the half-hydrogenated state)."),
    dict(key="mvk", name="Selective oxidation (Mars–van Krevelen) with over-oxidation",
         text="feed A = A\nfeed B = O2\nproduct = C\nA + O2 -> C ; type=mvk\nC + O2 -> E ; type=mvk\n",
         about="A takes lattice oxygen from a reducible oxide; O2 refills the vacancies. The product burns on to E."),
]


def template(key):
    for t in TEMPLATES:
        if t["key"] == key:
            return parse_mechanism(t["text"], name=t["name"])
    raise MechanismError(f"Unknown template '{key}'.")
