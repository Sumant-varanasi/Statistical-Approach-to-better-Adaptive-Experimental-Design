"""
Building blocks: a reaction network put together from a few kinds of block instead of typed text.

Why this exists
---------------
The twin has two feeds (MFC A and MFC B) and an inert.  With so few inputs, every reaction that can
happen in the bed is one of a handful of shapes:

    join        R1 + R2 -> P            two species become one            (A + B -> C,  X + B -> C)
    change      R1 -> P                 one species rearranges            (A -> D,  X -> C)
    double      2 R1 -> P               two of the same join              (2 A -> D)
    break up    R1 -> P + Q             one species splits, Q is set free (C -> D + B)
    swap        R1 + R2 -> P + Q        two react, Q is set free          (X + A -> C + B)

A block is one of these with a few switches the chemist sets:

    what it gives   the wanted product, an unwanted product, an intermediate, or a species that
                    is already in the network (a second route to it)
    reversible      runs both ways and stops at its equilibrium
    intermediate    reaches the outlet (the GC sees it) or does not (it reacts away in the bed)

Names are fixed, so nothing has to be typed and every part of the twin knows what a species is:

    A, B            the two feeds                       I   the inert (internal standard)
    C               the wanted product
    D, E, F, ...    unwanted products
    X, Y, Z, ...    intermediates

What the physics adds (nothing below is fitted or learned)
-----------------------------------------------------------
*  Mass balance.  A is one A-unit, B one B-unit.  Every new species gets its composition from the
   block that makes it (A + B -> X makes X = AB; X + B -> C makes C = AB2), and every other block
   that touches it must agree, or the network is refused with the two blocks named.
*  Reachability.  A block whose reactant is neither fed nor made can never run; an intermediate
   that nothing uses is not an intermediate.  Both are said in plain words.
*  Thermodynamic consistency.  Every species carries a (placeholder) enthalpy and entropy of
   formation, set by the block that first makes it; the heat and the equilibrium constant of every
   other block then follow from Hess's law, so two routes to the same species can never disagree.
*  Hidden intermediates.  An intermediate that does not reach the outlet is used up as fast as it
   is made (pseudo-steady state).  When exactly one one-way block uses it up, the two steps are
   exactly one overall reaction running at the rate of the step that makes it; the advisor works
   with that overall reaction.  Otherwise the intermediate has to be seen by the GC.

A network of blocks compiles to both engines of the twin:

    to_mechanism(net)   -> smart.mechanisms   (predict, fit and rank, rate analysis; any rate-law type)
    to_system(net)      -> smart.systems      (the advisor: profit, planning, the virtual reactor)

ALL NUMBERS ARE PLACEHOLDERS, like the rest of the twin.
"""
import math
import types
import numpy as np
from . import discovery as D
from . import mechanisms as M
from .systems import R, T_REF, theta_from, base_case, LOW, HIGH

FEEDS = ("A", "B")
WANTED = "C"
INERT = "I"
UNWANTED_NAMES = ("D", "E", "F", "G", "H", "J", "K", "L")
INTERMEDIATE_NAMES = ("X", "Y", "Z", "W", "V", "U")
ALL_NAMES = FEEDS + (WANTED,) + UNWANTED_NAMES + INTERMEDIATE_NAMES
MAX_BLOCKS = 8
T_SHOW = 573.15                         # equilibrium constants are quoted at 300 C

RATE_TYPES = ("power_law", "lh", "eley_rideal", "zero_order")       # what a block may use in the mechanism builder
BASE_PRICES = dict(v_C=1.0, c_feed=0.20, c_inert=0.02, c_comp=0.03, c_cat=3.0)
DISPOSAL = dict(unwanted=0.10, intermediate=0.05)                    # per mmol leaving the reactor
FEED_S = dict(A=300.0, B=200.0)                                      # entropies of the feeds (as discovery.SPECIES_TABLE)
# heat (J/mol) and entropy (J/mol/K) of a block that makes a NEW species, by the change in the number of molecules
THERMO_DEFAULT = {-1: (-100e3, -150.0), 0: (-20e3, 0.0), 1: (100e3, 150.0)}
# virtual-reactor kinetics of a block (k at 300 C per gram, Ea in kJ/mol) by what the block does
KINETICS_DEFAULT = dict(main=(3.0e-6, 70.0), to_intermediate=(3.0e-6, 70.0), from_intermediate=(3.0e-6, 80.0),
                        over=(3.0e-7, 120.0), side=(1.0e-6, 150.0))
TRUE_SITE_BLOCKING = dict(K_inhib=0.02, e_inhib=8.0, K_A=0.005)      # the virtual reactor's hidden adsorption (as SIMPLE)

SHAPES = [
    dict(key="join", label="Join", pattern="R1 + R2 → P", words="two species become one",
         example="A + B → C"),
    dict(key="change", label="Change", pattern="R1 → P", words="one species rearranges into another",
         example="A → D"),
    dict(key="double", label="Double", pattern="2 R1 → P", words="two of the same species join",
         example="2 A → D"),
    dict(key="break", label="Break up", pattern="R1 → P + Q", words="one species splits and sets Q free",
         example="C → D + B"),
    dict(key="swap", label="Swap", pattern="R1 + R2 → P + Q", words="two species react and set Q free",
         example="X + A → C + B"),
]


class BlockError(ValueError):
    """A block or network that cannot be used, with a message in plain words."""


# =================================================================================== names and small helpers
def role_of(name):
    """'feed', 'wanted', 'unwanted', 'intermediate' or 'inert', from the name alone."""
    if name in FEEDS:
        return "feed"
    if name == WANTED:
        return "wanted"
    if name in UNWANTED_NAMES:
        return "unwanted"
    if name in INTERMEDIATE_NAMES:
        return "intermediate"
    if name == INERT:
        return "inert"
    raise BlockError(f"'{name}' is not a species name of the block builder. Feeds are A and B, the wanted product is C, "
                     f"unwanted products are {', '.join(UNWANTED_NAMES[:4])}, …, intermediates are "
                     f"{', '.join(INTERMEDIATE_NAMES[:3])}, ….")


ROLE_WORDS = dict(feed="feed", wanted="wanted product", unwanted="unwanted product", intermediate="intermediate",
                  inert="inert (internal standard)")


def formula(comp, pretty=False):
    """{'A': 1, 'B': 2} -> 'AB2' (or 'AB₂')."""
    sub = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
    out = ""
    for a in ("A", "B"):
        n = int(comp.get(a, 0))
        if n:
            out += a + ("" if n == 1 else (str(n).translate(sub) if pretty else str(n)))
    return out or "–"


def _num(v, what, lo=None, hi=None):
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise BlockError(f"{what} must be a number.") from None
    if not math.isfinite(x) or (lo is not None and x < lo) or (hi is not None and x > hi):
        rng = f" between {lo:g} and {hi:g}" if lo is not None and hi is not None else ""
        raise BlockError(f"{what} must be a number{rng}.")
    return x


def _side(counts):
    return " + ".join((f"{c} " if c != 1 else "") + s for s, c in counts.items())


def equation(b, pretty=True):
    """'A + B ⇌ C' for a normalised block."""
    arrow = ("⇌" if b["reversible"] else "→") if pretty else ("<=>" if b["reversible"] else "->")
    return f"{_side(_count(b['reacts']))} {arrow} {_side(_count([b['gives']] + ([b['releases']] if b['releases'] else [])))}"


def _count(names):
    out = {}
    for s in names:
        out[s] = out.get(s, 0) + 1
    return out


def shape_of(b):
    two, rel = len(b["reacts"]) == 2, bool(b["releases"])
    if two and rel:
        return "swap"
    if rel:
        return "break"
    if two:
        return "double" if b["reacts"][0] == b["reacts"][1] else "join"
    return "change"


# =================================================================================== reading a network
def _reacts(v, k):
    if isinstance(v, str):
        parts = []
        for term in v.replace("⇌", "+").split("+"):
            t = term.strip()
            if not t:
                continue
            n, name = (int(t.split()[0]), t.split()[1]) if len(t.split()) == 2 and t.split()[0].isdigit() else (1, t)
            parts += [name] * n
        v = parts
    v = [str(s).strip() for s in (v or []) if str(s).strip()]
    if not 1 <= len(v) <= 2:
        raise BlockError(f"Block {k}: choose one or two species that react.")
    return v


def normalise(net):
    """The network as the page sends it -> a clean dict (unknown keys dropped, numbers checked).
    Raises BlockError for anything malformed; an incomplete network (no product yet) is fine."""
    net = net or {}
    blocks = []
    raw = net.get("blocks") or []
    if len(raw) > MAX_BLOCKS:
        raise BlockError(f"At most {MAX_BLOCKS} blocks: each one adds two kinetic numbers that the runs have to pin down.")
    for k, b in enumerate(raw, 1):
        reacts = _reacts(b.get("reacts"), k)
        gives = str(b.get("gives") or "").strip()
        rel = str(b.get("releases") or "").strip()
        for s in reacts + [gives] + ([rel] if rel else []):
            if not s:
                raise BlockError(f"Block {k}: choose what the block gives.")
            if s == INERT:
                raise BlockError(f"Block {k}: I is the inert gas; it does not react.")
            role_of(s)
        if role_of(gives) == "feed":
            raise BlockError(f"Block {k}: a block cannot give the feed {gives}; if the reaction runs backwards, switch "
                             "'reversible' on in the block that uses it.")
        if gives in reacts or (rel and (rel in reacts or rel == gives)):
            raise BlockError(f"Block {k}: a species appears on both sides. Write the net reaction.")
        rate = str(b.get("rate") or "power_law")
        if rate not in RATE_TYPES:
            raise BlockError(f"Block {k}: unknown rate-law type '{rate}'.")
        blocks.append(dict(reacts=reacts, gives=gives, releases=rel, reversible=bool(b.get("reversible")), rate=rate,
                           k=_num(b.get("k"), f"Block {k}: the rate constant", 1e-12, 1.0),
                           Ea=_num(b.get("Ea"), f"Block {k}: the activation energy (kJ/mol)", 5.0, 400.0),
                           dH=_num(b.get("dH"), f"Block {k}: the heat of reaction (kJ/mol)", -1000.0, 1000.0),
                           dS=_num(b.get("dS"), f"Block {k}: the entropy of reaction (J/mol/K)", -1000.0, 1000.0)))
    seen = {}
    for k, b in enumerate(blocks, 1):
        key = " = ".join(sorted([_side(dict(sorted(_count(b["reacts"]).items()))),
                                 _side(dict(sorted(_count([b["gives"]] + ([b["releases"]] if b["releases"] else [])).items())))]))
        if key in seen:
            raise BlockError(f"Blocks {seen[key]} and {k} are the same reaction (a reaction and its reverse count as one). "
                             "Keep one block and switch 'reversible' on if it runs both ways.")
        seen[key] = k
    species = {}
    given = {q["gives"] for q in blocks}
    for s, v in (net.get("species") or {}).items():
        role = role_of(str(s))
        if str(s) not in given:
            continue
        v = v or {}
        entry = {}
        if role == "intermediate" and "outlet" in v and not v["outlet"]:
            entry["outlet"] = False                              # reaching the outlet is the default: not stored
        cost = _num(v.get("disposal"), f"The disposal cost of {s}", 0.0, 1e6)
        if cost is not None and role in ("unwanted", "intermediate"):
            entry["disposal"] = cost
        if entry:
            species[str(s)] = entry
    return dict(name=str(net.get("name") or "my reaction").strip()[:60] or "my reaction", blocks=blocks, species=species)


def reaches_outlet(net, name):
    """Does the GC see this species?  Everything except an intermediate switched to 'does not reach the outlet'."""
    return bool(net["species"].get(name, {}).get("outlet", True))


def next_names(net):
    """The names the next new unwanted product and the next new intermediate would get."""
    used = {b["gives"] for b in net["blocks"]}
    free = lambda pool: next((s for s in pool if s not in used), None)
    return dict(unwanted=free(UNWANTED_NAMES), intermediate=free(INTERMEDIATE_NAMES))


# =================================================================================== the physics checks
def _resolve(net):
    """Compositions, formation enthalpies and entropies of every species, in the order the blocks can run.

    Returns (comp, H, S, order, stuck): order = block indices that can run, stuck = {block index: missing species}.
    Raises BlockError when two blocks disagree on what a species is made of."""
    comp = {"A": {"A": 1, "B": 0}, "B": {"A": 0, "B": 1}}
    H, S = {"A": 0.0, "B": 0.0}, dict(FEED_S)
    first, order, pending = {}, [], list(range(len(net["blocks"])))
    moved = True
    while pending and moved:
        moved = False
        for j in list(pending):
            b = net["blocks"][j]
            need = b["reacts"] + ([b["releases"]] if b["releases"] else [])
            if any(s not in comp for s in need):
                continue
            c = {a: sum(comp[s][a] for s in b["reacts"]) - (comp[b["releases"]][a] if b["releases"] else 0) for a in ("A", "B")}
            eq = equation(b)
            if min(c.values()) < 0 or sum(c.values()) == 0:
                raise BlockError(f"Block {j + 1} ({eq}) does not balance: setting {b['releases']} free would leave "
                                 f"nothing for {b['gives']} ({b['releases']} is {formula(comp[b['releases']], True)}, the "
                                 f"reactants hold {formula({a: sum(comp[s][a] for s in b['reacts']) for a in ('A', 'B')}, True)}).")
            g = b["gives"]
            dn = 1 + (1 if b["releases"] else 0) - len(b["reacts"])
            h_in = sum(H[s] for s in b["reacts"]) - (H[b["releases"]] if b["releases"] else 0.0)
            s_in = sum(S[s] for s in b["reacts"]) - (S[b["releases"]] if b["releases"] else 0.0)
            if g in comp:
                if comp[g] != c:
                    raise BlockError(
                        f"Block {j + 1} ({eq}) does not balance: {g} is {formula(comp[g], True)} (set by block "
                        f"{first[g] + 1}, {equation(net['blocks'][first[g]])}), but this block would make "
                        f"{formula(c, True)}. Give a new species instead, or change what reacts.")
            else:
                dH0, dS0 = THERMO_DEFAULT[dn]
                dH = b["dH"] * 1000.0 if b["dH"] is not None else dH0
                dS = b["dS"] if b["dS"] is not None else dS0
                comp[g], first[g] = c, j
                H[g], S[g] = h_in + dH, s_in + dS
            order.append(j)
            pending.remove(j)
            moved = True
    stuck = {j: [s for s in net["blocks"][j]["reacts"] + ([net["blocks"][j]["releases"]] if net["blocks"][j]["releases"] else [])
                 if s not in comp] for j in pending}
    return comp, H, S, order, stuck, first


HEAT_SMALL = 5e3          # J/mol: a block with less than this is said to give "hardly any heat"
HEAT_CHOICES = dict(exo=-80.0, endo=80.0, neutral=0.0)     # kJ/mol offered by the page when only the direction is known
CP_GAS = 35.0             # J/mol/K, as ReactionSystem.CP_GAS (the adiabatic temperature rise)


def heat_word(dH):
    """The direction of a heat of reaction (J/mol) in plain words."""
    return "gives off heat" if dH < -HEAT_SMALL else "takes in heat" if dH > HEAT_SMALL else "hardly any heat"


def equilibrium_ceiling(b, dH, dS, T, P, y_inert=0.0):
    """The largest fraction of a block's reactants that can react at temperature(s) T (K): the equilibrium of
    the block on its own, starting from its reactants in the proportions it uses them, at P bar with a mole
    fraction y_inert of inert in the feed.  The law of mass action in partial pressures (bar), as in the rate
    laws:  product of p_products / product of p_reactants = K(T) = exp(-dH / RT + dS / R)."""
    T = np.atleast_1d(np.asarray(T, float))
    lnK = -dH / (R * T) + dS / R
    cnt = [b["reacts"].count(sp) for sp in sorted(set(b["reacts"]))]
    n_r, n_p = len(b["reacts"]), 1 + bool(b.get("releases"))
    n_i = n_r * y_inert / max(1.0 - y_inert, 1e-9)
    lo, hi = np.full(T.shape, 1e-12), np.full(T.shape, 1.0 - 1e-12)
    for _ in range(60):                                  # bisection: the quotient rises steadily with the extent
        x = 0.5 * (lo + hi)
        tot = n_r * (1.0 - x) + n_p * x + n_i
        lnQ = n_p * np.log(x * P / tot) - sum(c * np.log(c * (1.0 - x) * P / tot) for c in cnt)
        up = lnQ < lnK
        lo, hi = np.where(up, x, lo), np.where(up, hi, x)
    return 0.5 * (lo + hi)


def heat_report(net, order, H, S):
    """What the heat of reaction of every block means, for the page: the direction in words, the temperature
    rise it causes, and for a reversible block the equilibrium ceiling over the temperature range of the
    reactor (at the base-case pressure and dilution)."""
    P0, VA0, VB0, VI0, _ = base_case(0)
    tot = VA0 + VB0 + VI0
    yA, yI = VA0 / tot, VI0 / tot
    Tg = np.linspace(LOW[4], HIGH[4], 41)
    c = lambda t: t - 273.15
    out = dict(P=float(P0), y_inert=round(float(yI), 3), T_C=[round(float(c(t)), 1) for t in Tg], blocks=[], any_reversible=False)
    for j, b in enumerate(net["blocks"]):
        if j not in order:
            continue
        dH, dS = _thermo(b, H, S)
        word = heat_word(dH)
        item = dict(n=j + 1, equation=equation(b), dH_kJ=round(dH / 1000.0, 1), word=word, reversible=bool(b["reversible"]),
                    role=card(net, j)["role"], rise_10=round(float(0.10 * yA * (-dH) / CP_GAS), 0))
        kj = f"{dH / 1000.0:+.0f} kJ/mol"
        if b["reversible"]:
            x = equilibrium_ceiling(b, dH, dS, Tg, P0, yI)
            item["ceiling"] = [round(float(100 * v), 1) for v in x]
            x_lo, x_hi = 100 * x[0], 100 * x[-1]
            cross = np.nonzero((x[:-1] - 0.9) * (x[1:] - 0.9) < 0)[0]
            if len(cross):
                i = int(cross[0])
                item["T90_C"] = round(float(c(Tg[i] + (0.9 - x[i]) / (x[i + 1] - x[i]) * (Tg[i + 1] - Tg[i]))), 0)
            pct = lambda v: "over 99 %" if v > 99.4 else "under 1 %" if v < 0.6 else f"{v:.0f} %"
            ends = (f"at {P0:g} bar at most {pct(x_lo)} of its reactants can react at {c(Tg[0]):.0f} °C and "
                    f"{pct(x_hi)} at {c(Tg[-1]):.0f} °C")
            if word == "gives off heat":
                item["sentence"] = (f"Gives off heat ({kj}) and runs both ways, so heating pushes it back: {ends}. "
                                    f"The advisor knows this ceiling, so it does not chase conversion with temperature.")
            elif word == "takes in heat":
                item["sentence"] = (f"Takes in heat ({kj}) and runs both ways, so heating pushes it forward: {ends}. "
                                    f"The advisor knows it needs heat to go far.")
            else:
                item["sentence"] = (f"Hardly any heat ({kj}): it runs both ways but its equilibrium barely moves with "
                                    f"temperature ({ends}).")
            out["any_reversible"] = True
        elif word == "gives off heat":
            item["sentence"] = (f"Gives off heat ({kj}): it warms the bed, about {item['rise_10']:.0f} K for every 10 % of "
                                f"the A fed (base case) that goes through this block, if none of the heat is removed. "
                                f"It runs one way, so temperature only changes its speed.")
        elif word == "takes in heat":
            item["sentence"] = (f"Takes in heat ({kj}): it cools the bed, about {-item['rise_10']:.0f} K for every 10 % of "
                                f"the A fed (base case) that goes through this block. It runs one way, so temperature only "
                                f"changes its speed.")
        else:
            item["sentence"] = f"Hardly any heat ({kj}): it neither warms nor cools the bed noticeably."
        out["blocks"].append(item)
    return out


def _thermo(b, H, S):
    dH = H[b["gives"]] + (H[b["releases"]] if b["releases"] else 0.0) - sum(H[s] for s in b["reacts"])
    dS = S[b["gives"]] + (S[b["releases"]] if b["releases"] else 0.0) - sum(S[s] for s in b["reacts"])
    return float(dH), float(dS)


def _kind(net, b):
    """What a block does, for its default kinetics and its name on the page."""
    g = role_of(b["gives"])
    if WANTED in b["reacts"]:
        return "over"
    if g == "wanted":
        return "from_intermediate" if any(role_of(s) == "intermediate" for s in b["reacts"]) else "main"
    if g == "intermediate":
        return "to_intermediate"
    return "side"


def kinetics(net, j):
    """(k at 300 C per gram, Ea in J/mol) of block j: what the user typed, else the default for what it does."""
    b = net["blocks"][j]
    k0, e0 = KINETICS_DEFAULT[_kind(net, b)]
    return (b["k"] if b["k"] is not None else k0), 1000.0 * (b["Ea"] if b["Ea"] is not None else e0)


def rate_law(b, n=None):
    """'r1 = k1 · P_A · P_B' or 'r1 = k1 (P_A · P_B − P_C / K1)' (the power-law form the advisor uses)."""
    n = "" if n is None else str(n)
    p = lambda cnt: " · ".join(f"P_{s}" + (f"^{c}" if c != 1 else "") for s, c in cnt.items())
    fwd = p(_count(b["reacts"]))
    if b["reversible"]:
        return f"r{n} = k{n} ({fwd} − {p(_count([b['gives']] + ([b['releases']] if b['releases'] else [])))} / K{n})"
    return f"r{n} = k{n} · {fwd}"


def sentence(net, b):
    """The block in plain words."""
    r, g, q = b["reacts"], b["gives"], b["releases"]
    what = {"wanted": f"your product {g}", "unwanted": f"the unwanted product {g}",
            "intermediate": f"the intermediate {g}"}[role_of(g)]
    sh = shape_of(b)
    if sh == "join":
        s = f"{r[0]} and {r[1]} join to give {what}"
    elif sh == "double":
        s = f"two {r[0]} join to give {what}"
    elif sh == "change":
        s = f"{r[0]} turns into {what}"
    elif sh == "break":
        s = f"{r[0]} breaks up into {what} and {q}"
    else:
        s = f"{r[0]} and {r[1]} give {what} and set {q} free"
    if WANTED in r:
        s += " (this uses up your product)"
    if role_of(g) == "intermediate":
        s += ", which reaches the outlet" if reaches_outlet(net, g) else ", which does not reach the outlet"
    return s + ("; it runs both ways and stops at its equilibrium." if b["reversible"] else ".")


def card(net, j):
    """Name and role of block j as the page's chemistry cards show them."""
    b = net["blocks"][j]
    kind, g = _kind(net, b), role_of(b["gives"])
    mains = [i for i, q in enumerate(net["blocks"]) if q["gives"] == WANTED]
    if kind == "over":
        name, role = "Over-reaction", "destroys your product"
    elif g == "wanted":
        name, role = ("Main reaction" if j == mains[0] else "Another route to C"), "wanted"
    elif g == "intermediate":
        name, role = f"Makes the intermediate {b['gives']}", "intermediate step"
    else:
        name, role = "Side reaction", "unwanted by-product"
    return dict(name=name, eq=equation(b), role=role + (", reversible" if b["reversible"] else ""))


def check(net):
    """Everything the page shows about a network of blocks.  Never raises for a network that is merely
    incomplete: those gaps are listed in `todo`.  Raises BlockError for a network that is wrong."""
    net = normalise(net)
    comp, H, S, order, stuck, first = _resolve(net)
    blocks = net["blocks"]
    made = {b["gives"] for b in blocks} | {b["releases"] for b in blocks if b["releases"]}
    used = {s for b in blocks for s in b["reacts"]}
    errors, todo, notes = [], [], []
    for j, miss in stuck.items():
        errors.append(f"Block {j + 1} ({equation(blocks[j])}) can never run: {' and '.join(dict.fromkeys(miss))} is neither "
                      f"fed nor made by another block. Add the block that makes it first.")
    if not blocks:
        todo.append("No blocks yet. Start with what A and B do: pick a ready-made block, or build one.")
    elif WANTED not in comp:
        todo.append("Nothing makes the wanted product C yet. Add the block that gives C.")
    for s in INTERMEDIATE_NAMES:
        if s in comp and s not in used:
            todo.append(f"{s} is an intermediate, but no block uses it. Add what {s} turns into (for example "
                        f"{s} → C), or give an unwanted product instead of an intermediate.")
    for s in FEEDS:
        if blocks and s not in used:
            notes.append(f"{s} is fed but takes part in no reaction: it only dilutes the gas.")
    for j in order:
        b = blocks[j]
        if b["gives"] in first and first[b["gives"]] != j and (b["dH"] is not None or b["dS"] is not None):
            dH, dS = _thermo(b, H, S)
            notes.append(f"Block {j + 1}: its heat of reaction follows from the other blocks (Hess's law): "
                         f"{dH / 1000:.0f} kJ/mol; the value typed here is not used.")
    if len(blocks) > 5:
        notes.append(f"{len(blocks)} reactions mean {2 * len(blocks)} kinetic numbers to learn: a campaign of about 25 runs "
                     "may not pin them all down. The advice then leans on the starting guesses.")
    names = ["A", "B"] + [s for s in (WANTED,) + UNWANTED_NAMES + INTERMEDIATE_NAMES if s in comp]
    sp_rows = []
    for s in names:
        role = role_of(s)
        by = [j + 1 for j, b in enumerate(blocks) if b["gives"] == s or b["releases"] == s]
        to = [j + 1 for j, b in enumerate(blocks) if s in b["reacts"]]
        words = ROLE_WORDS[role]
        if role == "intermediate":
            words += " (reaches the outlet)" if reaches_outlet(net, s) else " (does not reach the outlet)"
        elif role == "feed":
            words = f"fed by MFC {s}"
        sp_rows.append(dict(name=s, role=role, words=words, formula=formula(comp[s], True), made_by=by, used_by=to,
                            outlet=reaches_outlet(net, s) if role == "intermediate" else True,
                            disposal=(net["species"].get(s, {}).get("disposal", DISPOSAL[role])
                                      if role in ("unwanted", "intermediate") else None)))
    rows = []
    for j, b in enumerate(blocks):
        row = dict(n=j + 1, equation=equation(b), shape=shape_of(b), rate_law=rate_law(b, j + 1), runs=j in order,
                   card=card(net, j), **b)
        if j in order:
            dH, dS = _thermo(b, H, S)
            k, Ea = kinetics(net, j)
            row.update(sentence=sentence(net, b), dH_kJ=round(dH / 1000.0, 1), dS_J=round(dS, 1), heat=heat_word(dH),
                       K_300C=float(np.exp(np.clip(-dH / (R * T_SHOW) + dS / R, -60, 60))) if b["reversible"] else None,
                       thermo_free=first.get(b["gives"]) == j, k_used=k, Ea_used=Ea / 1000.0, kind=_kind(net, b))
        rows.append(row)
    ready = bool(blocks) and not errors and not todo
    out = dict(network=net, ready=ready, errors=errors, todo=todo, notes=notes, species=sp_rows, blocks=rows,
               next=next_names(net), balance=[f"{r['name']} = {r['formula']}" for r in sp_rows if r["role"] != "feed"],
               suggestions=suggestions(net, comp), text=network_text(net), advisor=None, mechanism=None,
               heat=heat_report(net, order, H, S))
    if ready:
        out["mechanism"] = to_mechanism(net)
        try:
            cs = to_system(net)
            out["advisor"] = dict(ok=True, reactions=cs["cards"], lumped=cs["lumped"], notes=cs["notes"],
                                  species=cs["system"].species)
        except BlockError as e:
            out["advisor"] = dict(ok=False, why=str(e))
    return out


def network_text(net):
    return "; ".join(equation(b) for b in net["blocks"]) or "no blocks yet"


# =================================================================================== what could be added next
def suggestions(net, comp=None):
    """Ready-made blocks that make sense for the network as it stands (every one balances and is not there yet)."""
    if comp is None:
        comp = _resolve(net)[0]
    blocks = net["blocks"]
    nx = next_names(net)
    used = {s for b in blocks for s in b["reacts"]}
    have = {tuple(sorted(b["reacts"])) + ("->", b["gives"], b["releases"]) for b in blocks}
    out = []

    def add(reacts, gives, why, releases=""):
        if gives is None or any(s not in comp for s in reacts) or (releases and releases not in comp):
            return
        if gives in reacts or tuple(sorted(reacts)) + ("->", gives, releases) in have:
            return
        if any(sorted(q["reacts"]) == sorted(reacts) and role_of(q["gives"]) == role_of(gives) for q in blocks):
            return                                                # these reactants already give a species of this kind
        c = {a: sum(comp[s][a] for s in reacts) - (comp[releases][a] if releases else 0) for a in ("A", "B")}
        if min(c.values()) < 0 or sum(c.values()) == 0 or (gives in comp and comp[gives] != c):
            return
        if any(o["reacts"] == reacts and o["gives"] == gives and o["releases"] == releases for o in out):
            return
        b = dict(reacts=list(reacts), gives=gives, releases=releases, reversible=False)
        out.append(dict(b, equation=equation(b), why=why))

    loose = [s for s in INTERMEDIATE_NAMES if s in comp and s not in used]
    for x in loose:                                              # first: finish what is open
        add([x], WANTED, f"{x} turns into your product")
        add([x, "B"], WANTED, f"{x} takes up one more B to give your product")
        add([x, "A"], WANTED, f"{x} takes up one more A to give your product")
        add([x], nx["unwanted"], f"{x} ends as an unwanted product")
    if WANTED not in comp:
        add(["A", "B"], WANTED, "the feeds join to give your product")
        add(["A", "B"], nx["intermediate"], "the feeds first give an intermediate")
        add(["A"], WANTED, "A alone turns into your product")
    else:
        add([WANTED, "B"], nx["unwanted"], "your product reacts on with B (over-reaction)")
        add(["A"], nx["unwanted"], "A is lost in a side reaction (for example cracking)")
        add([WANTED], nx["unwanted"], "your product falls apart or rearranges")
        add(["A", "B"], nx["unwanted"], "the feeds also give an unwanted product (parallel reaction)")
        add([WANTED, "A"], nx["unwanted"], "your product reacts on with A")
        add(["A", "A"], nx["unwanted"], "two A join (for example dimerisation)")
        add(["B"], nx["unwanted"], "B is lost in a side reaction")
        if not loose:
            add(["A", "B"], nx["intermediate"], "a second route through an intermediate")
    return out[:8]


# =================================================================================== to the mechanism builder
def to_mechanism(net, name=None):
    """The network as a mechanism of smart/mechanisms.py (a dict for mechanism_from_dict): every block one
    reaction with its rate-law type, hidden intermediates as gases the GC does not see, formulas from the
    mass balance, equilibrium constants of reversible blocks fixed by the network's thermodynamics."""
    net = normalise(net)
    comp, H, S, order, stuck, _ = _resolve(net)
    if stuck:
        raise BlockError("The network is not complete: a block can never run.")
    rows = []
    for b in net["blocks"]:
        dH, dS = _thermo(b, H, S)
        rows.append(dict(lhs=_side(_count(b["reacts"])), arrow="<=>" if b["reversible"] else "->",
                         rhs=_side(_count([b["gives"]] + ([b["releases"]] if b["releases"] else []))), type=b["rate"],
                         dH=round(dH, 3) if b["reversible"] else "", dS=round(dS, 3) if b["reversible"] else ""))
    used = {s for b in net["blocks"] for s in b["reacts"]}
    hidden = [s for s in INTERMEDIATE_NAMES if s in comp and not reaches_outlet(net, s)]
    return dict(name=name or net["name"], feed_A="A", feed_B="B" if "B" in used else "none", product=WANTED,
                unmeasured=hidden, formulas=", ".join(f"{s}={formula(c)}" for s, c in comp.items()), reactions=rows)


# =================================================================================== to the advisor
def _lump(net, comp):
    """Replace every hidden intermediate by the overall reaction(s) through it.  Returns (reactions, lumped):
    reactions = dicts(reactants, products, orders, reversible, k, Ea, src) in block order, lumped = plain words."""
    rx = []
    for j, b in enumerate(net["blocks"]):
        k, Ea = kinetics(net, j)
        re_ = _count(b["reacts"])
        rx.append(dict(reactants=dict(re_), products=_count([b["gives"]] + ([b["releases"]] if b["releases"] else [])),
                       orders={s: float(c) for s, c in re_.items()}, reversible=b["reversible"], k=k, Ea=Ea, src=[j]))
    lumped = []
    for x in [s for s in INTERMEDIATE_NAMES if s in comp and not reaches_outlet(net, s)]:
        cons = [r for r in rx if x in r["reactants"]]
        prod = [r for r in rx if x in r["products"]]
        how = (f"The advisor cannot follow {x}: it does not reach the outlet, so the GC gives no reading for it. That "
               f"works when exactly one one-way block uses {x} up and the blocks that make it are one-way too (the two "
               f"steps are then one overall reaction). Here ")
        fix = (f" Switch '{x} reaches the outlet' on, or simplify the blocks around {x}. (The Mechanism builder can "
               f"still fit this network: it does not need a reading for {x}.)")
        if len(cons) != 1:
            raise BlockError(how + f"{len(cons)} blocks use {x}." + fix)
        c = cons[0]
        if c["reversible"] or c["reactants"][x] != 1:
            raise BlockError(how + f"the block that uses {x} " + ("runs both ways." if c["reversible"] else f"needs two {x}.") + fix)
        if any(p["reversible"] for p in prod):
            raise BlockError(how + f"a block that makes {x} runs both ways." + fix)
        if any(p["products"][x] != 1 or p is c for p in prod):
            raise BlockError(how + f"a block makes more than one {x} at a time." + fix)
        new = []
        for r in rx:
            if r is c:
                continue
            if r not in prod:
                new.append(r)
                continue
            left, right = dict(r["reactants"]), {s: n for s, n in r["products"].items() if s != x}
            for s, n in c["reactants"].items():
                if s != x:
                    left[s] = left.get(s, 0) + n
            for s, n in c["products"].items():
                right[s] = right.get(s, 0) + n
            for s in list(left):                                 # a species set free and taken up again cancels
                m = min(left[s], right.get(s, 0))
                if m:
                    left[s] -= m
                    right[s] -= m
            left, right = {s: n for s, n in left.items() if n}, {s: n for s, n in right.items() if n}
            if not left or not right:
                raise BlockError(f"Going through {x}, blocks {r['src'][0] + 1} and {c['src'][0] + 1} cancel out: nothing is made.")
            orders = dict(r["orders"])
            for s in left:
                orders.setdefault(s, 0.0)                        # taken up by the fast step: no influence on the rate
            new.append(dict(reactants=left, products=right, orders=orders, reversible=False, k=r["k"], Ea=r["Ea"],
                            src=r["src"] + c["src"]))
            lumped.append(f"{x} does not reach the outlet, so blocks {r['src'][0] + 1} and {c['src'][0] + 1} are treated as one "
                          f"overall reaction, {_side(left)} → {_side(right)}, running at the rate of the step that makes {x}.")
        rx = new
    return rx, lumped


def _reaction_text(r):
    """A lumped or plain reaction in the text format of discovery.parse_reaction."""
    eq = f"{_side(r['reactants'])} {'<=>' if r['reversible'] else '->'} {_side(r['products'])}"
    default = {s: float(c) for s, c in r["reactants"].items()}
    if r["orders"] == default:
        return eq
    show = list(r["reactants"]) + [s for s in r["orders"] if s not in r["reactants"]]
    return eq + " ; orders " + ", ".join(f"{s}={r['orders'].get(s, 0):g}" for s in show)


def to_system(net, name="custom", prices=None):
    """The network as a reactor model the advisor and the virtual reactor can run (a discovery.NetworkSystem).

    Returns dict(system, cards, lumped, notes, table, key):
      system   species A, B, C, the unwanted products, the intermediates the GC sees, I; power-law rates;
               theta_true = the block kinetics (the virtual reactor's truth), plus mild site blocking the model
               does not have, as in the built-in systems
      cards    name / equation / role of every reaction, for the page
      lumped   what was done with hidden intermediates, in plain words
      key      a string that changes when the network changes (cache key)"""
    net = normalise(net)
    comp, H, S, order, stuck, _ = _resolve(net)
    if stuck or WANTED not in comp:
        raise BlockError("The network is not complete yet: " + ("a block can never run." if stuck else "nothing makes C."))
    loose = [s for s in INTERMEDIATE_NAMES if s in comp and s not in {q for b in net["blocks"] for q in b["reacts"]}]
    if loose:
        raise BlockError(f"{loose[0]} is an intermediate but no block uses it.")
    rx, lumped = _lump(net, comp)
    hidden = {s for s in INTERMEDIATE_NAMES if s in comp and not reaches_outlet(net, s)}
    species = ["A", "B"] + [s for s in (WANTED,) + UNWANTED_NAMES + INTERMEDIATE_NAMES if s in comp and s not in hidden] + [INERT]
    table = {s: dict(atoms={a: n for a, n in comp[s].items() if n}, H=H[s], S=S[s],
                     role="fed" if s in FEEDS else "product") for s in species[:-1]}
    table[INERT] = dict(atoms={}, H=0.0, S=0.0, role="inert")
    disposal = {s: float(net["species"].get(s, {}).get("disposal", DISPOSAL[role_of(s)]))
                for s in species if role_of(s) in ("unwanted", "intermediate")}
    pr = dict(BASE_PRICES, disposal=disposal)
    pr.update({k: v for k, v in (prices or {}).items() if k != "disposal"})
    base = types.SimpleNamespace(species=species, prices=pr, iC=species.index(WANTED), name=name)
    lines = [_reaction_text(r) for r in rx]
    try:
        sysm = D.build_system(lines, base=base, name=name, table=table,
                              theta=theta_from([r["k"] for r in rx], [r["Ea"] for r in rx]))
    except D.ReactionError as e:
        raise BlockError(str(e)) from None
    sysm.K_inhib, sysm.e_inhib, sysm.K_A = (TRUE_SITE_BLOCKING[k] for k in ("K_inhib", "e_inhib", "K_A"))
    sysm.description = ",  ".join(ln.split(";")[0].strip() for ln in lines)
    cards = []
    for r in rx:
        if len(r["src"]) == 1:
            cards.append(card(net, r["src"][0]))
        else:
            first_b, last_b = net["blocks"][r["src"][0]], net["blocks"][r["src"][-1]]
            g = role_of(last_b["gives"])
            cards.append(dict(name=("Main reaction" if g == "wanted" else "Side reaction") + " (two steps as one)",
                              eq=f"{_side(r['reactants'])} → {_side(r['products'])}",
                              role=("wanted" if g == "wanted" else "unwanted by-product") +
                                   f", through the hidden intermediate {first_b['gives']}"))
    notes = []
    if any(b["rate"] != "power_law" for b in net["blocks"]):
        notes.append("The advisor uses power-law rates with site blocking for every block; the rate-law types chosen "
                     "here are used by the Mechanism builder.")
    key = repr((lines, [(s, sorted(t["atoms"].items()), round(t["H"], 3), round(t["S"], 3)) for s, t in table.items()],
                [(r["k"], r["Ea"]) for r in rx], sorted(disposal.items())))
    return dict(system=sysm, cards=cards, lumped=lumped, notes=notes, table=table, key=key, network=net)


# =================================================================================== ready-made networks
def _b(reacts, gives, releases="", reversible=False, **kw):
    return dict(reacts=reacts.replace(" ", "").split("+"), gives=gives, releases=releases, reversible=reversible, **kw)


PRESETS = [
    dict(key="complex", builtin="complex", name="Complex: main reaction, over-reaction, cracking",
         about="The project's complex network: the main reaction is reversible and gives off heat, the product reacts "
               "on with B, and A cracks.",
         blocks=[_b("A+B", "C", reversible=True, k=3.0e-6, Ea=70, dH=-120, dS=-170),
                 _b("C+B", "E", k=3.0e-7, Ea=120, dH=-60, dS=-20),
                 _b("A", "D", k=1.0e-6, Ea=150, dH=50, dS=160)]),
    dict(key="simple", builtin="simple", name="Simple: one reaction and one side reaction",
         about="The project's simple network.",
         blocks=[_b("A+B", "C", k=2.0e-7, Ea=80, dH=-80, dS=-150), _b("A", "D", k=2.0e-7, Ea=120, dH=40, dS=10)]),
    dict(key="intermediate", name="Through an intermediate the GC sees",
         about="A and B first give X, X takes up one more B to give C; A also cracks. X shows in the GC.",
         blocks=[_b("A+B", "X"), _b("X+B", "C"), _b("A", "D")]),
    dict(key="hidden", name="Through a short-lived intermediate",
         about="The same route, but X is used up as fast as it is made and never reaches the outlet. The advisor "
               "treats the two steps as one overall reaction.",
         blocks=[_b("A+B", "X"), _b("X+B", "C"), _b("A", "D")], species={"X": {"outlet": False}}),
    dict(key="two_routes", name="Two routes to the product",
         about="C is made directly and through an intermediate; C then breaks up, setting B free.",
         blocks=[_b("A+B", "C", reversible=True), _b("A", "X"), _b("X+B", "C"), _b("C", "D", releases="B")]),
    dict(key="parallel", name="Wanted and unwanted in parallel, product degrades",
         about="The feeds give C or D side by side (same atoms, different molecule), and C rearranges into E.",
         blocks=[_b("A+B", "C"), _b("A+B", "D"), _b("C", "E")]),
]
for _p in PRESETS:
    _p.setdefault("species", {})


def preset(key):
    for p in PRESETS:
        if p["key"] == key:
            return normalise(p)
    raise BlockError(f"no preset called '{key}'")


def builtin_of(net):
    """'simple' / 'complex' if the network is exactly that built-in one (then the campaign uses the built-in
    system, with everything it has: its hidden chemistry and the v7 network repair), else None."""
    net = normalise(net)
    strip = lambda n: ([dict(b) for b in n["blocks"]], n["species"])
    for p in PRESETS:
        if p.get("builtin") and strip(normalise(p)) == strip(net):
            return p["builtin"]
    return None


def library():
    """Everything the page needs to draw the builder: names, shapes, presets, rate-law types."""
    return dict(feeds=list(FEEDS), wanted=WANTED, unwanted=list(UNWANTED_NAMES), intermediates=list(INTERMEDIATE_NAMES),
                inert=INERT, shapes=SHAPES, max_blocks=MAX_BLOCKS,
                rate_types=[dict(key=k, label=M.MECHANISMS[k]["label"]) for k in RATE_TYPES],
                presets=[dict(key=p["key"], name=p["name"], about=p["about"], builtin=p.get("builtin"),
                              network=normalise(p)) for p in PRESETS],
                kinetics_default={k: dict(k=v[0], Ea=v[1]) for k, v in KINETICS_DEFAULT.items()})
