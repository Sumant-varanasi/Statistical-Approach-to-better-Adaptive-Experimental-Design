"""
Checks of the building blocks (smart/blocks.py) and of a campaign on a block-built reaction.

    python test_blocks.py           # 51 checks, ~20 s

  1. names and roles; reading a network; plain-word errors
  2. the physics checks: mass balance from the blocks, reachability, loose intermediates,
     thermodynamic consistency (Hess's law over two routes)
  3. the two engines agree: a block network gives the same outlet in the advisor's reactor model
     (smart/systems.py) and in the mechanism builder (smart/mechanisms.py)
  4. hidden intermediates: the overall reaction equals the explicit two steps when the second is fast
  5. the built-in networks as blocks are exactly the built-in systems
  6. ready-made suggestions balance and are new
  7. the web page's server calls: check, use, runs on the virtual reactor, advice
"""
import json
import sys
import warnings
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # the Windows console cannot print '→' otherwise

warnings.filterwarnings("ignore")
from smart import blocks as Bk
from smart import mechanisms as M
from smart.systems import SYSTEMS, A_SPEC, R, T_REF

FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not ok:
        FAILS.append(name)


def refuses(net, word):
    try:
        c = Bk.check(net)
    except Bk.BlockError as e:
        return word.lower() in str(e).lower()
    return any(word.lower() in m.lower() for m in c["errors"] + c["todo"])


def b(reacts, gives, **kw):
    return dict(reacts=reacts.split("+"), gives=gives, **kw)


ROWS = np.array([[12.0, 25.0, 30.0, 10.0, 620.0, 1.0], [30.0, 10.0, 40.0, 20.0, 560.0, 1.0], [5.0, 40.0, 15.0, 30.0, 680.0, 1.0]])


def system_gc(S, order):
    P, VA, VB, VI, T, W = ROWS.T
    F, _ = S.simulate(P, VA, VB, VI, W, T, theta=S.theta_true, method="lsoda")
    y = F / F.sum(1, keepdims=True)
    return np.array([[y[i, S.species.index(s)] for s in order] for i in range(len(ROWS))])


def mechanism_gc(net, order):
    m = M.mechanism_from_dict(Bk.to_mechanism(net))
    th = np.array(m.prior_mean, float)
    names = [p["name"] for p in m.params]
    for j in range(len(net["blocks"])):
        k, Ea = Bk.kinetics(net, j)
        th[names.index(f"ln k{j + 1}")] = np.log(k / A_SPEC)
        th[names.index(f"Ea{j + 1}/RT_ref")] = Ea / (R * T_REF)
    F, _ = m.simulate(ROWS, th)
    y = F / F.sum(1, keepdims=True)
    return np.array([[y[i, m.gas.index(s)] for s in order] for i in range(len(ROWS))])


# ------------------------------------------------------------------------------------- 1. names, reading, errors
check("roles follow from the names", [Bk.role_of(s) for s in "ABCDEXYI"] ==
      ["feed", "feed", "wanted", "unwanted", "unwanted", "intermediate", "intermediate", "inert"])
n = Bk.normalise(dict(blocks=[dict(reacts="A + B", gives="C", reversible=1), dict(reacts=["A", "A"], gives="D")]))
check("reactants as text or as a list; two of the same species", n["blocks"][0]["reacts"] == ["A", "B"] and
      Bk.equation(n["blocks"][1]) == "2 A → D" and Bk.equation(n["blocks"][0]) == "A + B ⇌ C")
check("an empty network is not an error, it is unfinished", Bk.check({})["ready"] is False and Bk.check({})["todo"])
check("refuses a species name outside the alphabet", refuses(dict(blocks=[b("A+Q", "C")]), "not a species name"))
check("refuses the inert as a reactant", refuses(dict(blocks=[b("A+I", "C")]), "inert"))
check("refuses a block that gives a feed", refuses(dict(blocks=[b("A+B", "C"), b("C", "A")]), "cannot give the feed"))
check("refuses a reaction and its reverse as two blocks",
      refuses(dict(blocks=[b("A+B", "C"), dict(reacts=["C"], gives="D", releases="B"), dict(reacts=["D", "B"], gives="C")]), "same reaction"))
check("refuses more than the largest number of blocks",
      refuses(dict(blocks=[b("A+B", "C")] * (Bk.MAX_BLOCKS + 1)), "at most"))
check("refuses a rate constant that is not a number", refuses(dict(blocks=[b("A+B", "C", k="fast")]), "number"))

# ------------------------------------------------------------------------------------- 2. physics checks
c = Bk.check(Bk.preset("intermediate"))
check("mass balance: compositions follow from the blocks (X = AB, C = AB2, D = A)",
      c["balance"] == ["C = AB₂", "D = A", "X = AB"], str(c["balance"]))
check("a second block that disagrees on a composition is refused, both blocks named",
      refuses(dict(blocks=[b("A+B", "C"), b("A", "C")]), "set by block 1"))
check("setting free more than the reactants hold is refused",
      refuses(dict(blocks=[b("A+B", "C"), dict(reacts=["A"], gives="D", releases="B")]), "does not balance"))
check("a block whose reactant is never made can never run", refuses(dict(blocks=[b("Y", "C")]), "can never run"))
check("an intermediate nothing uses is flagged", refuses(dict(blocks=[b("A+B", "X"), b("A+B", "C")]), "no block uses it"))
check("a network without the wanted product is unfinished", refuses(dict(blocks=[b("A", "D")]), "nothing makes the wanted product"))
check("blocks in any order: the block that uses X may come before the block that makes it",
      Bk.check(dict(blocks=[b("X+B", "C"), b("A+B", "X")]))["ready"])
two = Bk.check(Bk.preset("two_routes"))
dH = {r["equation"]: r["dH_kJ"] for r in two["blocks"]}
check("Hess's law: the heats along two routes to C agree (A + B ⇌ C = A → X plus X + B → C)",
      abs(dH["A + B ⇌ C"] - (dH["A → X"] + dH["X + B → C"])) < 1e-6, str(dH))
check("a reversible block reports its equilibrium constant at 300 C", two["blocks"][0]["K_300C"] > 1 and two["blocks"][1]["K_300C"] is None)
hess = Bk.check(dict(blocks=[b("A+B", "C"), b("A", "X"), b("X+B", "C", dH=-5)]))
check("a typed heat that Hess's law overrules is reported, not silently used", any("Hess" in s for s in hess["notes"]))
check("every block has a sentence in plain words and a rate law",
      all(r["sentence"].endswith(".") and r["rate_law"].startswith("r") for r in c["blocks"]) and
      "does not reach the outlet" in Bk.check(Bk.preset("hidden"))["blocks"][0]["sentence"])

# ------------------------------------------------------------------------------------- 3. the two engines agree
for key in ("intermediate", "two_routes", "parallel", "complex"):
    net = Bk.preset(key)
    S = Bk.to_system(net)["system"]
    d = 100 * np.abs(system_gc(S, S.species) - mechanism_gc(net, S.species)).max()
    check(f"'{key}': advisor's reactor model = mechanism builder", d < 1e-3, f"largest difference {d:.6f} mol-%")
m = M.mechanism_from_dict(Bk.to_mechanism(Bk.preset("intermediate")))
check("the mechanism gets formulas from the mass balance and checks every reaction with them",
      m.formulas and sorted(m.balance_checked) == [1, 2, 3], f"{M.formulas_text(m.formulas)}")

# ------------------------------------------------------------------------------------- 4. hidden intermediates
net = Bk.preset("hidden")
cs = Bk.to_system(net)
check("a hidden intermediate is left out of the advisor's species and the two steps become one overall reaction",
      cs["system"].species == ["A", "B", "C", "D", "I"] and "A + 2 B → C" in cs["lumped"][0] and cs["system"].nr == 2)
fast = Bk.normalise(dict(net, blocks=[dict(net["blocks"][0]), dict(net["blocks"][1], k=3e-2), dict(net["blocks"][2])]))
order = ["A", "B", "C", "D"]
d = 100 * np.abs(system_gc(cs["system"], order) - mechanism_gc(fast, order)).max()
check("pseudo-steady state: the overall reaction = the explicit steps when X is used up 10^4 times faster than made",
      d < 0.01, f"largest difference {d:.4f} mol-%")
check("the mechanism builder keeps the hidden intermediate as a gas the GC does not see",
      Bk.to_mechanism(net)["unmeasured"] == ["X"])
bad = dict(blocks=[b("A+B", "X"), b("X+B", "C"), b("X", "D")], species={"X": {"outlet": False}})
chk = Bk.check(bad)
check("a hidden intermediate with two ways on cannot be followed by the advisor, and the page says why",
      chk["ready"] and chk["advisor"]["ok"] is False and "2 blocks use X" in chk["advisor"]["why"] and chk["mechanism"] is not None)
chain = dict(blocks=[b("A+B", "X"), b("X", "Y"), b("Y+B", "C")], species={"X": {"outlet": False}, "Y": {"outlet": False}})
cs2 = Bk.to_system(chain)
check("a chain of two hidden intermediates becomes one overall reaction",
      cs2["system"].nr == 1 and cs2["system"].species == ["A", "B", "C", "I"], cs2["system"].description)
swap = dict(blocks=[b("A+B", "X"), dict(reacts=["X", "A"], gives="C", releases="B")], species={"X": {"outlet": False}})
cs3 = Bk.to_system(swap)
check("a species set free and taken up again cancels in the overall reaction (B acts as a carrier: 2 A → C)",
      cs3["system"].description.startswith("2 A -> C"), cs3["system"].description)

# ------------------------------------------------------------------------------------- 5. the built-in networks
for key in ("simple", "complex"):
    net = Bk.preset(key)
    S, S0 = Bk.to_system(net)["system"], SYSTEMS[key]
    P, VA, VB, VI, T, W = ROWS.T
    F0, _ = S0.simulate(P, VA, VB, VI, W, T, theta=S0.theta_true, method="lsoda")
    d = 100 * np.abs(system_gc(S, S0.species) - F0 / F0.sum(1, keepdims=True)).max()
    check(f"'{key}' as blocks = the built-in system (species, kinetics, heats)",
          Bk.builtin_of(net) == key and S.species == S0.species and d < 1e-6 and np.allclose(S.dH, S0.dH), f"{d:.2e} mol-%")
check("a changed block is no longer the built-in network",
      Bk.builtin_of(dict(Bk.preset("complex"), blocks=Bk.preset("complex")["blocks"][:2])) is None)

# ------------------------------------------------------------------------------------- 6. suggestions
first = [s["equation"] for s in Bk.check({})["suggestions"]]
check("an empty network suggests how to start", first[:2] == ["A + B → C", "A + B → X"], str(first))
sug = Bk.check(dict(blocks=[b("A+B", "X")]))["suggestions"]
check("an open intermediate is finished first", [s["equation"] for s in sug[:2]] == ["X → C", "X + B → C"])
ok = True
for p in Bk.PRESETS:
    c0 = Bk.check(p)
    for s_ in c0["suggestions"]:
        ok &= Bk.check(dict(c0["network"], blocks=c0["network"]["blocks"] + [dict(reacts=s_["reacts"], gives=s_["gives"],
                                                                               releases=s_["releases"])]))["errors"] == []
check("every suggestion can be added to its network (balances, is new)", bool(ok))
lib = Bk.library()
check("the library lists the names, the five block shapes and the presets", lib["wanted"] == "C" and len(lib["shapes"]) == 5
      and {p["key"] for p in lib["presets"]} >= {"simple", "complex", "intermediate", "hidden"})

# ------------------------------------------------------------------------------------- 7. the web page's server calls
import reactor_ui as UI

C = UI.Campaign()
st = C.state()
check("page: a new campaign shows the blocks of the reaction in use", Bk.builtin_of(st["meta"]["network"]) == "complex"
      and len(st["meta"]["cards"]) == 3)
r = UI.blocks_check(dict(network=dict(blocks=[b("A+B", "X")])))["check"]
json.dumps(r, allow_nan=False)
check("page: an unfinished network is described, not refused", r["ready"] is False and r["next"]["intermediate"] == "Y")
try:
    C.use_network(dict(network=dict(blocks=[b("A+B", "X")])))
    ok = False
except ValueError as e:
    ok = "not complete" in str(e)
check("page: an unfinished network cannot be used for the campaign", ok)
out = C.use_network(dict(network=Bk.preset("simple")))
check("page: a network equal to a built-in one uses the built-in system", out["state"]["settings"]["system"] == "simple"
      and out["state"]["meta"]["species"] == ["A", "B", "C", "D", "I"])
out = C.use_network(dict(network=Bk.preset("intermediate")))
st = out["state"]
check("page: a block-built reaction becomes the campaign's chemistry", st["settings"]["system"] == "custom" and
      st["meta"]["species"] == ["A", "B", "C", "D", "X", "I"] and [c_["eq"] for c_ in st["meta"]["cards"]] ==
      ["A + B → X", "X + B → C", "A → D"])
st = C.example({})
check("page: the 5 screening runs are measured on the virtual reactor of the block-built reaction",
      st["n"] == 5 and len(st["runs"][0]["gc"]) == 6 and st["truth_known"])
try:
    C.use_network(dict(network=Bk.preset("hidden")))
    ok = False
except ValueError as e:
    ok = "Clear the runs" in str(e)
check("page: runs with other GC columns block a change of reaction, with the reason", ok)
an = C.analyse({})["analysis"]
json.dumps(an, allow_nan=False)
ch = an["chemistry"]
check("page: advice on the block-built reaction (next run, reaction cards with activation energies, parity for X)",
      an["next"]["pred"] is not None and [r_["eq"] for r_ in ch["reactions"]] == ["A + B → X", "X + B → C", "A → D"]
      and all(r_["Ea"] is not None for r_ in ch["reactions"]) and an["parity"]["species"] == ["A", "B", "C", "D", "X"])
check("page: with v7 the note says the reactions are taken as built (no network repair on own blocks)",
      ch["network"] is None and any("taken as you built them" in s for s in ch["notes"]))
n0 = C.state()["n"]
st = C.simulate({})
check("page: the suggested run can be made on the virtual reactor", st["n"] == n0 + 1)
try:
    UI.Finder(C)._data(dict(source="runs"))
    ok = False
except ValueError as e:
    ok = "Mechanism builder" in str(e)
check("page: the reaction finder points to the Mechanism builder for species it does not know", ok)
C.clear()
out = C.use_network(dict(network=Bk.preset("hidden")))
st = C.example({})
an = C.analyse({})["analysis"]
check("page: a hidden intermediate: 5 GC columns, the overall reaction on its card, the reason in the notes",
      st["meta"]["species"] == ["A", "B", "C", "D", "I"] and "A + 2 B → C" in an["chemistry"]["reactions"][0]["eq"]
      and any("does not reach the outlet" in s for s in an["chemistry"]["notes"]))
C.clear()
st = C.settings(dict(system="complex"))
check("page: choosing a built-in chemistry by name still works and resets the blocks",
      st["settings"]["system"] == "complex" and Bk.builtin_of(st["meta"]["network"]) == "complex")

print("\nALL PASSED" if not FAILS else f"\n{len(FAILS)} FAILED: " + "; ".join(FAILS))
raise SystemExit(1 if FAILS else 0)
