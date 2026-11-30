"""
Checks of the mechanism builder (smart/mechanisms.py).

    python test_mechanisms.py           # ~1-2 min

  1. reading reactions: text and page rows, round trips, plain-word errors
  2. the element balance from formulas, and the site balance of surface steps
  3. physics: elements are conserved through the bed, coverages add up to one
  4. limits: Langmuir-Hinshelwood with weak adsorption = power law; elementary steps with fast
     adsorption and a slow surface reaction = the textbook Langmuir-Hinshelwood rate law
  5. fitting and ranking: on the consecutive example the true mechanism ranks first and fits
     within the GC noise, the wrong ones are rejected
  6. the rate analysis (degree of rate control adds to one, adsorption steps quasi-equilibrated,
     orders of a surface reaction) and the next-run planner
  7. the web page's server calls
"""
import numpy as np
from smart import mechanisms as M
from smart.kinetics import PRIOR_E
from smart.systems import T_REF, LOW, HIGH
import make_mechanism_example as E

FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not ok:
        FAILS.append(name)


def raises(text, word):
    try:
        M.parse_mechanism(text)
    except M.MechanismError as e:
        return word.lower() in str(e).lower()
    return False


ROWS = np.array([[10, 20, 20, 10, 603.15, 1.0], [2, 5, 50, 5, 503.15, 1.0], [40, 50, 5, 5, 683.15, 1.0]])


def t_parse():
    for t in M.TEMPLATES:
        m = M.parse_mechanism(t["text"], t["name"])
        m2 = M.parse_mechanism(m.text())
        m3 = M.mechanism_from_dict(m.to_dict())
        same = (m2.text() == m.text() == m3.text())
        check(f"template '{t['key']}' reads and round-trips", same)
    check("unknown type explained", raises("A -> B ; type=magic", "unknown mechanism type"))
    check("surface sites must balance", raises("A + 2 * -> A* ; type=elementary", "do not balance"))
    check("a fed gas cannot be the product", raises("feed A = A\nfeed B = B\nA + B <=> C\nproduct = A", "also fed"))
    check("a mechanism that makes nothing explained", raises("feed A = A\nfeed B = B\nA* + B -> A + * ; type=elementary", "nothing is made"))
    check("* only in elementary steps", raises("A + * -> A* ; type=lh", "elementary"))
    check("Mars-van Krevelen needs two reactants", raises("A -> B ; type=mvk", "exactly two reactants"))
    check("Mars-van Krevelen is one-way", raises("A + O2 <=> C ; type=mvk", "one way"))
    check("species on both sides refused", raises("A + B -> A + C", "both sides"))
    check("inert cannot react", raises("A + I -> C", "inert"))
    check("arrow required", raises("A + B = C", "arrow"))
    check("reversible power law needs order >= coefficient", raises("2 A <=> C ; type=power_law ; orders A=1", "order"))
    m = M.parse_mechanism("feed A = A\nfeed B = none\nA -> X ; type=lh\nX -> C ; type=lh\n")
    check("single feed (MFC B off) allowed", m.feed_B is None and m.iB is None)
    roles = m.roles()
    check("gas-phase intermediate recognised", roles["X"].startswith("gas-phase intermediate"), roles["X"])
    m = M.template("microkinetic")
    check("adsorbed species and free site found", m.surf == ["*", "A*", "B*", "C*"], str(m.surf))
    w = M.parse_mechanism("A* + B -> C* + D ; type=elementary").warnings()
    check("a step that can never run is flagged", any("can never run" in x for x in w))


def t_elements():
    ok = M.parse_mechanism("formulas = A=C2H2, B=H2, X=C2H4, C=C2H6\nA + B -> X ; type=lh\nX + B -> C ; type=lh")
    check("balanced reactions pass", ok.balance_checked == [1, 2])
    check("an unbalanced reaction is caught", raises("formulas = A=C2H2, B=H2, C=C2H6\nA + B -> C", "does not balance"))
    check("bad formula explained", raises("formulas = A=c2h2\nA -> B", "could not read the formula"))
    m = M.parse_mechanism("formulas = A=CO, B=O2, C=CO2, O=O\nA + * <=> A* ; type=elementary\nB + 2 * <=> 2 O* ; type=elementary\n"
                          "A* + O* -> C + 2 * ; type=elementary")
    check("adsorbed species use the gas formula", m.balance_checked == [1, 2, 3], str(m.balance_skipped))


def t_physics():
    cases = {
        "consecutive LH": ("formulas = A=C2H2, B=H2, X=C2H4, C=C2H6\nA + B -> X ; type=lh\nX + B -> C ; type=lh", None),
        "elementary steps": ("formulas = A=CO, B=O2, C=CO2, O=O\nA + * <=> A* ; type=elementary\nB + 2 * <=> 2 O* ; type=elementary\n"
                             "A* + O* -> C + 2 * ; type=elementary", None),
        "Mars-van Krevelen": ("formulas = A=C3H6, O2=O2, C=C3H4O, W=H2O\nfeed B = O2\nA + O2 -> C + W ; type=mvk\n", None),
    }
    for name, (txt, _) in cases.items():
        m = M.parse_mechanism(txt)
        F, F0, cov = m.simulate(ROWS, coverages=True)
        els = sorted({e for s in m.gas if s != "I" for e in M.formula_counts(m.formulas[s])})
        bal = []
        for e in els:
            v = np.array([M.formula_counts(m.formulas[s]).get(e, 0) if s != "I" else 0 for s in m.gas])
            bal.append(np.max(np.abs(F @ v - F0 @ v) / (F0 @ v)))
        X = 1 - F[:, m.iA] / F0[:, m.iA]
        check(f"{name}: elements conserved through the bed", max(bal) < 1e-6, f"worst {max(bal):.1e}, conversion {np.round(X, 2)}")
        if m.nsf:
            check(f"{name}: coverages add up to one", np.allclose(cov.sum(1), 1, atol=1e-8), str(np.round(cov.sum(1), 10)))


def t_limits():
    # weak adsorption: LH -> power law with k' = k K_A K_B
    lh = M.parse_mechanism("A + B -> C ; type=lh")
    pl = M.parse_mechanism("A + B -> C ; type=power_law")
    th_lh = M.theta_from_values(lh, dict(k1=1e-2, Ea1=80e3, K_A=1e-5, K_B=1e-5, K_C=1e-5))
    th_pl = M.theta_from_values(pl, dict(k1=1e-2 * 1e-10, Ea1=80e3))
    th_pl[1] = th_lh[1] - 2 * PRIOR_E                  # the two adsorption heats move into the apparent barrier
    a, b = lh.predict_gc(ROWS, th_lh), pl.predict_gc(ROWS, th_pl)
    check("LH with weak adsorption = power law", np.abs(a - b).max() < 2e-4, f"max diff {np.abs(a - b).max():.1e}")
    # fast quasi-equilibrated adsorption + slow surface reaction = LH rate law (the textbook derivation)
    el = M.parse_mechanism("A + * <=> A* ; type=elementary\nB + * <=> B* ; type=elementary\n"
                           "A* + B* -> C* + * ; type=elementary\nC* <=> C + * ; type=elementary")
    KA, KB, KC = 2.0, 0.5, 0.2
    th_el = M.theta_from_values(el, dict(k1=10.0, k2=10.0, k4=10.0, K1=KA, K2=KB, K4=1 / KC, k3=1e-4, Ea3=90e3))
    for i, p in enumerate(el.params):                  # adsorption heats as in the LH form
        if p["kind"] == "h":
            th_el[i] = PRIOR_E if p["step"] in (0, 1) else -PRIOR_E
    th_lh = M.theta_from_values(lh, dict(k1=1e-4, Ea1=90e3, K_A=KA, K_B=KB, K_C=KC))
    a, b = el.predict_gc(ROWS, th_el), lh.predict_gc(ROWS, th_lh)
    check("elementary steps with fast adsorption = LH rate law", np.abs(a - b).max() < 5e-4,
          f"max diff {100 * np.abs(a - b).max():.3f} mol-%")


def t_fit():
    data = M.load_log("examples/mechanisms/consecutive_noisy.csv")
    mechs = [M.parse_mechanism(open(f"examples/mechanisms/consecutive_{k}.txt").read(), k)
             for k in ("truth", "power_law", "direct", "eley_rideal")]
    fits = M.rank(mechs, data, n_starts=2)
    check("true mechanism ranks first", fits[0]["name"] == "truth", " > ".join(f["name"] for f in fits))
    check("true mechanism fits within the GC noise", fits[0]["fits"] and fits[0]["x_noise"] < 1.2, f"{fits[0]['x_noise']:.2f}")
    check("every wrong mechanism clearly rejected", all(f["delta_bic"] > 10 for f in fits[1:]),
          ", ".join(f"{f['name']} {f['delta_bic']:.0f}" for f in fits[1:]))
    tab = {r["name"]: r for r in fits[0]["table"]}
    true = E.CASES["consecutive"]["values"]
    ea_ok = abs(tab["Ea1"]["value"] - true["Ea1"] / 1000) < 3 * max(tab["Ea1"]["hi"] - tab["Ea1"]["value"], 1.0)
    check("fitted activation energy close to the truth", ea_ok, f"{tab['Ea1']['value']:.1f} vs {true['Ea1'] / 1000:.0f} kJ/mol")
    nr = M.discriminating_run(fits, data)
    r = nr["run"]
    inside = all(lo - 1e-6 <= v <= hi + 1e-6 for v, lo, hi in zip([r["P"], r["VA"], r["VB"], r["VI"], r["T_C"] + 273.15],
                                                                  data["phys"][:, :5].min(0), data["phys"][:, :5].max(0)))
    check("next run lies within the range of the runs", inside, str(r))
    check("next run separates the two best", nr["separation"] > 0, f"{nr['separation']:.1f}x GC noise")
    data2 = M.load_log("examples/mechanisms/consecutive_noisy.csv")
    try:
        M.align(M.parse_mechanism("feed A = A\nfeed B = none\nA -> C"), data2)
        ok = False
    except M.MechanismError as e:
        ok = "flow_B" in str(e)
    check("a log with flow B cannot be fitted by a one-feed mechanism", ok)


def t_analysis():
    m, th, phys, y = E.make("microkinetic")
    a = M.analyse(m, th, [10, 20, 20, 10, 603.15, 1.0])
    drc = {c["constant"]: c["product"] for c in a["control"]}
    check("degree of rate control adds up to one", abs(sum(drc.values()) - 1) < 0.05, str({k: round(v, 3) for k, v in drc.items()}))
    check("the surface reaction is the bottleneck", max(drc, key=drc.get) == "k3")
    ads = [e for e in a["equilibrium"] if e["reaction"] in ("A + * <=> A*", "B + * <=> B*")]
    check("adsorption steps quasi-equilibrated", len(ads) == 2 and all(e["Q_over_K"] > 0.9 for e in ads),
          str([round(e["Q_over_K"], 3) for e in ads]))
    oB = {o["species"]: o["product"] for o in a["orders"]}
    check("orders of an LH surface reaction lie between -1 and 1", -1 <= oB["A"] <= 1 and -1 <= oB["B"] <= 1, str(oB))
    check("A* is the most abundant surface species here", a["masi"] == "A*", a["masi"])
    check("apparent activation energy is positive", a["Ea_app"]["product"] > 0, f"{a['Ea_app']['product']:.0f} kJ/mol")


def t_server():
    import reactor_ui as U
    lib = U.BUILDER.library()
    check("page: library lists types, templates and examples",
          len(lib["types"]) == len(M.MECHANISMS) and len(lib["templates"]) == len(M.TEMPLATES) and len(lib["examples"]) == 2)
    mech = lib["templates"][4]["mechanism"]
    c = U.BUILDER.check(dict(mechanism=mech))["check"]
    check("page: check returns rate laws and roles", len(c["reactions"]) == 4 and any(s["surface"] for s in c["species"]))
    p = U.BUILDER.preview(dict(mechanism=mech, knobs=dict(P=10, VA=20, VB=20, VI=10, T=330)))["preview"]
    check("page: preview predicts the outlet and the surface", 0 < p["conversion"] < 100 and len(p["surface"]) == 4)
    try:
        U.BUILDER.check(dict(mechanism=dict(reactions=[dict(lhs="A + *", arrow="->", rhs="A* + *", type="elementary")])))
        ok = False
    except ValueError as e:
        ok = "Reaction 1" in str(e)
    check("page: errors name the reaction", ok)


if __name__ == "__main__":
    for t in (t_parse, t_elements, t_physics, t_limits, t_analysis, t_server, t_fit):
        print(f"--- {t.__name__[2:]}")
        t()
    print("\nALL PASSED" if not FAILS else f"\n{len(FAILS)} FAILED: " + "; ".join(FAILS))
    raise SystemExit(1 if FAILS else 0)
