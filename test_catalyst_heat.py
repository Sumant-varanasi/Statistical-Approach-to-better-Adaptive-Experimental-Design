"""
Checks of the heat of reaction on the page, of catalyst health (check runs, a fresh bed, when to
change) and of the list of what the model takes into account.

    python test_catalyst_heat.py           # ~4 min

  1. heat of reaction: the words, the equilibrium ceiling obeys the law of mass action, it agrees
     with the reactor model run to equilibrium, and it reaches the page
  2. time on stream: the clock can restart at a fresh bed, and nothing changes when it does not
  3. check runs and catalyst health on the virtual reactor: ageing is found and sized, a stable
     catalyst is called stable, the when-to-change rule, a fresh bed
  4. plain-word refusals
  5. what the model takes into account: every entry has a state and a fact
  6. the order of the ageing: the law, the virtual catalyst that ages fast at first and then slowly,
     the fit that finds it from check runs, and nothing changing where it is not asked for
"""
import sys
import warnings
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

warnings.filterwarnings("ignore")
from smart import blocks as Bk
from smart.systems import SYSTEMS, R, LOW, HIGH, physical, scale, screening_runs, base_case
from smart.kinetics import KineticFit, DEFAULT_MODELS, AGEING_MODELS, MIN_TIMES_FOR_ORDER, ln_activity, time_to_activity
from smart.advisor import SmartAdvisor, VirtualReactor, profit_from_gc
import reactor_ui as U

FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not ok:
        FAILS.append(name)


def refuses(fn, word):
    try:
        fn()
    except ValueError as e:
        return word.lower() in str(e).lower()
    return False


def b(reacts, gives, **kw):
    return dict(reacts=reacts.split("+"), gives=gives, **kw)


# =================================================================================== 1. heat of reaction
print("\n1. Heat of reaction and equilibrium")
check("heat in words: gives off / takes in / hardly any",
      [Bk.heat_word(v) for v in (-80e3, 80e3, 2e3, -4e3)] == ["gives off heat", "takes in heat", "hardly any heat", "hardly any heat"])

worst = 0.0
for blk, dH, dS in ((b("A+B", "C", releases=""), -120e3, -170.0), (b("A+A", "C", releases=""), -90e3, -140.0),
                    (b("C", "D", releases="B"), 100e3, 150.0), (b("A", "D", releases=""), -10e3, 0.0)):
    for P, yI in ((1.0, 0.0), (10.0, 0.2), (60.0, 0.5)):
        T = np.array([480.0, 600.0, 750.0])
        x = Bk.equilibrium_ceiling(blk, dH, dS, T, P, yI)
        n_r, n_p = len(blk["reacts"]), 1 + bool(blk["releases"])
        n_i = n_r * yI / (1 - yI)
        tot = n_r * (1 - x) + n_p * x + n_i
        cnt = [blk["reacts"].count(s) for s in sorted(set(blk["reacts"]))]
        lnQ = n_p * np.log(x * P / tot) - sum(c * np.log(c * (1 - x) * P / tot) for c in cnt)
        ok = (x > 1e-9) & (x < 1 - 1e-9)                    # at the ends the ceiling is 0 or 1 to within rounding
        worst = max(worst, float(np.max(np.abs(lnQ - (-dH / (R * T) + dS / R))[ok], initial=0.0)))
check("the equilibrium ceiling obeys the law of mass action (4 block shapes, 3 pressures, 3 temperatures)", worst < 1e-6, f"worst |ln Q - ln K| = {worst:.1e}")

join = b("A+B", "C", releases="")
T = np.linspace(450, 850, 9)
exo, endo = Bk.equilibrium_ceiling(join, -120e3, -170.0, T, 10.0, 0.2), Bk.equilibrium_ceiling(join, 120e3, 170.0, T, 10.0, 0.2)
check("heating pushes a reaction that gives off heat back, and one that takes in heat forward",
      bool(np.all(np.diff(exo) < 0) and np.all(np.diff(endo) > 0)))
x1 = Bk.equilibrium_ceiling(join, -120e3, -170.0, [650.0], 10.0, 0.2)[0]
check("fewer molecules on the product side: pressure raises the ceiling, inert lowers it",
      Bk.equilibrium_ceiling(join, -120e3, -170.0, [650.0], 40.0, 0.2)[0] > x1 > Bk.equilibrium_ceiling(join, -120e3, -170.0, [650.0], 10.0, 0.6)[0])

net = dict(blocks=[b("A+B", "C", reversible=True, k=3e-4, Ea=40, dH=-120, dS=-170)], species={})
S1 = Bk.to_system(net)["system"]
P, VA, VB, VI = 10.0, 20.0, 20.0, 10.0
Tq = np.array([600.0, 650.0, 700.0])
F, F0 = S1.simulate(np.full(3, P), np.full(3, VA), np.full(3, VB), np.full(3, VI), np.full(3, 50.0), Tq, theta=S1.theta_true, method="lsoda")
XA = 1 - F[:, 0] / F0[:, 0]
ceil = Bk.equilibrium_ceiling(net["blocks"][0], -120e3, -170.0, Tq, P, VI / (VA + VB + VI))
check("the reactor model run to equilibrium stops at the ceiling (3 temperatures)", float(np.max(np.abs(XA - ceil))) < 2e-3,
      f"conversion {np.round(XA, 4).tolist()} vs ceiling {np.round(ceil, 4).tolist()}")

c = Bk.check(Bk.preset("complex"))
h = c["heat"]
hb = h["blocks"]
check("page: every block of the complex network has its heat in words and a sentence",
      [q["word"] for q in hb] == ["gives off heat", "gives off heat", "takes in heat"] and all(q["sentence"] for q in hb)
      and [r["heat"] for r in c["blocks"]] == ["gives off heat", "gives off heat", "takes in heat"])
check("page: the two-way block has an equilibrium ceiling over the whole temperature range, the one-way blocks have none",
      len(hb[0]["ceiling"]) == len(h["T_C"]) and all(0 <= v <= 100 for v in hb[0]["ceiling"]) and "ceiling" not in hb[1]
      and abs(h["T_C"][0] - (LOW[4] - 273.15)) < 0.1 and abs(h["T_C"][-1] - (HIGH[4] - 273.15)) < 0.1)
check("page: 90 % of A + B <=> C can react only below about 351 C (10 bar, base-case dilution)", abs(hb[0]["T90_C"] - 351) <= 2, str(hb[0].get("T90_C")))

for kind, dH in Bk.HEAT_CHOICES.items():                      # what the composer's three choices send
    n2 = dict(blocks=[b("A+B", "C", reversible=True, dH=dH), b("A", "D")], species={})
    c2 = Bk.check(n2)
    want = dict(exo="gives off heat", endo="takes in heat", neutral="hardly any heat")[kind]
    S2 = Bk.to_system(n2)["system"]
    check(f"a block added as '{kind}' is read back as '{want}' and reaches the reactor model",
          c2["ready"] and c2["blocks"][0]["heat"] == want and abs(S2.dH[0] - dH * 1000.0) < 1e-6
          and abs(S2.thermo[0][0] - dH * 1000.0) < 1e-6)
c3 = Bk.check(dict(blocks=[b("A+B", "C"), b("A", "D")], species={}))
check("a network with no two-way block: heats listed, no ceiling curve", not c3["heat"]["any_reversible"] and len(c3["heat"]["blocks"]) == 2)

# =================================================================================== 2. time on stream
print("\n2. Time on stream that can restart at a fresh bed")
S = SYSTEMS["complex"]
vr = VirtualReactor("complex", seed=3, deactivation=0.02 / 24.0)
rows = screening_runs(base_case(3))
X = scale(rows)
gc = np.array([vr.run(x)["gc"] for x in X])
ph6 = physical(X, 1.0)
hours = np.full(len(X), 24.0)
kf = KineticFit(S, seed=0).fit(ph6, gc, hours=hours)
check("default: the clock is the sum of the earlier runs' hours", np.allclose(kf.t_rows, [0, 24, 48, 72, 96]))
kf2 = KineticFit(S, seed=0).fit(ph6, gc, hours=hours, t_rows=[0, 24, 48, 72, 96])
check("passing that same clock changes nothing in the fit", np.allclose(kf.theta, kf2.theta) and kf.model == kf2.model)
kf3 = KineticFit(S, seed=0).fit(ph6, gc, hours=hours, t_rows=[0, 24, 48, 0, 24])
check("a clock that restarts is taken as given", np.allclose(kf3.t_rows, [0, 24, 48, 0, 24]))
a = kf.activity([0.0, 100.0])
check("no ageing in the chosen model: activity 1 at any time", "d" not in kf.extras() and np.allclose(a[0], 1.0) and a[0].shape == (2,))
prof = profit_from_gc(S, ph6, gc)
adv = SmartAdvisor("complex", seed=0)
adv.update(X, gc, prof, hours=hours)
adv2 = SmartAdvisor("complex", seed=0)
adv2.update(X, gc, prof, hours=hours, tos=[0, 24, 48, 0, 24], t_next=48.0)
check("advisor: default clock unchanged (next run at 120 h); a restarted clock is used (next run at 48 h)",
      adv.tos is None and abs(adv.t_next - 120.0) < 1e-9 and np.allclose(adv2.t_rows, [0, 24, 48, 0, 24]) and abs(adv2.t_next - 48.0) < 1e-9)

# =================================================================================== 3. the page: check runs, health, a fresh bed
print("\n3. Catalyst health on the virtual reactor (v5 advisor)")
C = U.Campaign()
C.settings(dict(version="v5", deactivation=3.0, seed=1))
st = C.example({})
cs = st["catalyst"]
check("5 screening runs: bed 1, 120 h on stream, no check run yet, the first run is the one to repeat",
      cs["bed"] == 1 and cs["t_now"] == 120.0 and cs["pairs"] == [] and cs["check_run"]["run"] == 1 and cs["check_due"] and cs["virtual"])
check("the virtual reactor's real activity is kept for the page and has fallen", cs["truth"]["runs"][0] == 1.0 and cs["truth"]["now"] < 0.95)
an = C.analyse({})["analysis"]
check("before any repeat: health says it is not known yet, and why", an["health"]["status"] == "no_check" and "repeat" in an["health"]["text"])
st = C.check_run({})
r1, r6 = st["runs"][0], st["runs"][5]
q = st["catalyst"]["pairs"]
check("a check run repeats run 1 exactly and is recognised as its repeat",
      all(abs(r1[k] - r6[k]) < 1e-9 for k in ("P", "VA", "VB", "VI", "T")) and len(q) == 1 and (q[0]["first"], q[0]["repeat"]) == (1, 6))
check("the pair alone already shows less conversion and an activity below 100 %", q[0]["XA_repeat"] < q[0]["XA_first"] and 0.6 < q[0]["ratio"] < 0.98, str(q[0]))
for _ in range(8):
    if C.state()["catalyst"]["check_due"]:
        C.check_run({})
    else:
        C.analyse({})
        C.simulate({})
C.catalyst(dict(change_cost=500, change_hours=24, min_activity=70))
out = C.analyse({})
he, cs = out["analysis"]["health"], out["state"]["catalyst"]
true_now = 100 * cs["truth"]["now"]
check("with 14 runs and two check runs the model finds the ageing", he["status"] == "ageing" and he["model"] in ("decay", "plain_decay"), he["model"])
check("its activity estimate is within 8 points of the virtual reactor's real activity",
      abs(he["activity"]["now"] - true_now) < 8 and he["activity"]["lo"] <= he["activity"]["now"] <= he["activity"]["hi"],
      f"model {he['activity']['now']:.0f} % ({he['activity']['lo']:.0f}-{he['activity']['hi']:.0f}), real {true_now:.0f} %")
check("the loss per day is of the size set on the virtual reactor (3 % a day at the base case; hotter runs age it faster)",
      1.5 < he["loss"]["per_day"] < 6.0, f"{he['loss']['per_day']} % a day")
ch = he["change"]
check("when to change: an activity limit, what ageing costs now, and the most profitable moment",
      he["threshold"]["pct"] == 70 and he["cost"]["per_hour"] > 0 and ch["best_hours"] > 0 and not ch["never"] and len(he["advice"]) >= 3)
check("the projection runs from a fresh bed (100 %) downward with a likely range",
      he["curve"]["a"][0] == 100.0 and he["curve"]["a"][-1] < he["curve"]["a"][0] and all(l <= m <= u for l, m, u in zip(he["curve"]["lo"], he["curve"]["a"], he["curve"]["hi"])))
C2 = U.Campaign()
C2.catalyst(dict(change_cost=50000, change_hours=24))
check("the numbers of the rule are kept", C2.state()["catalyst"]["change_cost"] == 50000)

# a fresh bed
n_before = len(C.runs)
st = C.catalyst(dict(action="change"))
check("'I changed the catalyst': the next run starts bed 2 at 0 h", st["catalyst"]["fresh_next"] and st["catalyst"]["bed"] == 2 and st["catalyst"]["t_now"] == 0.0
      and st["catalyst"]["check_run"] is None)
check("it can be undone", not C.catalyst(dict(action="undo"))["catalyst"]["fresh_next"])
C.catalyst(dict(action="change"))
C.analyse({})
st = C.simulate({})
cs = st["catalyst"]
check("the first run after it is marked 'fresh bed', its clock is 0 and the virtual bed really is fresh",
      st["runs"][n_before]["fresh"] and cs["tos"][n_before] == 0.0 and cs["beds"][n_before] == 2 and cs["truth"]["runs"][n_before] == 1.0
      and not cs["fresh_next"])
out = C.analyse({})
check("the advisor is given the restarted clock", C._adv.tos is not None and C._adv.tos[n_before] == 0.0 and abs(C._adv.t_next - 24.0) < 1e-9)
he = out["analysis"]["health"]
check("after one run on the new bed the model puts its activity near 100 %", he["status"] == "ageing" and he["activity"]["now"] > 90, str(he.get("activity")))
text = C.export_log()
head, row = text.splitlines()[0].split(","), text.splitlines()[n_before + 1].split(",")
check("the exported log carries the fresh-bed mark", head[-1] == "fresh_bed" and row[-1] == "1" and text.splitlines()[1].split(",")[-1] == "0")
C3 = U.Campaign()
C3.import_csv(dict(text=text))
check("and reading it back restores the beds", C3.beds() == C.beds() and np.allclose(C3.tos_rows()[0], C.tos_rows()[0]))
C.delete_run(dict(i=n_before))
check("deleting the first run of a bed moves the mark to the next one (none left here: one bed again)", max(C.beds()) == 0)

print("\n   a stable catalyst")
Cs = U.Campaign()
Cs.settings(dict(version="v5", deactivation=0.0, seed=2))
Cs.example({})
for _ in range(4):
    if Cs.state()["catalyst"]["check_due"]:
        Cs.check_run({})
    else:
        Cs.analyse({})
        Cs.simulate({})
he = Cs.analyse({})["analysis"]["health"]
qs = Cs.state()["catalyst"]["pairs"]
check("check run on a catalyst that does not age: the pair gives about 100 %", len(qs) >= 1 and abs(qs[0]["ratio"] - 1.0) < 0.06, str(qs[0]["ratio"]))
check("and the model does not claim ageing", he["status"] in ("steady", "early"), he["status"])

# =================================================================================== 4. refusals
print("\n4. Plain-word refusals")
E = U.Campaign()
check("a fresh bed before any run", refuses(lambda: E.catalyst(dict(action="change")), "fresh already"))
check("a negative cost", refuses(lambda: E.catalyst(dict(change_cost=-1)), "negative"))
check("an activity limit of 150 %", refuses(lambda: E.catalyst(dict(min_activity=150)), "between 5 and 99"))
check("a check run with one run in the table", refuses(lambda: E.check_run({}), "at least two runs"))
E.example({})
for r in E.runs:
    r["source"] = "manual"
check("a check run on your own runs is yours to do", refuses(lambda: E.check_run({}), "repeat run 1"))

# =================================================================================== 5. what the model takes into account
print("\n5. What the model takes into account")
F0 = U.Campaign().state()["features"]
check("14 entries before any run, each with a state, a fact, a place and an explanation",
      len(F0) == 14 and all(f["state"] in ("on", "wait", "off") and f["fact"] and f["where"].startswith("#") and f["how"] for f in F0))
by = {f["key"]: f for f in out["analysis"]["features"]}
check("after advice on the ageing campaign: rate laws, heat, ageing, the correction, the planner and the error bars are in use",
      all(by[k]["state"] == "on" for k in ("balance", "kinetics", "heat", "ageing", "correction", "operation", "money", "planner", "uncertainty")))
check("the heat entry names the equilibrium of the main reaction", "351" in by["heat"]["fact"] and "gives off heat" in by["heat"]["fact"], by["heat"]["fact"])
check("v5 does not check the reactions and says how to switch it on", by["repair"]["state"] == "off" and "v7" in by["repair"]["fact"])
G = U.Campaign()
G.use_network(dict(network=Bk.preset("hidden")))
gb = {f["key"]: f for f in G.state()["features"]}
check("a reaction with a hidden intermediate: that entry is in use, the network repair says it does not apply",
      gb["hidden"]["state"] == "on" and gb["repair"]["state"] == "off" and "built" in gb["repair"]["fact"])
G.settings(dict(spec=dict(dT_ad=60)))
check("a limit on the temperature rise switches that entry on", {f["key"]: f for f in G.state()["features"]}["rise"]["state"] == "on")

# =================================================================================== 6. the order of the ageing
print("\n6. The order of the ageing (fast at first, then slower)")
tt = np.array([0.0, 50.0, 400.0])
check("the law: order 1 is exp(-d t), order 2 is 1 / (1 + d t), and a tiny step away from order 1 changes nothing",
      np.allclose(np.exp(ln_activity(0.01, 0.0, tt)), np.exp(-0.01 * tt)) and np.allclose(np.exp(ln_activity(0.01, 1.0, tt)), 1 / (1 + 0.01 * tt))
      and np.allclose(ln_activity(0.01, 1e-7, tt), ln_activity(0.01, 0.0, tt), atol=1e-6))
ok = all(abs(float(np.exp(ln_activity(0.004, q, float(time_to_activity(a_, 0.004, q))))) - a_) < 1e-9 for q in (0.0, 1.0, 2.5) for a_ in (0.7, 0.3))
check("the time to reach an activity is the inverse of the law; a catalyst that does not age never gets there",
      ok and np.isinf(time_to_activity(0.5, 0.0, 1.0)) and np.isinf(time_to_activity(0.5, -0.001, 0.0)))
xb = scale(base_case(0))[0]
v1, v3 = VirtualReactor("complex", seed=0, deactivation=0.05 / 24), VirtualReactor("complex", seed=0, deactivation=0.05 / 24, deact_order=3.0)
r = v1.loss_rate(xb)
for _ in range(20):
    v1.run(xb)
    v3.run(xb)
check("virtual reactor: order 1 loses the same share every run (as before), order 3 follows (1 + 2 r t)^(-1/2) and ages more slowly later",
      abs(v1.activity() - np.exp(-r * 480)) < 1e-9 and abs(v3.activity() - (1 + 2 * r * 480) ** -0.5) < 1e-9 and v3.activity() > v1.activity())
check("the default kinetic ladder is the benchmarked one: the order of the ageing is only fitted when asked for",
      KineticFit(S).models == DEFAULT_MODELS and "decay_n" not in DEFAULT_MODELS and SmartAdvisor("complex").kin.models == DEFAULT_MODELS)


def aged_log(order, rate, n_runs, seed=0, every=4):
    """A log on a virtual catalyst of the given ageing order: the screening runs, then runs near the base case with run 1
    repeated every `every` runs.  Returns physical rows, GC readings and the true activity before each run."""
    vr_ = VirtualReactor("complex", seed=seed, deactivation=rate / 24.0, deact_order=order)
    rng_ = np.random.default_rng(seed)
    Xs = list(scale(screening_runs(base_case(seed))))
    while len(Xs) < n_runs:
        Xs.append(Xs[0].copy() if len(Xs) % every == 0 else np.clip(Xs[0] + rng_.normal(0, 0.06, 5), 0.02, 0.98))
    Xs = np.array(Xs)
    acts, gcs = [], []
    for x_ in Xs:
        acts.append(vr_.activity())
        gcs.append(vr_.run(x_)["gc"])
    return physical(Xs, 1.0), np.array(gcs), np.array(acts), vr_.activity()


ph, g6, act, a_end = aged_log(3.0, 0.10, 30)
n_fit = 17                                               # run 1 and its repeats at runs 9, 13 and 17: four points in time
few = KineticFit(S, seed=0, models=AGEING_MODELS).fit(ph[:10], g6[:10], hours=np.full(10, 24.0))
check(f"fewer than {MIN_TIMES_FOR_ORDER} visits of one set point: the order is not even tried", KineticFit.most_repeats(ph[:10]) < MIN_TIMES_FOR_ORDER
      and "decay_n" not in few.scores and "plain_decay_n" not in few.scores, f"{KineticFit.most_repeats(ph[:10])} visits")
old = KineticFit(S, seed=0).fit(ph[:n_fit], g6[:n_fit], hours=np.full(n_fit, 24.0))
new = KineticFit(S, seed=0, models=AGEING_MODELS).fit(ph[:n_fit], g6[:n_fit], hours=np.full(n_fit, 24.0))
t_end = 24.0 * 30
a_old, a_new = float(old.activity([t_end])[0][0]), float(new.activity([t_end])[0][0])
dn = new.describe()
check("a virtual catalyst of order 3, 17 runs with 3 repeats of run 1: the fit takes a model with the order in it",
      "q" in new.extras() and 1.5 < dn["order"] <= 5.0, f"{new.model}, order {dn.get('order', float('nan')):.1f} ({dn.get('order_lo', 0):.1f}-{dn.get('order_hi', 0):.1f})")
check("its forecast of the activity 13 runs ahead is within 5 points; the exponential calls the catalyst more than 8 points too worn",
      abs(a_new - a_end) < 0.05 and a_old < a_end - 0.08,
      f"true {100 * a_end:.0f} %, with the order {100 * a_new:.0f} %, exponential {100 * a_old:.0f} %")
ph1, g1, act1, a_end1 = aged_log(1.0, 0.03, 30)
new1 = KineticFit(S, seed=0, models=AGEING_MODELS).fit(ph1[:n_fit], g1[:n_fit], hours=np.full(n_fit, 24.0))
a1 = float(new1.activity([t_end])[0][0])
old1 = KineticFit(S, seed=0).fit(ph1[:n_fit], g1[:n_fit], hours=np.full(n_fit, 24.0))
a1o = float(old1.activity([t_end])[0][0])
check("a virtual catalyst that really loses the same share every day: the exponential is within 5 points, the fitted order within 9 "
      "and on the hopeful side (which is why the page keeps both figures)",
      abs(a1o - a_end1) < 0.05 and abs(a1 - a_end1) < 0.09 and a1 > a1o,
      f"true {100 * a_end1:.0f} %, exponential {100 * a1o:.0f} %, with the order {100 * a1:.0f} % ({new1.model})")

P3 = U.Campaign()
check("page: 'how it ages' of the virtual reactor is a setting and is checked", P3.settings(dict(deact_order=3, deactivation=10.0, version="v5"))["settings"]["deact_order"] == 3.0
      and refuses(lambda: P3.settings(dict(deact_order=9)), "between 1 and 5"))
P3.example({})
rngp = np.random.default_rng(5)
with P3.lock:
    x1 = scale(np.array([[P3.runs[0][k] for k in ("P", "VA", "VB", "VI", "T")]]))[0]
    while len(P3.runs) < 21:
        P3._virtual_run(x1.copy() if len(P3.runs) % 4 == 0 else np.clip(x1 + rngp.normal(0, 0.06, 5), 0.02, 0.98), 1.0)
    P3._invalidate()
outp = P3.analyse({})
hp, cp = outp["analysis"]["health"], outp["state"]["catalyst"]
check("page: with four check runs on a catalyst that ages fast at first, the health card reports the order and says the ageing is slowing down",
      hp["status"] == "ageing" and hp["loss"]["order"] is not None and hp["loss"]["order"] > 1.3 and "more slowly" in hp["text"],
      f"order {hp['loss'].get('order')}, {hp['headline']}")
thp = hp["threshold"]
check("page: the first law's forecast is kept as the other reading (in the numbers, the chart and, when the two differ, the advice)",
      thp.get("hours_first_law") is not None and "first_law" in hp["curve"] and len(hp["curve"]["first_law"]) == len(hp["curve"]["a"])
      and (abs(thp["hours_first_law"] - thp["hours"]) <= hp["hours_per_run"] or any("The other reading" in a_ for a_ in hp["advice"])),
      f"{thp.get('hours_first_law')} h against {thp['hours']} h")
check("page: its activity estimate is within 8 points of the virtual reactor's real activity",
      abs(hp["activity"]["now"] - 100 * cp["truth"]["now"]) < 8, f"model {hp['activity']['now']:.0f} %, real {100 * cp['truth']['now']:.0f} %")

P4 = U.Campaign()
P4.settings(dict(version="v5", deactivation=10.0, deact_order=3, seed=1))
P4.example({})
for _ in range(5):
    P4.check_run({})
an4 = P4.analyse({})["analysis"]
check("page: ageing found without product blocking (model 'plain_decay' or 'plain_decay_n'): the chemistry notes say so instead of failing",
      an4["health"]["status"] == "ageing" and an4["chemistry"]["K_C"] is None
      and any("rate laws alone" in n_ and "losing activity" not in n_ for n_ in an4["chemistry"]["notes"]), an4["health"]["model"])

print("\nALL PASSED" if not FAILS else f"\n{len(FAILS)} FAILED: " + "; ".join(FAILS))
raise SystemExit(1 if FAILS else 0)
