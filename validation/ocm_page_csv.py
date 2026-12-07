"""
A literature table of methane-coupling runs -> a run log the web page can import.

    python validation/ocm_page_csv.py                       # validation/data/ocm_ohyama/ocm_namnw.csv -> ..._page.csv
    python validation/ocm_page_csv.py my_table.csv out.csv
    python reactor_ui.py --rig ocm                          # then: Your reaction, Import CSV

The table (Mn-Na2WO4/SiO2 runs collected from the literature; free to download, not to be passed on,
so neither file is in the repository) gives for every run: catalyst mg, the share of CH4 + O2 in the
feed (%), the total flow (mL/min), CH4/O2, the temperature (K), the O2 and CH4 conversions (%) and the
selectivities (%, carbon basis) to CO, CO2, C2H6 and C2H4.  The page wants set points and a GC reading:

    A = CH4   B = O2   X = C2H6 (ethane, the intermediate)   C = C2H4 (ethylene, wanted)
    D = CO2   E = CO   I = the inert

    flow of A = total x share x ratio / (ratio + 1)       flow of B = total x share / (ratio + 1)
    inert     = total x (1 - share)                       pressure  = 1 bar (not in the table: assumed)
    outlet:  CH4 = A (1 - X_CH4),  O2 = B (1 - X_O2),  C2H4 = A X_CH4 S_C2H4 / 2,  C2H6 = A X_CH4 S_C2H6 / 2,
             CO2 = A X_CH4 S_CO2,  CO = A X_CH4 S_CO,  inert unchanged; the page rescales the sum to 100 %.

Water and hydrogen are not entered (a dry GC, and no block makes them).  The selectivities of this table
do not always add up to 100 %: the numbers are taken as they are.

Every row is marked as a fresh bed: the runs come from different papers and catalyst charges, so the
order of the rows says nothing about ageing, and the page must not read a drift into it.
"""
import os
import sys
import csv

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "data", "ocm_ohyama", "ocm_namnw.csv")
COLS = ["pressure_bar", "flow_A_mL_min", "flow_B_mL_min", "flow_I_mL_min", "temperature_C", "catalyst_g",
        "gc_A", "gc_B", "gc_C", "gc_D", "gc_E", "gc_X", "gc_I", "fresh_bed"]


def convert(r):
    f = lambda k: float(r[k])
    tot, share, ratio = f("Total_flow"), f("CH4+O2") / 100.0, f("CH4O2")
    A, B, I = tot * share * ratio / (ratio + 1), tot * share / (ratio + 1), tot * (1 - share)
    used = A * f("CH4 conv") / 100.0
    out = dict(A=A - used, B=B * (1 - max(0.0, min(100.0, f("O2 conv"))) / 100.0), C=used * f("C2H4") / 200.0,
               D=used * f("CO2") / 100.0, E=used * f("CO") / 100.0, X=used * f("C2H6") / 200.0, I=I)
    s = sum(out.values())
    return [1.0, round(A, 2), round(B, 2), round(I, 2), round(f("Temp") - 273.15, 1), round(f("Weight") / 1000.0, 4)] + \
           [round(100.0 * out[k] / s, 4) for k in "ABCDEXI"] + [1]


def main(src=SRC, dst=None):
    dst = dst or os.path.splitext(src)[0] + "_page.csv"
    with open(src, encoding="utf-8-sig") as fh:
        rows = [r for r in csv.DictReader(fh) if (r.get("Temp") or "").strip()]
    with open(dst, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLS)
        w.writerows(convert(r) for r in rows)
    print(f"{len(rows)} runs -> {dst}")
    return dst


if __name__ == "__main__":
    main(*sys.argv[1:3])
