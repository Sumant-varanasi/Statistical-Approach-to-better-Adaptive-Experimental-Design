"""
Write validation/data/tested_datasets.xlsx: the real measurements the twin was actually tested on, in one
workbook (one sheet per data set, exactly the rows that were used), with where each came from.

    python validation/fetch_data.py
    python validation/make_tested_data_sheet.py

The workbook is written into validation/data/, which is NOT in git: the methane-coupling data may be
downloaded freely but not redistributed, so this file is for your own use and must not be pushed or passed on.
"""
import os
import csv
import json
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(DATA, "tested_datasets.xlsx")
FONT = "Arial"
HEAD = PatternFill(fill_type="solid", start_color="1F2A44", end_color="1F2A44")
CALC = PatternFill(fill_type="solid", start_color="FCEFD0", end_color="FCEFD0")
WARN = PatternFill(fill_type="solid", start_color="F9DEDC", end_color="F9DEDC")


def put(ws, r, c, v, bold=False, color="141820", fill=None, wrap=False, size=10, fmt=None, link=None):
    x = ws.cell(row=r, column=c, value=v)
    x.font = Font(name=FONT, size=size, bold=bold, color=("0563C1" if link else color), underline=("single" if link else None))
    x.alignment = Alignment(wrap_text=wrap, vertical="top")
    if fill is not None:
        x.fill = fill
    if fmt:
        x.number_format = fmt
    if link:
        x.hyperlink = link
    return x


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def header(ws, row, names, widths=None, calc=(), freeze=True):
    for j, n in enumerate(names, 1):
        put(ws, row, j, n, bold=True, color="FFFFFF", fill=HEAD, wrap=True)
        ws.column_dimensions[get_column_letter(j)].width = (widths[j - 1] if widths else 13)
    for j in calc:
        ws.cell(row=row, column=j).fill = PatternFill(fill_type="solid", start_color="9A6400", end_color="9A6400")
    ws.row_dimensions[row].height = 32
    if freeze:
        ws.freeze_panes = ws.cell(row=row + 1, column=1)


def read_json(*parts):
    p = os.path.join(HERE, "results", *parts)
    if os.path.exists(p):
        with open(p) as fh:
            return json.load(fh)
    return None


def main():
    wb = Workbook()
    rm = wb.active
    rm.title = "Read me"

    # ------------------------------------------------------------------ methane coupling: the 10 catalysts replayed
    ocm = read_json("ocm_replay", "summary.json")
    with open(os.path.join(DATA, "ocm_nguyen", "ocm_hte.csv"), encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    by = {}
    for r in rows:
        by.setdefault(r["Name"].strip(), []).append(r)
    names = ocm["catalysts"] if ocm else sorted((n for n in by if len(by[n]) == 216 and n != "Blank"),
                                                key=lambda n: -max(float(r["C2y"]) for r in by[n]))[:10]
    cols = ["Temp", "Total_flow", "Ar_flow", "CH4_flow", "O2_flow", "CT", "CH4/O2", "CH4_conv", "C2y", "C2H6y", "C2H4y", "COy", "CO2y",
            "C2s", "C2H6s", "C2H4s", "COs", "CO2s"]
    ws = wb.create_sheet("Methane coupling")
    put(ws, 1, 1, "Oxidative coupling of methane: the 10 catalysts the advisor was replayed on, 216 measured conditions each", bold=True, size=12)
    put(ws, 2, 1, "Source: Nguyen et al., ACS Catal. 2020, 10, 921-932 (CADS, Hokkaido University). NOT FOR REDISTRIBUTION: keep this sheet to yourself.", fill=WARN)
    put(ws, 3, 1, "Units as in the source: Temp in C, flows in mL/min, CT = contact time in s, conversion / yields (y) / selectivities (s) in %. "
                  "The last column is worked out here: this row's C2 yield as a share of the catalyst's best.", color="4A5160")
    H = 5
    header(ws, H, ["Catalyst"] + cols + ["C2 yield, % of this catalyst's best"], widths=[22] + [10] * len(cols) + [16], calc=(len(cols) + 2,))
    r = H + 1
    cy = get_column_letter(2 + cols.index("C2y"))
    first = r
    for n in names:
        for row in by[n]:
            put(ws, r, 1, n)
            for j, c in enumerate(cols, 2):
                put(ws, r, j, num(row[c]))
            r += 1
    last = r - 1
    for k in range(first, last + 1):
        put(ws, k, len(cols) + 2, f"=100*{cy}{k}/MAXIFS(${cy}${first}:${cy}${last},$A${first}:$A${last},$A{k})".replace("MAXIFS", "_xlfn.MAXIFS"),
            fill=CALC, fmt="0.0")
    ws.auto_filter.ref = f"A{H}:{get_column_letter(len(cols) + 2)}{last}"
    n_ocm = last - first + 1

    # ------------------------------------------------------------------ methanol: the 94 plug-flow runs
    with open(os.path.join(DATA, "methanol_slotboom", "Data_Methanol_Kinetics.csv"), encoding="utf-8-sig") as fh:
        mrows = [x for x in csv.DictReader(fh) if x["Reactor"].strip() == "0"]
    mcols = ["No", "T", "P", "phiV", "CO2_in", "CO_in", "H2_in", "N2_in", "CO2_out", "CO_out", "H2_out", "MeOH_out", "H2O_out", "N2_out", "Density", "d", "L"]
    wm = wb.create_sheet("Methanol synthesis")
    put(wm, 1, 1, "Methanol synthesis on an industrial Cu/ZnO/Al2O3 catalyst: the 94 plug-flow runs the model was fitted and tested on", bold=True, size=12)
    put(wm, 2, 1, "Source: Slotboom et al., Chem. Eng. J. 389 (2020) 124181; data doi 10.17632/fxwg9nbz2z.1 (Mendeley Data). Licence CC BY 4.0: may be shared with this credit.")
    put(wm, 3, 1, "Units as in the source: T in C, P in bar, phiV = feed flow in mL/min, compositions in mole %, Density in kg/m3, d and L in m. "
                  "The amber columns are worked out here from the others.", color="4A5160")
    extra = ["Catalyst in the bed, g", "Methanol yield, % of the CO2 fed (carbon basis)", "Hotter than 225 C? (the runs the model had to predict unseen)",
             "In the advisor replay? (first bed)"]
    header(wm, H, mcols + extra, widths=[6, 9, 6, 9] + [9] * 10 + [9, 9, 9] + [12, 16, 18, 14], calc=tuple(range(len(mcols) + 1, len(mcols) + 5)))
    L_ = {c: get_column_letter(j) for j, c in enumerate(mcols, 1)}
    for i, row in enumerate(mrows):
        k = H + 1 + i
        for j, c in enumerate(mcols, 1):
            put(wm, k, j, num(row[c]))
        b = len(mcols)
        put(wm, k, b + 1, f"={L_['Density']}{k}*PI()*{L_['d']}{k}^2/4*{L_['L']}{k}*1000", fill=CALC, fmt="0.00")
        put(wm, k, b + 2, f"=100*{L_['MeOH_out']}{k}/({L_['CO2_out']}{k}+{L_['CO_out']}{k}+{L_['MeOH_out']}{k})", fill=CALC, fmt="0.0")
        put(wm, k, b + 3, f'=IF({L_["T"]}{k}>=225,"yes","no")', fill=CALC)
        put(wm, k, b + 4, f'=IF({get_column_letter(b + 1)}{k}<1,"yes","no")', fill=CALC)
    m_last = H + len(mrows)
    wm.auto_filter.ref = f"A{H}:{get_column_letter(len(mcols) + 4)}{m_last}"

    # ------------------------------------------------------------------ ageing: the activity record
    with open(os.path.join(DATA, "methanol_kaps", "DataInfo.csv"), encoding="utf-8-sig") as fh:
        krows = [x for x in csv.DictReader(fh) if (x["activity_in_[-]"] or "").strip()]
    wk = wb.create_sheet("Catalyst ageing")
    put(wk, 1, 1, "Activity of a commercial CuO/ZnO/Al2O3 methanol catalyst while in use: the points the ageing law was tested on", bold=True, size=12)
    put(wk, 2, 1, "Source: Kaps, Kortuz, Stefanova Wolff, Seidel-Morgenstern, Edmond (Max Planck Society) 2026, doi 10.17617/3.ANXNFF. Licence CC BY 4.0: may be shared with this credit.")
    put(wk, 3, 1, "Activity 1 = a fresh charge, measured again and again at one reference condition. The amber column is worked out here.", color="4A5160")
    header(wk, H, ["Experiment", "Catalyst charge", "Catalyst mass, g", "Days in use", "Activity (1 = fresh)", "Activity, % of fresh"],
           widths=[14, 12, 12, 12, 14, 14], calc=(6,))
    for i, row in enumerate(krows):
        k = H + 1 + i
        put(wk, k, 1, row["experiment-ID"])
        put(wk, k, 2, num(row["catalyst_charge-Nr"]))
        put(wk, k, 3, num(row["catalyst_mass_in_[g]"]))
        put(wk, k, 4, num(row["catalyst_runtime_in_[d]"]), fmt="0.0")
        put(wk, k, 5, num(row["activity_in_[-]"]), fmt="0.000")
        put(wk, k, 6, f"=100*E{k}", fill=CALC, fmt="0")
    k_last = H + len(krows)
    wk.auto_filter.ref = f"A{H}:F{k_last}"

    # ------------------------------------------------------------------ read me
    rm.column_dimensions["A"].width = 30
    for c, w in zip("BCDEFG", (16, 40, 44, 34, 46, 60)):
        rm.column_dimensions[c].width = w
    put(rm, 1, 1, "The real data sets the twin was tested on", bold=True, size=16)
    put(rm, 2, 1, "Three public data sets, exactly the rows that were used. Amber columns are worked out in this workbook; everything else is as published.", color="4A5160")
    put(rm, 3, 1, "The methane-coupling sheet may NOT be redistributed (terms of its source): do not put this workbook on GitHub or pass it on. "
                  "The other two sheets are CC BY 4.0 and may be shared with their credit.", bold=True, fill=WARN)
    header(rm, 5, ["Sheet", "Rows here", "What it is", "Cite as", "Terms", "What was tested on it", "What came out"],
           widths=[30, 16, 40, 44, 34, 46, 60], freeze=False)
    o, me, mr, ag = ocm, read_json("methanol_equilibrium", "summary.json"), read_json("methanol_replay", "summary.json"), read_json("ageing_kaps", "summary.json")
    res_o = "not run yet"
    if o:
        m = o["methods"]
        res_o = (f"GOOD. After {o['budget']} of 216 conditions the advisor had found {m['advisor']['at_end']:.0f} % of the best C2 yield; Bayesian optimisation without "
                 f"chemistry {m['gp_ei']['at_end']:.0f} %, one factor at a time {m['ofat']['at_end']:.0f} %, random choice {m['random']['at_end']:.0f} %.")
    res_m = "not run yet"
    if me:
        v = me["variants"]
        res_m = (f"GOOD. Fitted on the runs below 225 C, the model told the true heats predicts the hotter runs (R2 {v['right']['hot']['r2_meoh']:.2f} methanol, "
                 f"{v['right']['hot']['r2_co']:.2f} CO); told 'hardly any heat' it fails (R2 {v['neutral']['hot']['r2_meoh']:.2f}, {v['neutral']['hot']['r2_co']:.2f}).")
        if mr:
            q = mr["methods"]
            res_m += (f" Replay on the first bed: after {mr['budget']} of {mr['pool']} runs the advisor had found {q['advisor']['at_end']:.0f} % of the best methanol yield; "
                      f"Bayesian optimisation without chemistry {q['gp_ei']['at_end']:.0f} %, random choice {q['random']['at_end']:.0f} %.")
    res_a = "not run yet"
    if ag:
        c6 = ag[max(ag, key=lambda k: ag[k]["points"])]
        res_a = (f"FAILED AT FIRST, NOW GOOD. The twin's first law (the same share lost every day) expects 30 % activity on day "
                 f"{c6['laws']['exponential']['day_30pct_forecast']:.0f}; the catalyst really got there on day {c6['day_first_below_30pct']:.0f}. "
                 f"The twin now also fits the order of the ageing and then expects day {c6['laws']['order_n']['day_30pct_forecast']:.0f}.")
    table = [
        ("Methane coupling", f"=COUNTA('Methane coupling'!A{first}:A{last})", "Oxidative coupling of methane in a fixed bed: 10 catalysts x 216 conditions (temperature, flows of CH4, O2 and Ar) with the yields of C2H6, C2H4, CO, CO2",
         "Nguyen et al., ACS Catal. 2020, 10, 921-932, doi 10.1021/acscatal.9b04293", "Free download; cite the paper; NOT for redistribution",
         "The advisor replayed against the table: 5 first runs, then 15 chosen (validation/ocm_replay.py)", res_o),
        ("Methanol synthesis", f"=COUNTA('Methanol synthesis'!A{H + 1}:A{m_last})", "Methanol from CO2 + H2 on an industrial Cu/ZnO/Al2O3 catalyst, plug-flow runs with the full outlet composition",
         "Slotboom et al., Chem. Eng. J. 389 (2020) 124181; data doi 10.17632/fxwg9nbz2z.1", "CC BY 4.0",
         "The equilibrium physics: what the model is told about the heats of reaction (validation/methanol_equilibrium.py); and a replay (validation/methanol_replay.py)", res_m),
        ("Catalyst ageing", f"=COUNTA('Catalyst ageing'!A{H + 1}:A{k_last})", "Activity of a commercial methanol catalyst followed for up to 162 days over three charges",
         "Kaps, Kortuz, Stefanova Wolff, Seidel-Morgenstern, Edmond 2026, doi 10.17617/3.ANXNFF", "CC BY 4.0",
         "The ageing law and the forecast of when to change the catalyst (validation/ageing_kaps.py)", res_a),
    ]
    for i, row in enumerate(table, 6):
        for j, v in enumerate(row, 1):
            put(rm, i, j, v, bold=(j == 1), wrap=True)
        rm.row_dimensions[i].height = 96
    wb.save(OUT)
    print("wrote", OUT, f"({n_ocm} + {len(mrows)} + {len(krows)} rows)")


if __name__ == "__main__":
    main()
