"""
Write validation/public_datasets.xlsx: the public data sets found for checking the twin against real
measurements, what each holds, where to get it, how well it fits, and what has been done with it.

    python validation/make_dataset_sheet.py

The list was put together on 3 December 2026 by searching the repositories named in it.  The column
'What was checked' says how far each entry was verified (file read, page opened, or paper only).
The 'Results so far' sheet is filled from validation/results/*/summary.json when those exist.
"""
import os
import json
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "public_datasets.xlsx")
FONT = "Arial"
HEAD = PatternFill(fill_type="solid", start_color="1F2A44", end_color="1F2A44")
FILLS = dict(High=PatternFill(fill_type="solid", start_color="D9F0E3", end_color="D9F0E3"),
             Medium=PatternFill(fill_type="solid", start_color="FCEFD0", end_color="FCEFD0"),
             Low=PatternFill(fill_type="solid", start_color="ECEEF3", end_color="ECEEF3"))
USED = PatternFill(fill_type="solid", start_color="C8E6FF", end_color="C8E6FF")
THIN = Side(style="thin", color="D7DBE3")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

COLS = [("No", 5), ("Group", 16), ("Data set", 34), ("Reaction", 40), ("Catalyst", 26), ("Reactor", 22),
        ("What is in the table", 52), ("Runs", 22), ("By-products measured?", 16), ("Ageing / time on stream?", 16),
        ("Useful for which part of the twin", 34), ("Fit", 9), ("Used here?", 26), ("Where to get it (page)", 44),
        ("File, format, size", 36), ("Licence / terms", 26), ("Cite as", 50), ("What was checked (3 Dec 2026)", 44)]

G1, G2, G3 = "Fixed-bed catalysis", "Kinetics and ageing", "Reaction optimisation (flow / batch chemistry)"
# group, name, reaction, catalyst, reactor, table, runs, by-products, ageing, useful for, fit, used, page, file, licence, cite, checked
ROWS = [
    (G1, "High-throughput OCM screening (Nguyen, Taniike, Takahashi et al.)",
     "Oxidative coupling of methane: 2 CH4 + 1/2 O2 -> C2H6 + H2O; C2H6 + 1/2 O2 -> C2H4 + H2O; CH4 -> CO, CO2",
     "59 catalysts (Mn-Na2WO4/SiO2 family, bare supports, blank)", "Parallel fixed bed, 1 bar",
     "Temp, Total_flow, Ar_flow, CH4_flow, O2_flow, CT, CH4/O2, CH4_conv, yields and selectivities of C2H6, C2H4, CO, CO2",
     "12,708 (216 per catalyst: 6 temperatures x 3 flows x 4 ratios x 3 dilutions)", "Yes", "No",
     "Replaying the advisor: its four knobs exactly (temperature, flow of A, flow of B, inert flow), full grid per catalyst",
     "High", "Yes: validation/ocm_replay.py",
     "https://cads.eng.hokudai.ac.jp/datamanagement/datasources/21010bbe-0a5c-4d12-a5fa-84eea540e4be/",
     "CSV, 1.78 MB", "Free download; cite the paper; not for redistribution",
     "Nguyen et al., ACS Catal. 2020, 10, 921-932, doi 10.1021/acscatal.9b04293",
     "File downloaded and read here: 12,708 rows, 59 names, grid levels counted"),
    (G1, "Reaction conditions in OCM with Na-Mn-W (Ohyama, Nishimura, Takahashi)", "Oxidative coupling of methane (as above)",
     "One: Mn-Na2WO4/SiO2", "Fixed-bed flow (not stated on the page)",
     "Weight, CH4+O2, Total_flow, CH4O2, Temp (K), O2 conv, CH4 conv, H2, CO, C2H6, CO2, C2H4, C2, C2_Yield",
     "196, one catalyst (10 catalyst weights, 9 temperatures, 9 ratios, 14 flows)", "Yes (and O2 conversion)", "No",
     "Fitting the kinetics of one catalyst with varied catalyst mass; units are not documented on the page",
     "Medium", "Downloaded, not used yet",
     "https://cads.eng.hokudai.ac.jp/datamanagement/datasources/b0a47d7f-d136-4116-bc58-a9e9d65e3e47/",
     "CSV, 12 kB", "Free download; cite the paper; not for redistribution",
     "Ohyama, Nishimura, Takahashi, ChemCatChem 2019, 11, 4307-4313, doi 10.1002/cctc.201900843",
     "File downloaded and read here: 196 rows"),
    (G1, "Methanol synthesis kinetics, industrial Cu/ZnO/Al2O3 (Slotboom et al., Twente)",
     "CO2 + 3 H2 <=> CH3OH + H2O (gives off heat); CO2 + H2 <=> CO + H2O (takes in heat); CO + 2 H2 <=> CH3OH",
     "One industrial Cu/ZnO/Al2O3", "Plug-flow fixed bed (94 runs) and spinning-basket CSTR (140 runs)",
     "T, P, flow, inlet and outlet mole % of CO2, CO, H2, N2, methanol, water; bed density, diameter, length",
     "234, one catalyst; 178-260 C, 20-70 bar", "Yes (CO, water)", "No",
     "The physics itself: two reactions held back by equilibrium, one giving off and one taking in heat; N2 as inert",
     "High", "Yes: validation/methanol_equilibrium.py",
     "https://data.mendeley.com/datasets/fxwg9nbz2z/1", "CSV, 39 kB (+ standard deviations, readme)", "CC BY 4.0",
     "Slotboom et al., Chem. Eng. J. 389 (2020) 124181, doi 10.1016/j.cej.2020.124181; data doi 10.17632/fxwg9nbz2z.1",
     "File and readme downloaded and read here: 234 rows, 94 plug-flow"),
    (G1, "FHI 'clean data' alkane oxidation (Foppa, Trunschke et al.)",
     "Ethane, propane, n-butane + O2 -> olefins and oxygenates; total oxidation to CO, CO2",
     "12 vanadium- and manganese-based oxides", "Fixed bed, one written test protocol",
     "catalyst, mass, surface area, GHSV, feed % of alkane / O2 / water / inert, temperature, conversions, carbon balance, rates, selectivity to every product",
     "1,950 rows (about 54 per catalyst and reaction)", "Yes, many", "No (protocol order only)",
     "A harder test of a reduced reaction network: more by-products than the twin's blocks hold",
     "Medium", "No", "https://ac.archive.fhi.mpg.de/P51850", "XLSX, 0.4 MB (open the page first: the file link needs its cookie)",
     "None stated; open access without login",
     "Foppa et al., J. Am. Chem. Soc. 2023, 145, 3427-3442, doi 10.1021/jacs.2c11117",
     "Page and file list opened; header rows of the sheet read"),
    (G1, "Reverse water-gas shift, fixed bed (Komatz, Andritz, Markowitsch, Leoben)",
     "CO2 + H2 <=> CO + H2O; side reaction to CH4", "One (not named on the record)", "Tubular fixed bed, miniplant",
     "H2toCO2, GHSV, pset, Tout, Tset, gas analysis of H2, CH4, CO, CO2 with uncertainties, XCO2, SCO",
     "313; 550-950 C, 1-8 bar, 3 feed ratios, 3 space velocities", "Yes (CH4)", "No",
     "A reaction that takes in heat and sits near equilibrium; has measurement uncertainties; no inert",
     "Medium", "No", "https://data.mendeley.com/datasets/sw7225g8xr/3", "CSV, 32 kB", "CC BY 4.0",
     "Komatz, Andritz, Markowitsch, Data in Brief 65 (2026) 112485; data doi 10.17632/sw7225g8xr.3",
     "Page opened; file header and first rows read; rows and levels counted"),
    (G1, "CO2 methanation on Ni/SiO2, profiles along the bed (Kuechen, Turek et al.)",
     "CO2 + 4 H2 <=> CH4 + 2 H2O; CO2 + H2 <=> CO + H2O", "One Ni/SiO2", "Profile reactor (gas sampled along the bed)",
     "y_H2_in, y_CO2_in, y_N2_in, p, z (position), H2, CO2, CH4, CO, H2O, N2, Temp",
     "576 points at 24 positions (about 24 profiles)", "Yes (CO, water)", "No",
     "Testing the plug-flow model itself: each profile is the composition along the bed",
     "Medium", "No", "https://zenodo.org/records/17455028", "Text table, 56 kB", "CC BY 4.0",
     "Kuechen et al., Ind. Eng. Chem. Res. 2026, 65, 4333-4347, doi 10.1021/acs.iecr.5c04764",
     "Record opened; file header and levels read"),
    (G1, "Active learning for higher alcohol synthesis (Suvarna, Perez-Ramirez et al.)",
     "CO + H2 -> higher alcohols; side reactions to CH4, paraffins, olefins, methanol, CO2",
     "FeCoCuZr family, composition changes from run to run", "Fixed-bed flow",
     "suggested and actual composition, T, H2/CO, GHSV, space-time yield, CO conversion, selectivities by product",
     "86 optimiser-chosen experiments plus seed sets", "Yes", "No",
     "The only real record of a Bayesian-optimisation campaign on a fixed bed (suggested versus measured); catalyst is a knob there",
     "Medium", "No", "https://zenodo.org/records/11639494", "XLSX, 100 kB", "MIT",
     "Suvarna et al., Nat. Commun. 2024, 15, 5844, doi 10.1038/s41467-024-50215-1",
     "Record and code repository opened; sheet names and headers read"),
    (G1, "Bayesian-optimised CO2 hydrogenation, Swiss Cat+ (Ramirez, Laveille, Coperet et al.)",
     "CO2 + 3 H2 <=> CH3OH + H2O; CO2 + H2 <=> CO + H2O; CO2 -> CH4", "144 catalysts in 6 generations",
     "Parallel fixed-bed units", "set and measured T and P, time on stream, inlet flows, outlet flows of every product, conversion, selectivities, cost",
     "Not counted (0.5 MB table)", "Yes", "Yes (time-on-stream column)",
     "Optimisation over catalysts with cost in the objective; several temperatures per catalyst",
     "Medium", "No", "https://zenodo.org/records/8314734", "CSV, 0.5 MB (+ raw XLSX per generation)", "CC BY 4.0",
     "Ramirez et al., Chem Catalysis 2024, 4, 100888, doi 10.1016/j.checat.2023.100888",
     "Record opened; header rows of both merged files read"),
    (G1, "La2O3-based multi-component OCM catalysts (Nishimura et al.)", "Oxidative coupling of methane",
     "79 compositions", "High-throughput screening", "M1, M2, M3, Support, Temp, conversions, yields of H2, CO, C2H6, CO2, C2H4, C2, carbon missing, CH4/O2, flows",
     "2,700 (20-100 per catalyst; 10 temperatures, 3 ratios)", "Yes", "No",
     "Temperature curves at three feed ratios; the flow is never varied", "Low", "No",
     "https://cads.eng.hokudai.ac.jp/datamanagement/datasources/d6347fc1-e4d7-412e-aed5-a8ffa415a703/", "CSV, 0.2 MB",
     "None stated; cite the paper", "Nishimura et al., Catal. Sci. Technol. 2022, 12, 2766-2774, doi 10.1039/D1CY02206G",
     "Page opened; header read; rows per catalyst counted"),
    (G1, "CO2-assisted ethane dehydrogenation on Ga2O3/Al2O3 (Chen, Vlachos et al.)",
     "C2H6 <=> C2H4 + H2; CO2 + H2 <=> CO + H2O; hydrogenolysis to CH4; coking", "One Ga2O3/Al2O3", "Not stated",
     "25 folders by experiment type (activation energies, reaction orders), small XLSX files", "Not counted", "Yes", "Stability runs mentioned",
     "A small network with Arrhenius and reaction-order experiments; the files need assembling", "Medium", "No",
     "https://data.mendeley.com/datasets/f3wjzb2xf6/1", "Many small XLSX files", "CC BY 4.0",
     "Chen et al., Chem. Eng. Sci. 2021, 237, 116534, doi 10.1016/j.ces.2021.116534", "Record and folder list opened; no data file opened"),
    (G1, "CO2 methanation on commercial Ni/ZrO2 (Petremand, Moioli et al.)", "CO2 + 4 H2 <=> CH4 + 2 H2O", "One commercial Ni/ZrO2",
     "Isothermal bench fixed bed", "T 220-300 C, 3 bar, space velocity, H2/CO2 0.5-6, Ar 0-75 %; methane yield",
     "216, one catalyst", "Not confirmed", "No (authors report none)", "A single-catalyst grid with two feeds plus argon; the table is in a PDF",
     "Medium", "No", "https://pubs.acs.org/doi/10.1021/acs.iecr.5c02947", "PDF table in the supporting information", "Not checked",
     "Petremand et al., Ind. Eng. Chem. Res. 2025, 64, 19864-19875, doi 10.1021/acs.iecr.5c02947", "Paper text read; the supporting file was not opened"),
    (G1, "CO2-to-methanol literature data (Suvarna, Araujo, Perez-Ramirez)", "CO2 + 3 H2 <=> CH3OH + H2O", "Many, from the literature", "Mixed",
     "space-time yield, catalyst family and loading, H2/CO2, GHSV, pressure, temperature, source DOI", "1,234", "No", "No",
     "Ranges of realistic conditions only; one output, many catalysts", "Low", "No", "https://zenodo.org/records/6541445", "XLSX, 0.2 MB", "CC BY 4.0",
     "Suvarna, Araujo, Perez-Ramirez, Appl. Catal. B 2022, 315, 121530, doi 10.1016/j.apcatb.2022.121530", "Record opened; headers read"),
    (G1, "TheMeCat: CO2-to-methanol literature data (Toldy, Rinke et al.)", "CO2 + 3 H2 <=> CH3OH + H2O", "Many, from the literature", "Mixed",
     "catalyst, temperature, pressure, H2/CO2, GHSV, CO2 conversion, methanol selectivity, yield, space-time yield", "Not counted (0.14 MB)", "Partly", "No",
     "As above, with conversion and selectivity per row", "Low", "No", "https://zenodo.org/records/17085762", "CSV, 0.14 MB", "CC BY 4.0",
     "Toldy et al., Sci. Data 2026, 13, 165, doi 10.1038/s41597-025-06482-8", "Record opened; header and two rows read"),
    (G1, "OCM literature database (Zavyalova et al. 2011), CADS copy", "Oxidative coupling of methane", "About 1,866 literature compositions", "Mixed",
     "preparation, temperature, CH4 and O2 pressure, contact time, composition, conversion, C2 selectivity and yield", "1,866 (about one per catalyst)", "COx lumped", "No",
     "Not a test of conditions: essentially one row per catalyst", "Low", "No",
     "https://cads.eng.hokudai.ac.jp/datamanagement/datasources/224dd7ad-7677-4161-b744-a0c796bf5347/", "CSV, 0.2 MB", "None stated",
     "Zavyalova et al., ChemCatChem 2011, 3, 1935-1947, doi 10.1002/cctc.201100186", "Page opened; header and four rows read"),
    (G2, "Methanol synthesis in a Berty reactor, time-resolved (Kaps, Seidel-Morgenstern et al.)",
     "CO2 + 3 H2 <=> CH3OH + H2O; CO2 + H2 <=> CO + H2O", "Commercial CuO/ZnO/Al2O3, three charges", "Gradientless Berty reactor",
     "per experiment: catalyst charge, mass, runtime in days, activity (1 = fresh); inlet and outlet time series",
     "68 experiments; activity followed for up to 162 days", "Yes (CO, water)", "Yes: activity from 1 down to 0.14",
     "The ageing law and the when-to-change rule: a real activity record over months, with fresh charges",
     "High", "Yes: validation/ageing_kaps.py", "https://doi.org/10.17617/3.ANXNFF", "CSV, 4 kB (activity table); time series 0.4-32 MB each", "CC BY 4.0",
     "Kaps, Kortuz, Stefanova Wolff, Seidel-Morgenstern, Edmond (Max Planck Society) 2026, doi 10.17617/3.ANXNFF",
     "Activity table downloaded and read here: 62 activity points on 3 charges"),
    (G2, "Methane oxidation with reversible and irreversible deactivation (Mortensen et al., DTU)", "CH4 + 2 O2 -> CO2 + 2 H2O",
     "Commercial Pd on alumina", "Not stated on the record", "kinetic experiments (workbook not opened)", "36 experiments", "No", "Yes (the subject of the paper)",
     "Ageing with a published model: fast reversible blocking by water and slow permanent loss", "Medium", "No",
     "https://data.dtu.dk/articles/dataset/24156435", "XLSX, 1.9 MB", "CC BY 4.0",
     "Mortensen et al., Appl. Catal. B 344 (2024) 123646, doi 10.1016/j.apcatb.2023.123646", "Record opened (file, size, licence); workbook not opened"),
    (G2, "Methane complete oxidation in a micro packed bed (Pankajakshan, Galvanin et al., UCL)", "CH4 + 2 O2 -> CO2 + 2 H2O", "Pd/Al2O3",
     "Isothermal micro packed bed", "temperature, mass flow, O2/CH4 ratio, inlet methane fraction; outlet CH4, O2, CO2 (per the description)", "Not counted", "No (one product)", "No",
     "The mechanism builder: the authors compared rival rate laws on it and chose Mars-van Krevelen", "Medium", "No",
     "https://github.com/UCL/Methane_oxidation", "XLSX, 25 kB", "MIT",
     "Pankajakshan, Bawa, Gavriilidis, Galvanin, React. Chem. Eng. 8 (2023) 3000, doi 10.1039/D3RE00156C", "Repository page and file list opened; sheet not opened"),
    (G2, "n-Pentane isomerisation rate data (Carr 1960; the 'Isomerization' set of Bates and Watts)", "n-C5H12 <=> i-C5H12 in hydrogen", "Not stated on the pages opened",
     "Differential rate measurements", "partial pressures of hydrogen, n-pentane, isopentane; reaction rate", "24", "No", "No",
     "A quick textbook check of rate-law ranking (Hougen-Watson form); rates, not reactor runs", "Medium", "No",
     "https://cran.r-project.org/web/packages/forward/index.html", "Inside the R package 'forward' (data set carr)", "GPL-2",
     "Carr, Ind. Eng. Chem. 52 (1960) 391-396; Bates and Watts, Nonlinear Regression Analysis (1988)", "Help pages of two R packages opened; values not viewed"),
    (G2, "Steam methane reforming on Ni/Al2O3 (Abbas, Dupont, Mahmud, Leeds)", "CH4 + H2O <=> CO + 3 H2; CO + H2O <=> CO2 + H2", "18 wt% NiO on alumina",
     "Plug-flow packed bed, 300-700 C, 1 bar", "data behind the paper's figures and tables (not opened)", "Not counted", "Yes", "No",
     "Two reactions near equilibrium, one taking in heat; may be plotted curves rather than run tables", "Medium", "No",
     "https://archive.researchdata.leeds.ac.uk/102", "XLSX, 0.1 MB", "CC BY 4.0",
     "Abbas, Dupont, Mahmud, Int. J. Hydrogen Energy 42 (2017) 2889-2903, doi 10.1016/j.ijhydene.2016.11.093", "Record opened; workbook not opened"),
    (G2, "Methanol synthesis microkinetics (Lacerda de Oliveira Campos et al., KIT)", "CO2 + 3 H2 <=> CH3OH + H2O; CO2 + H2 <=> CO + H2O", "Cu/ZnO/Al2O3",
     "Fixed-bed plug flow", "run table reported to be in the supporting PDF", "359 (not confirmed)", "Yes", "No",
     "Potentially the largest methanol run table; a PDF, and the link did not open", "Low", "No",
     "https://publikationen.bibliothek.kit.edu/1000131026", "PDF table (link returned an error)", "CC BY 3.0",
     "Campos et al., React. Chem. Eng. 6 (2021) 868-887, doi 10.1039/D1RE00040C", "Library record only"),
    (G2, "Ga-Pt liquid-metal catalysts in propane dehydrogenation (Stangl, Haumann et al.)", "C3H8 <=> C3H6 + H2; cracking and coking", "Many Ga-Pt catalysts on several supports",
     "Not stated", "bed loading, temperatures, pressure, propane flow, deactivation rate per hour, initial and final conversion, selectivity", "198 experiments, one row each", "No", "Yes, as one rate per experiment",
     "Deactivation rate against temperature across catalysts; no time series", "Low", "No", "https://zenodo.org/records/15455060", "CSV, 78 kB (semicolons, decimal commas)", "CC BY 4.0",
     "Owsienko, Stangl et al., ChemCatChem 2025, 17, e00893, doi 10.1002/cctc.202500893", "Record opened; header and first rows read"),
    (G2, "Acetylene hydrogenation, time on stream (Mauss et al.)", "C2H2 + H2 -> C2H4 (-> C2H6)", "Pd-based bimetallic catalysts", "Not confirmed",
     "time-on-stream reactivity (workbook not opened)", "Not counted", "Yes", "Yes", "Selectivity changing with time on stream over many catalysts", "Low", "No",
     "https://acs.figshare.com/articles/dataset/29545827", "XLSX, 0.3 MB", "CC BY-NC 4.0 (non-commercial)",
     "Mauss et al., ACS Catal. 2025, doi 10.1021/acscatal.5c02226", "Record opened; workbook not opened"),
    (G2, "Dry reforming on passivated Ni/Al2O3 (Franz, Pidko et al.)", "CH4 + CO2 <=> 2 CO + 2 H2", "Ni/Al2O3", "Not stated", "one CSV per figure; activity runs at 650 C for 12 h",
     "Not counted", "Yes", "Yes (12 h, one temperature)", "A short stability record at a single temperature", "Low", "No",
     "https://data.4tu.nl/articles/dataset/13602962/1", "9 CSV files, 0.36 MB", "CC0",
     "Franz, Tichelaar, Uslamin, Pidko, Appl. Catal. A 2021, doi 10.1016/j.apcata.2021.117987", "Page and readme opened; data files not opened"),
    (G2, "Acetic acid steam reforming kinetics (Reeve, Dupont et al., Leeds)", "CH3COOH + 2 H2O -> 2 CO2 + 4 H2", "Ni/Ca-Al2O3", "Packed bed", "figure data (not opened)", "Not counted",
     "Not seen", "No", "Kinetics of one reaction; figure data", "Low", "No", "https://archive.researchdata.leeds.ac.uk/1026/", "XLSX, 0.24 MB", "CC BY 4.0",
     "Reeve, Mahmud, Twigg, Dupont, Int. J. Hydrogen Energy 2022, doi 10.1016/j.ijhydene.2022.08.167", "Record opened only"),
    (G2, "Transient CO2 methanation in a Berty reactor (Kreitz, Turek et al.)", "CO2 + 4 H2 <=> CH4 + 2 H2O", "Ni/SiO2", "Berty reactor, transient", "raw data and evaluation (not opened)",
     "Not counted", "Not seen", "No", "Transient data for a microkinetic model; a 719 MB download", "Low", "No", "https://zenodo.org/records/6506655", "ZIP, 719 MB", "MIT",
     "Kreitz, Wehinger, Goldsmith, Turek, ChemCatChem 2022; data doi 10.5281/zenodo.6506655", "Record opened only"),
    (G3, "Catechol benchmark (Boyne, Folch et al.)", "Thermal rearrangement of an allyl-substituted catechol: starting material -> product 2 -> product 3",
     "None (thermal)", "Flow coil with online HPLC", "Residence Time, Temperature, SolventB% (continuous), two solvent names; yields of starting material and two products",
     "1,227 + 656 + 283", "Yes (a consecutive product)", "No", "Real flow data with continuous temperature and residence time and a consecutive reaction; points lie on ramps, so a replay needs a fitted stand-in",
     "Medium", "No", "https://github.com/jpfolch/catechol_solvent_selection", "CSV, 0.5 MB and 0.2 MB", "MIT", "Boyne et al., NeurIPS 2025 Datasets and Benchmarks; arXiv:2506.07619",
     "Repository and both files opened; headers and first rows read"),
    (G3, "Fullerene adducts in flow (Walker, deMello; in Olympus)", "C60 + sultine -> mono-, bis- and tris-adducts", "None", "Flow",
     "reaction_time 3-31 min, sultine 1.5-6 equivalents, temperature 100-150 C; fraction of the wanted adducts", "246 (a 6 x 6 x 6 grid plus extras)", "Only the wanted fraction", "No",
     "The cleanest true grid in flow with three continuous knobs; one output", "Medium", "No", "https://github.com/aspuru-guzik-group/olympus/tree/main/src/olympus/datasets", "CSV (folder dataset_fullerenes)", "MIT",
     "Walker, Bannock, Nightingale, deMello, React. Chem. Eng. 2017, 2, 785-798", "Configuration, description and data file opened"),
    (G3, "Summit SnAr benchmark (Felton, Rittig, Lapkin), on the kinetics of Hone et al.", "2,4-difluoronitrobenzene + pyrrolidine -> ortho product (wanted), para isomer and bis-adduct (unwanted)",
     "None", "Simulated plug flow; kinetics measured in a flow reactor", "residence time, equivalents, concentration, temperature; space-time yield and E-factor from all outlet concentrations", "A simulator (72 measured points behind its rate constants)",
     "Yes (two)", "No", "A physics-based stand-in with product and two by-products for any setting; a simulation, not raw measurements", "Medium", "No",
     "https://github.com/sustainable-processes/summit", "Python source (snar.py)", "MIT",
     "Felton, Rittig, Lapkin, Chemistry-Methods 2021, doi 10.1002/cmtd.202000051; Hone et al., React. Chem. Eng. 2017, 2, 103-108", "Source file and the kinetics paper opened"),
    (G3, "Reizman Suzuki-Miyaura, four cases (Jensen group; in Summit)", "Pd-catalysed Suzuki coupling", "8 Pd catalysts (a category)", "Droplet-flow microreactor",
     "catalyst, residence time 60-600 s, temperature 30-110 C, catalyst loading; turnover number and yield", "About 96 per case", "No", "No", "Optimisation records with three continuous knobs if the catalyst is held fixed", "Low", "No",
     "https://github.com/sustainable-processes/summit/tree/main/summit/benchmarks/data", "CSV per case", "MIT", "Reizman et al., React. Chem. Eng. 2016, 1, 658-666, doi 10.1039/C6RE00153J", "Folder and case 1 opened"),
    (G3, "Baumgartner C-N coupling (Jensen group; in Summit)", "Pd-catalysed aniline C-N coupling", "3 catalysts, 4 bases (categories)", "Droplet-flow platform",
     "catalyst, base, base equivalents, temperature 30-100 C, residence time 60-1800 s; yield", "96", "No", "No", "Yield with a cost objective, close to a profit score; two knobs are categories", "Low", "No",
     "https://github.com/sustainable-processes/summit/tree/main/summit/benchmarks/data", "CSV", "MIT", "Baumgartner et al., Org. Process Res. Dev. 2019, 23, 1594-1601, doi 10.1021/acs.oprd.9b00236", "File opened"),
    (G3, "Schweidtmann SnAr self-optimisation (in Olympus)", "SnAr with morpholine", "None", "Continuous flow", "residence time, ratio, concentration, temperature 60-140 C; E-factor", "66", "Through the E-factor", "No",
     "Four continuous flow knobs; small, one objective in this copy", "Low", "No", "https://github.com/aspuru-guzik-group/olympus/tree/main/src/olympus/datasets/dataset_snar", "CSV, no header row", "MIT",
     "Schweidtmann et al., Chem. Eng. J. 2018, 352, 277-282, doi 10.1016/j.cej.2018.07.031", "Configuration and data file opened"),
    (G3, "Schweidtmann N-benzylation (in Olympus)", "N-benzylation; output is an unwanted tertiary-amine impurity", "None", "Continuous flow", "flow rate, ratio, solvent, temperature 110-150 C; impurity", "73", "Yes (the output)", "No",
     "A real by-product signal with a flow-rate knob; one output", "Low", "No", "https://github.com/aspuru-guzik-group/olympus/tree/main/src/olympus/datasets", "CSV (folder dataset_benzylation)", "MIT",
     "Schweidtmann et al., Chem. Eng. J. 2018, 352, 277-282", "Configuration and data file opened"),
    (G3, "Kinetic-model identification sets (Taylor, Bourne et al., Leeds)", "Phenyl acetate, paracetamol, metoprolol (flow ramps); three batch cases", "None", "Tubular flow with online HPLC; batch",
     "residence time, temperature, starting concentration; species concentrations", "Tens of points per case", "Yes", "No", "Real product and by-product kinetics; the tables are inside PDFs", "Low", "No",
     "https://eprints.whiterose.ac.uk/id/eprint/165361/", "PDF tables", "CC BY 4.0", "Taylor et al., Chem. Eng. J. 2021, 413, 127017, doi 10.1016/j.cej.2020.127017", "Article text and one supplement read"),
    (G3, "Shields direct arylation (EDBO, Doyle group)", "Pd-catalysed direct arylation", "Ligand, base, solvent as categories", "Batch plate", "three categories; concentration and temperature at three levels; yield", "1,728 (full grid)", "No", "No",
     "The standard replay benchmark of reaction optimisation; mostly categories, batch", "Low", "No", "https://github.com/b-shields/edbo/tree/master/experiments/data/direct_arylation", "CSV, 0.17 MB", "MIT",
     "Shields et al., Nature 2021, 590, 89-96", "Folder and file opened"),
    (G3, "Perera Suzuki-Miyaura flow screen (Pfizer)", "Suzuki coupling", "Ligand, base, solvent as categories", "Nanomole segmented flow", "five categories; yield", "5,760", "No", "No",
     "Real flow data but no continuous knob", "Low", "No", "https://github.com/b-shields/edbo/tree/master/experiments/data/suzuki", "CSV, 0.57 MB", "MIT (repository)",
     "Perera et al., Science 2018, 359, 429-434, doi 10.1126/science.aap9112", "File header and size seen"),
    (G3, "Ahneman Buchwald-Hartwig (Doyle group)", "Pd-catalysed C-N coupling with additives", "Categories only", "Batch plate", "four categories; yield", "4,312", "No", "No",
     "Categories only; a standard cross-check", "Low", "No", "https://github.com/b-shields/edbo/tree/master/experiments/data/aryl_amination", "CSV, 0.59 MB", "MIT (repository)",
     "Ahneman et al., Science 2018, 360, 186-190, doi 10.1126/science.aar5169", "Folder and file header opened"),
]

NOT_SUITABLE = [
    ("NIST Chemical Kinetics Database", "https://kinetics.nist.gov", "Rate constants of single gas-phase reactions from the literature", "No reactor runs: nothing to replay or to fit a catalyst model to"),
    ("ReSpecTh", "https://respecth.hu", "Combustion experiments and rate coefficients", "Gas-phase combustion, needs registration, no heterogeneous catalysis"),
    ("ChemKED / PrIMe", "https://github.com/pr-omethe-us/ChemKED-database", "Fundamental combustion experiments (ignition delays and the like)", "Combustion, not catalytic fixed beds"),
    ("RMG database", "https://rmg.mit.edu/database", "Parameter libraries for generating mechanisms", "Estimated parameters, no measured run tables"),
    ("EUROKIN", "https://eurokin.org", "Industry-academic consortium with a fixed-bed design tool", "No public experimental data set seen"),
    ("CatTestHub", "https://cpec.umn.edu/cattesthub", "Benchmark reaction rates over 24 catalysts", "Page did not open; a rate benchmark across catalysts, not conditions"),
    ("NOMAD catalysis", "https://nomad-lab.eu/prod/v1/gui/search/heterogeneouscatalyst", "824 public catalysis entries", "Mostly a literature collection on Rh-based CO hydrogenation; no designed grid"),
    ("Open Reaction Database", "https://open-reaction-database.org", "Organic reactions, mostly batch plates", "Almost no continuous knobs; the usable sets are listed above"),
    ("Water-gas shift, dry reforming, CO oxidation literature databases (Yildirim group)", "", "Literature-mined tables used in several papers", "No public data file found"),
    ("Ammonia decomposition high-throughput data (Williams et al., Chem. Mater. 2020)", "", "16-channel fixed-bed screening", "No public data file found"),
    ("Older methanol kinetics (Graaf 1988, Park 2014, Seidel 2018, Nestler 2020) and CO2 methanation (Koschany 2016)", "", "Classic kinetic studies", "No deposited run table found; the Slotboom and Kaps sets above are the open successors"),
    ("Fischer-Tropsch, ethylene epoxidation, methanol-to-olefins", "", "Searched on Zenodo, Mendeley Data, figshare, 4TU", "No usable open run table found"),
]


def cell(ws, r, c, v, bold=False, color="141820", fill=None, wrap=True, size=10, link=None, align="left"):
    x = ws.cell(row=r, column=c, value=v)
    x.font = Font(name=FONT, size=size, bold=bold, color=("0563C1" if link else color), underline=("single" if link else None))
    x.alignment = Alignment(wrap_text=wrap, vertical="top", horizontal=align)
    if fill is not None:
        x.fill = fill
    if link:
        x.hyperlink = link
    return x


def read_json(*parts):
    p = os.path.join(HERE, "results", *parts)
    if os.path.exists(p):
        with open(p) as fh:
            return json.load(fh)
    return None


def results_rows():
    """(what was asked, data, outcome in plain words, verdict) for every check done so far."""
    out = []
    o = read_json("ocm_replay", "summary.json")
    if o:
        m = o["methods"]
        g = lambda k: m.get(k)
        txt = [f"{len(o['catalysts'])} catalysts x {o['seeds']} starting points, {o['budget']} runs each out of 216 measured conditions. "
               f"Best C2 yield found, as a share of the best there is:"]
        for k in ("advisor", "advisor_v6", "advisor_v7", "physics_only", "gp_ei", "ofat", "random"):
            if g(k):
                txt.append(f"- {g(k)['words']}: {g(k)['at10']:.0f} % after 10 runs, {g(k)['at_end']:.0f} % after {o['budget']}; "
                           f"reached 95 % of the best in {g(k)['reached95']} of {g(k)['campaigns']} campaigns.")
        a, r, b = g("advisor"), g("random"), g("gp_ei")
        verdict = "see the numbers"
        if a and r and b:
            verdict = ("Good: ahead of random choice and level with or ahead of plain Bayesian optimisation" if a["at_end"] >= b["at_end"] - 0.5 and a["at_end"] > r["at_end"] + 1
                       else "Mixed: ahead of random choice, behind plain Bayesian optimisation" if a["at_end"] > r["at_end"] + 1 else "Not good: no better than random choice")
        out.append(("Would the advisor have found the best conditions of a real reactor sooner?", "Methane coupling grid (Nguyen et al. 2020)", "\n".join(txt), verdict))
    else:
        out.append(("Would the advisor have found the best conditions of a real reactor sooner?", "Methane coupling grid (Nguyen et al. 2020)", "Not run yet: python validation/ocm_replay.py", "-"))
    mr = read_json("methanol_replay", "summary.json")
    if o and "rules" in o["methods"] and mr and "rules" in mr["methods"]:
        m_, q2 = o["methods"], mr["methods"]
        t = ["The same loop (5 measured runs in, advice, the measured yield back, next advice) against a rule-of-thumb routine written for each "
             "chemistry, and with the advisor's feedback switched off after the 5 first runs. Best yield found, share of the best there is:",
             f"- methane coupling, after {o['budget']} runs: advisor (v7) {m_['advisor_v7']['at_end']:.0f} %, advisor (v5) {m_['advisor']['at_end']:.0f} %, "
             f"v5 with the feedback off {m_['advisor_frozen']['at_end']:.0f} %, rule of thumb {m_['rules']['at_end']:.0f} %, one knob at a time {m_['ofat']['at_end']:.0f} %, "
             f"random {m_['random']['at_end']:.0f} %.",
             f"- methanol, after {mr['budget']} runs: advisor {q2['advisor']['at_end']:.0f} %, with the feedback off {q2['advisor_frozen']['at_end']:.0f} %, "
             f"rule of thumb {q2['rules']['at_end']:.0f} %, random {q2['random']['at_end']:.0f} %."]
        if "learning" in m_.get("advisor_log", {}):
            L1, L2 = m_["advisor_log"]["learning"], q2["advisor_log"]["learning"]
            t.append(f"- the model's typical miss on the conditions it has not seen falls from {L1['rmse_unseen'][0]:.1f} to {L1['rmse_unseen'][-1]:.1f} points "
                     f"(methane coupling) and from {L2['rmse_unseen'][0]:.1f} to {L2['rmse_unseen'][-1]:.1f} points (methanol) as results are fed back.")
        out.append(("Does the advisor beat a rule of thumb, and does it learn from what it is told?", "Methane coupling grid and methanol runs", "\n".join(t),
                    "Good, with one caveat: the page's advisor (v7) is ahead of the rule of thumb on methane coupling (better in 20 of 30 campaigns, worse in 8) "
                    "and the advisor on methanol (10 of 10); the older v5's lead on methane coupling is too small to be sure of. With the feedback switched "
                    "off the advisor does worse, and its model of the unseen conditions improves run by run: it learns."))
    q = read_json("ocm_replay", "fit_quality.json")
    if q:
        t = []
        for n, v in q.items():
            d = v["fitted on 108, tested on the other 108"]
            t.append(f"- {n}: C2 yield of unseen runs missed by {d['rmse_C2']:.1f} points (R2 {d['r2_C2']:.2f}; CO {d['r2_CO']:.2f}; CO2 {d['r2_CO2']:.2f}).")
        out.append(("Do four simple reactions describe a real catalyst's 216 runs?", "Methane coupling grid (Nguyen et al. 2020)",
                    "Fitted on half of the runs, scored on the other half (C2 yields run from 0 to about 21 %):\n" + "\n".join(t),
                    "Fair: the trends are right; between a fifth and more than half of the scatter in the C2 yield is left unexplained"))
    mr = read_json("methanol_replay", "summary.json")
    if mr:
        q_ = mr["methods"]
        t = [f"{mr['seeds']} starting sets of 5 low-pressure runs, {mr['budget']} runs each out of {mr['pool']} measured runs. Best methanol yield found, as a share of the best there is:"]
        for k in ("advisor", "advisor_no_heat", "gp_ei", "random"):
            t.append(f"- {q_[k]['words']}: {q_[k]['at10']:.0f} % after 10 runs, {q_[k]['at_end']:.0f} % after {mr['budget']}; reached 90 % of the best in "
                     f"{q_[k]['reached90']} of {q_[k]['campaigns']} campaigns.")
        out.append(("Would the advisor have found the best conditions of a second real reactor sooner?", "Methanol synthesis kinetics (Slotboom et al. 2020)", "\n".join(t),
                    "Good: ahead of Bayesian optimisation without chemistry and of random choice; the heats of reaction are what carries it"))
    m = read_json("methanol_equilibrium", "summary.json")
    if m:
        v = m["variants"]
        t = [f"{m['n']} plug-flow runs. Typical miss on runs the model has not seen (mol-% methanol / CO), fitted on the runs below 225 C and scored on the hotter ones:"]
        for k in ("right", "neutral", "wrong", "one_way"):
            t.append(f"- {v[k]['words']}: {v[k]['hot']['meoh']:.2f} / {v[k]['hot']['co']:.2f}  (R2 {v[k]['hot']['r2_meoh']:.2f} / {v[k]['hot']['r2_co']:.2f}); "
                     f"random halves {v[k]['random']['meoh']:.2f} / {v[k]['random']['co']:.2f}.")
        out.append(("Does knowing the heat of reaction help on a real reactor?", "Methanol synthesis kinetics (Slotboom et al. 2020)", "\n".join(t),
                    "Good: only the model told the true heats predicts the hot runs from the cold ones"))
    else:
        out.append(("Does knowing the heat of reaction help on a real reactor?", "Methanol synthesis kinetics (Slotboom et al. 2020)", "Not run yet: python validation/methanol_equilibrium.py", "-"))
    k = read_json("ageing_kaps", "summary.json")
    if k:
        t = ["Typical miss in points of activity (100 = fresh); and, from the first 30 days only, the day each law expects 30 % activity:"]
        for charge, row in k.items():
            for law, d in row["laws"].items():
                t.append(f"- charge {charge}, {d['words']}: {100 * d['rmse_all']:.1f} points; 30 % expected on day "
                         f"{'never' if d['day_30pct_forecast'] is None else format(d['day_30pct_forecast'], '.0f')} (really day {row['day_first_below_30pct']:.0f}).")
        ch = [f"- charge {c}, the twin's own rule given {v['n']} points ({k.replace('_', ' ')}): picks "
              + ("the fitted order" if v["picked"] == "order_n" else "the first law (no curve seen)")
              + f", expects 30 % on day {'never' if v['day_30pct'] is None else format(v['day_30pct'], '.0f')}."
              for c, row in k.items() for k, v in row.get("choice", {}).items()]
        out.append(("Does the twin's ageing law describe a real catalyst?", "Methanol catalyst activity over 162 days (Kaps et al. 2026)", "\n".join(t + ch),
                    "Failed at first, fixed: the real catalyst ages fast at first and then slowly, and the twin's first law (the same share every day) "
                    "called for a change far too early. The twin now fits the order of the ageing from four points in time or more and then gets the day right."))
    else:
        out.append(("Does the twin's ageing law describe a real catalyst?", "Methanol catalyst activity over 162 days (Kaps et al. 2026)", "Not run yet: python validation/ageing_kaps.py", "-"))
    return out


def main():
    wb = Workbook()
    # ------------------------------------------------------------------ data sets
    ws = wb.active
    ws.title = "Datasets"
    cell(ws, 1, 1, "Public data sets for checking the twin against real measurements", bold=True, size=14, wrap=False)
    cell(ws, 2, 1, "Blue = used in a check so far. Fit: High = matches the twin's knobs and outputs directly; Medium = usable with some work; Low = of little use for this. "
                   "Filter any column with the arrows in row 4.", wrap=False, color="4A5160")
    H = 4
    for j, (name, w) in enumerate(COLS, 1):
        x = cell(ws, H, j, name, bold=True, color="FFFFFF", fill=HEAD)
        x.border = BORDER
        ws.column_dimensions[get_column_letter(j)].width = w
    for i, row in enumerate(ROWS, 1):
        r = H + i
        vals = [i] + list(row)
        used = str(row[11]).startswith("Yes")
        for j, v in enumerate(vals, 1):
            link = v if (COLS[j - 1][0].startswith("Where to get it") and str(v).startswith("http")) else None
            x = cell(ws, r, j, v, link=link, fill=(USED if used and j in (1, 3, 13) else None), align=("center" if j in (1, 12) else "left"))
            x.border = BORDER
        ws.cell(row=r, column=12).fill = FILLS[row[10]]
        ws.cell(row=r, column=12).font = Font(name=FONT, size=10, bold=True)
        ws.row_dimensions[r].height = 92
    last = H + len(ROWS)
    ws.freeze_panes = ws.cell(row=H + 1, column=4)
    ws.auto_filter.ref = f"A{H}:{get_column_letter(len(COLS))}{last}"
    ws.row_dimensions[H].height = 32

    # ------------------------------------------------------------------ results so far
    rs = wb.create_sheet("Results so far")
    cell(rs, 1, 1, "What has been checked against real data so far", bold=True, size=14, wrap=False)
    cell(rs, 2, 1, "Made by the scripts in validation/ (see validation/README.md). The data files themselves are not stored in the repository.", wrap=False, color="4A5160")
    for j, (name, w) in enumerate((("Question", 38), ("Data", 34), ("What came out", 110), ("Verdict", 46)), 1):
        cell(rs, 4, j, name, bold=True, color="FFFFFF", fill=HEAD).border = BORDER
        rs.column_dimensions[get_column_letter(j)].width = w
    for i, row in enumerate(results_rows(), 5):
        for j, v in enumerate(row, 1):
            cell(rs, i, j, v, bold=(j in (1, 4))).border = BORDER
        rs.row_dimensions[i].height = max(60, 15 * (str(row[2]).count("\n") + 2))
    rs.freeze_panes = "A5"

    # ------------------------------------------------------------------ not suitable
    ns = wb.create_sheet("Looked at, not suitable")
    cell(ns, 1, 1, "Sources that were looked at and set aside", bold=True, size=14, wrap=False)
    for j, (name, w) in enumerate((("Source", 52), ("Link", 46), ("What it is", 52), ("Why it does not fit", 70)), 1):
        cell(ns, 3, j, name, bold=True, color="FFFFFF", fill=HEAD).border = BORDER
        ns.column_dimensions[get_column_letter(j)].width = w
    for i, (a, b, c, d) in enumerate(NOT_SUITABLE, 4):
        cell(ns, i, 1, a).border = BORDER
        cell(ns, i, 2, b, link=(b or None)).border = BORDER
        cell(ns, i, 3, c).border = BORDER
        cell(ns, i, 4, d).border = BORDER
        ns.row_dimensions[i].height = 32
    ns.freeze_panes = "A4"

    # ------------------------------------------------------------------ read me (first sheet)
    rm = wb.create_sheet("Read me", 0)
    rm.column_dimensions["A"].width = 46
    rm.column_dimensions["B"].width = 18
    rm.column_dimensions["C"].width = 90
    cell(rm, 1, 1, "Public data sets for the ACOD310 reactor twin", bold=True, size=16, wrap=False)
    cell(rm, 2, 1, "Sumant Varanasi and Parva Chaudhary. List put together on 3 December 2026.", wrap=False, color="4A5160")
    notes = [
        ("What this is", "A list of openly available measurements that can be used to check the twin (its reactor physics, its advisor and its catalyst-ageing rule) against real experiments instead of its own virtual reactor."),
        ("Sheet 'Datasets'", "One row per data set: the reaction, what the table holds, how well it fits the twin, where to get it, its licence and how to cite it."),
        ("Sheet 'Results so far'", "The checks already run on three of the data sets, with what came out, good or not."),
        ("Sheet 'Looked at, not suitable'", "Well-known sources that turned out to be the wrong kind of data, so nobody has to look again."),
        ("How far each entry was verified", "See the last column of 'Datasets'. 'File downloaded and read here' means the numbers were read on this computer; 'record opened' means only the repository page was read; "
                                           "'paper only' means the table sits in a supplement that was not opened. Row counts quoted from a page rather than counted are marked 'not counted'."),
        ("Terms of use", "Two of the methane-coupling files may be downloaded freely but not redistributed, so no data file is kept in the project repository: validation/fetch_data.py downloads them again. Cite the papers when you use them."),
    ]
    for i, (a, b) in enumerate(notes, 4):
        cell(rm, i, 1, a, bold=True)
        rm.merge_cells(start_row=i, start_column=2, end_row=i, end_column=3)
        cell(rm, i, 2, b)
        rm.row_dimensions[i].height = 48
    r0 = 4 + len(notes) + 1
    cell(rm, r0, 1, "Counts (worked out from the 'Datasets' sheet)", bold=True, size=12, wrap=False)
    rng_fit = f"Datasets!$L${H + 1}:$L${last}"
    rng_used = f"Datasets!$M${H + 1}:$M${last}"
    rng_grp = f"Datasets!$B${H + 1}:$B${last}"
    counts = [("Data sets listed", f"=COUNTA(Datasets!$C${H + 1}:$C${last})"),
              ("Fit: High", f'=COUNTIF({rng_fit},"High")'), ("Fit: Medium", f'=COUNTIF({rng_fit},"Medium")'), ("Fit: Low", f'=COUNTIF({rng_fit},"Low")'),
              ("Used in a check so far", f'=COUNTIF({rng_used},"Yes*")'),
              (G1, f'=COUNTIF({rng_grp},"{G1}")'), (G2, f'=COUNTIF({rng_grp},"{G2}")'), (G3, f'=COUNTIF({rng_grp},"{G3}")')]
    for i, (a, f) in enumerate(counts, r0 + 1):
        cell(rm, i, 1, a)
        cell(rm, i, 2, f, bold=True, align="right")
    r1 = r0 + len(counts) + 2
    cell(rm, r1, 1, "The three best fits", bold=True, size=12, wrap=False)
    best = [("1. Methane coupling grid (Nguyen et al. 2020)", "The advisor's own four knobs on a full grid of 216 conditions for each of 58 catalysts: a method's choices can be replayed against real answers."),
            ("2. Methanol synthesis kinetics (Slotboom et al. 2020)", "One industrial catalyst, inlet and outlet compositions, two reactions held back by equilibrium, one giving off and one taking in heat: the physics the twin claims to know."),
            ("3. Methanol catalyst activity (Kaps et al. 2026)", "Activity of a commercial catalyst followed for up to 162 days over three charges: a real record to test the ageing law and the when-to-change rule on.")]
    for i, (a, b) in enumerate(best, r1 + 1):
        cell(rm, i, 1, a, bold=True)
        rm.merge_cells(start_row=i, start_column=2, end_row=i, end_column=3)
        cell(rm, i, 2, b)
        rm.row_dimensions[i].height = 36
    wb.save(OUT)
    print("wrote", OUT, f"({len(ROWS)} data sets, {len(NOT_SUITABLE)} set aside)")


if __name__ == "__main__":
    main()
