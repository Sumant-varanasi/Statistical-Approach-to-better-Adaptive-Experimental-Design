"""
Two slides for a meeting: methane coupling on the web page, with real literature runs.

    python presentation/make_ocm_slides.py        # -> presentation/ACOD310_ocm_on_the_page.pptx

Slide 1: the reaction as building blocks, as the page shows them.  Slide 2: the page run on the real
table, step by step (what goes in the reaction card, the catalyst section, the runs, the advice).
Built on the template of the mid-term deck.  The screenshots in presentation/ocm_fig/ were taken from
`python reactor_ui.py --rig ocm` after the steps of slide 2 (40 of the 196 runs imported).
"""
import os
import copy
from pptx import Presentation
from pptx.util import Emu, Pt, Inches
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "ocm_fig")
OUT = os.path.join(HERE, "ACOD310_ocm_on_the_page.pptx")
MAROON, INK, INK2, TINT, LINE = (RGBColor(0x8B, 0x23, 0x27), RGBColor(0x14, 0x18, 0x20), RGBColor(0x4A, 0x51, 0x60),
                                 RGBColor(0xF7, 0xEE, 0xEE), RGBColor(0xD7, 0xDB, 0xE3))


def text(slide, x, y, w, h, runs, size=14, color=INK, bold=False, align=None, space=4):
    """runs: a string, or a list of paragraphs; a paragraph is a string or a list of (text, bold) pieces."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    paras = [runs] if isinstance(runs, str) else runs
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space)
        if align:
            p.alignment = align
        for piece in ([(para, bold)] if isinstance(para, str) else para):
            r = p.add_run()
            r.text, r.font.size, r.font.bold, r.font.color.rgb = piece[0], Pt(size), piece[1], color
    return tb


def box(slide, x, y, w, h, fill=TINT, line=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.04
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb, s.line.width = line, Pt(0.75)
    s.shadow.inherit = False
    return s


def picture(slide, name, x, y, w=None, h=None):
    pic = slide.shapes.add_picture(os.path.join(FIG, name), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    pic.line.color.rgb, pic.line.width = LINE, Pt(0.75)
    return pic


def frame(prs, kicker, title, n):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    s.shapes.title.text = title
    for p in s.shapes.title.text_frame.paragraphs:
        for r in p.runs:
            r.font.size = Pt(26)
    text(s, 0.4, 0.5, 8, 0.3, kicker, size=11, color=MAROON, bold=True)
    ln = s.shapes.add_connector(1, Inches(0.4), Inches(7.12), Inches(12.9), Inches(7.12))
    ln.line.color.rgb, ln.line.width = LINE, Pt(0.75)
    text(s, 0.4, 7.15, 10, 0.3, "ACOD310  ·  methane coupling on the web page  ·  data: Mn-Na2WO4/SiO2 runs collected from the literature", size=9, color=INK2)
    text(s, 12.0, 7.15, 0.9, 0.3, f"{n} / 3", size=9, color=INK2, align=PP_ALIGN.RIGHT)
    return s


def main():
    prs = Presentation(os.path.join(HERE, "ACOD310_midterm_deck.pptx"))
    ids = prs.slides._sldIdLst
    for sld in list(ids):                                   # keep the template, drop its slides
        prs.part.drop_rel(sld.rId)
        ids.remove(sld)

    # ------------------------------------------------------------------ 1. the blocks
    s = frame(prs, "REAL DATA ON THE PAGE  I", "Methane coupling as building blocks, as the page shows it", 1)
    picture(s, "blocks_card.png", 0.4, 1.5, h=5.5)                              # 2170 x 2440 -> 4.89 in wide
    x = 5.6
    text(s, x, 1.5, 7.3, 0.3, "The names on the page", size=15, color=MAROON, bold=True)
    names = [("A", "CH4, methane (feed, MFC A)"), ("B", "O2, oxygen (feed, MFC B)"), ("X", "C2H6, ethane: intermediate the GC sees"),
             ("C", "C2H4, ethylene: the wanted product"), ("D", "CO2: unwanted"), ("E", "CO: unwanted"), ("I", "the inert (N2 / Ar / He)")]
    for i, (k, v) in enumerate(names):
        cx, cy = x + (i % 2) * 3.7, 1.9 + (i // 2) * 0.36
        b = box(s, cx, cy, 0.34, 0.28, fill=MAROON)
        b.text_frame.text = k
        pp = b.text_frame.paragraphs[0]
        pp.alignment = PP_ALIGN.CENTER
        pp.runs[0].font.size, pp.runs[0].font.bold, pp.runs[0].font.color.rgb = Pt(11), True, RGBColor(255, 255, 255)
        b.text_frame.margin_top = b.text_frame.margin_bottom = b.text_frame.margin_left = b.text_frame.margin_right = 0
        text(s, cx + 0.45, cy + 0.02, 3.2, 0.3, v, size=12)

    text(s, x, 3.5, 7.3, 0.3, "The four blocks to click (card \"Your reaction\", \"Start with no blocks\")", size=15, color=MAROON, bold=True)
    rows = [("1", "2 A → X", "Double", "gives an intermediate, \"the GC sees it\" ticked", "2 CH4 + ½ O2 → C2H6 + H2O"),
            ("2", "X → C", "Change", "gives the wanted product", "C2H6 → C2H4 + H2"),
            ("3", "A + B → D", "Join", "gives an unwanted product", "CH4 burnt to CO2"),
            ("4", "A + B → E", "Join", "gives an unwanted product", "CH4 burnt to CO")]
    for i, (n, eq, shape, sw, chem) in enumerate(rows):
        y = 3.92 + i * 0.5
        box(s, x, y, 7.3, 0.44, fill=TINT)
        text(s, x + 0.12, y + 0.1, 1.5, 0.3, [[(f"{n}   {eq}", True)]], size=13)
        text(s, x + 1.75, y + 0.04, 2.9, 0.4, [[(shape + ": ", True), (sw, False)]], size=10.5, color=INK2, space=0)
        text(s, x + 4.75, y + 0.1, 2.5, 0.3, chem, size=11.5)
    text(s, x, 6.0, 7.3, 1.0,
         [[("Then press ", False), ("Use this reaction for the campaign", True), (". The page checks the mass balance itself (green line).", False)],
          [("What the blocks leave out: ", True), ("water and hydrogen are not tracked (a dry GC), so block 1 has no oxygen in it, and the heats shown "
           "are the page's placeholders. CO is not in the textbook scheme but the table measures it, so it gets a block.", False)]],
         size=11, color=INK2)

    # ------------------------------------------------------------------ 2. the steps
    s = frame(prs, "REAL DATA ON THE PAGE  II", "Running the page on the real table, step by step", 2)
    steps = [
        ("Start the page for this rig",
         "python reactor_ui.py --rig ocm. The normal page takes 177-577 °C; this one takes 677-927 °C and this rig's flows."),
        ("Your reaction",
         "The four blocks of the last slide, then \"Use this reaction for the campaign\"."),
        ("Campaign, left: the catalyst and the settings",
         "Mass in grams (the table gives mg: 37.5 mg is 0.0375). BET area: not in the table, the page's 100 m²/g is kept. "
         "Safety ranges: tick pressure fixed at 1 bar. Economics: set the costs of feed, inert, compression and catalyst to 0, "
         "so the score is ethylene made, less a charge for by-products. \"Apply settings\"."),
        ("Your runs: Import CSV",
         "python validation/ocm_page_csv.py turns the table into the page's columns: CH4 = total × share × ratio / (ratio + 1), "
         "O2 = total × share / (ratio + 1), inert = the rest, °C = K − 273, and the GC reading from the conversions and selectivities. "
         "Every row is its own bed (\"fresh bed\"): the runs come from different papers."),
        ("Get advice",
         "About a minute for 40 runs. Here: methane 31.8, oxygen 2.7, inert 22.5 mL/min at 747 °C, with the reason "
         "and what the model expects. Below it: the fitted activation energies and how well the model matches the GC."),
        ("Catalyst health",
         "Says \"no ageing seen\", and that is all it can say: this table has no time on stream. On your own rig, repeat the first run "
         "every few runs (\"Enter a check run\") and press \"I changed the catalyst\" after a reload."),
    ]
    y = 1.5
    heights = [0.62, 0.5, 1.22, 1.22, 0.86, 0.86]
    for i, ((head, body), h) in enumerate(zip(steps, heights)):
        b = box(s, 0.4, y + 0.02, 0.36, 0.36, fill=MAROON)
        b.text_frame.text = str(i + 1)
        pp = b.text_frame.paragraphs[0]
        pp.alignment = PP_ALIGN.CENTER
        pp.runs[0].font.size, pp.runs[0].font.bold, pp.runs[0].font.color.rgb = Pt(12), True, RGBColor(255, 255, 255)
        b.text_frame.margin_top = b.text_frame.margin_bottom = b.text_frame.margin_left = b.text_frame.margin_right = 0
        text(s, 0.9, y, 6.2, h, [[(head, True)], body], size=10.5, space=1)
        y += h + 0.06
    picture(s, "runs_card.png", 7.4, 1.5, w=5.5)                                 # 2170 x 1230 -> 3.12 in high
    text(s, 7.4, 4.66, 5.5, 0.25, "Step 4: the imported runs", size=9.5, color=INK2)
    picture(s, "advice_card.png", 7.4, 4.92, h=2.1)                              # 2170 x 1500 -> 3.04 in wide
    text(s, 10.6, 4.95, 2.3, 2.1,
         [[("Step 5: the advice", True)],
          "Honest limits: the runs are from many papers and reactors, the coupling step is fitted loosely "
          "(block 1 has no oxygen), and the score uses a placeholder price. It shows the page working on real "
          "numbers, not a validated optimum."], size=9.5, color=INK2)
    # ------------------------------------------------------------------ 3. what a bigger network costs
    s = frame(prs, "ANALYSIS AND NEXT STEPS", "A bigger reaction network: time is the limit, not noise", 3)
    picture(s, "scaling.png", 0.4, 1.55, w=6.6)
    text(s, 0.4, 4.15, 6.6, 1.2,
         ["A chain such as CO2 to C1, C2, C3 ...: every carbon number adds one species and one reaction. Rates fitted to 15 noisy "
          "runs of the virtual reactor, 200 unseen settings predicted, 6 repeats per size (scaling_study.py). Placeholder kinetics: "
          "the trend is the result, not the values."], size=11, color=INK2)
    rows = [("Time", "One fit: 4 s with 1 reaction, 3.5 min with 16 (58 times; it grows with the square of the number of reactions). "
                     "One solve of the bed for 256 settings: 0.12 s to 1.0 s. Every advice needs several fits and thousands of solves."),
            ("Noise", "Predictions of the products the GC can see stay within 1 % (0.2 % to 0.6 %). The fitted activation energies drift "
                      "from 0.1 to 3 kJ/mol off."),
            ("What is lost", "With 16 reactions, 3 in 4 product readings are below what the GC can detect, so the late steps "
                             "cannot be learned from the runs.")]
    y = 1.55
    for head, body in rows:
        box(s, 7.3, y, 5.6, 1.12)
        text(s, 7.45, y + 0.08, 5.3, 1.0, [[(head, True)], body], size=11, space=1)
        y += 1.2
    box(s, 0.4, 5.3, 12.5, 1.65, fill=RGBColor(255, 255, 255), line=MAROON)
    text(s, 0.55, 5.38, 12.2, 1.5,
         [[("Next step: a neural network in place of the slow equations", True)],
          "1. For one catalyst, train a network on the twin's own solutions of the bed (settings in, outlet composition out): the surrogate answers at once.",
          "2. A new material with the same reactions: keep that network, and retrain it on the few runs of the new material, so only the difference is learned.",
          "3. Test case: CO2 to C1, C2, C3 ... products, where the number of reactions grows with every carbon number. Not built yet: this is the plan."],
         size=11.5, space=2)
    prs.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
