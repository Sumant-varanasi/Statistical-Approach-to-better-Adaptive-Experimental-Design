/* Reactor Advisor — page logic.  Talks to reactor_ui.py over JSON; draws the charts as inline SVG. */
"use strict";

const $ = (id) => document.getElementById(id);
let S = null;          // campaign state from /api/state
let A = null;          // last analysis
let editIndex = null;  // run being edited, or null for "add"
let lsRef = "next";
let setupDirty = false;          // typed in the campaign rail but not applied yet
let renderedSettings = null, renderedSpecies = null;

// ------------------------------------------------------------------ helpers
// The id of this tab's campaign.  Only the public demo (reactor_ui.py --hosted) uses it, to keep every
// visitor's runs apart; on your own machine the server ignores it.  Kept for the tab's lifetime, so a reload
// keeps the campaign; a header rather than a cookie, because the demo may run inside another site's frame.
const SID = (() => {
  const fresh = () => (window.crypto && crypto.randomUUID ? crypto.randomUUID() : Math.random().toString(36).slice(2) + Date.now().toString(36)).replace(/[^A-Za-z0-9_-]/g, "");
  try {
    let s = sessionStorage.getItem("acod_sid");
    if (!s || !/^[A-Za-z0-9_-]{8,64}$/.test(s)) { s = fresh(); sessionStorage.setItem("acod_sid", s); }
    return s;
  } catch (e) { return fresh(); }
})();
async function api(path, body) {
  const headers = { "X-Session": SID };
  const opts = body === undefined ? { headers } : { method: "POST", headers: { ...headers, "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(path, opts);
  const j = await r.json().catch(() => ({ error: "the server did not answer" }));
  if (!r.ok || j.error) throw new Error(j.error || `request failed (${r.status})`);
  return j;
}
function fmt(v, d = 1) { return v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(d); }
function money(v) { return v === null || v === undefined ? "–" : Number(v).toLocaleString(undefined, { maximumFractionDigits: 0 }); }
function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v; else if (k === "html") e.innerHTML = v; else if (k.startsWith("on")) e.addEventListener(k.slice(2), v); else e.setAttribute(k, v);
  }
  for (const k of kids) if (k !== null && k !== undefined) e.append(k);
  return e;
}
function setMsg(id, text, kind) { const m = $(id); m.textContent = text || ""; m.className = "msg" + (kind ? " " + kind : ""); }
function busy(on, text) {
  $("overlay").hidden = !on; $("overlay").setAttribute("aria-hidden", on ? "false" : "true");
  if (text) $("overlay-text").textContent = text;
  document.querySelectorAll("button.btn, .btn.file input").forEach((b) => { b.disabled = on; });   // no double submits
  if (!on && S) renderAdvice();                                                                     // restore the real enabled state
}
function closeForm() { $("run-form").hidden = true; editIndex = null; }
const knobLabel = (i) => S.meta.names[i];
const knobUnit = (i) => S.meta.units[i];
const knobDec = (i) => S.meta.dec[i];

// ------------------------------------------------------------------ theme
(function theme() {
  const root = document.documentElement;
  let saved = null;
  try { saved = localStorage.getItem("ra-theme"); } catch (e) {}
  if (saved) root.dataset.theme = saved;
  $("theme").addEventListener("click", () => {
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("ra-theme", root.dataset.theme); } catch (e) {}
  });
})();

// ------------------------------------------------------------------ setup rail
function renderSetup() {
  const st = S.settings, m = S.meta;
  $("s-wcat").value = st.wcat; $("s-aspec").value = st.a_spec;
  ["P", "VA", "VB", "VI", "T"].forEach((k, i) => { $("s-step-" + k).value = st.max_step[i]; });
  $("s-cost").value = st.trial_cost ?? ""; $("s-hours").value = st.hours; $("s-seed").value = st.seed;
  $("s-spec-SC").value = st.spec.S_C ?? ""; $("s-spec-dT").value = st.spec.dT_ad ?? ""; $("s-remaining").value = st.remaining;
  $("s-deact").value = st.deactivation ?? 0;
  $("s-deact-order").value = String(Math.round(st.deact_order ?? 1));
  $("s-version").value = st.version || "v7";

  const L = $("limits");
  L.innerHTML = "";
  L.append(el("span", { class: "lh" }, "knob"), el("span", { class: "lh" }, "min"), el("span", { class: "lh" }, "max"));
  for (let i = 0; i < 5; i++) {
    const fx = st.fixed[String(i)];
    L.append(el("span", {}, `${knobLabel(i)} (${knobUnit(i)})`),
      el("input", { type: "number", id: "s-lo-" + i, step: "any", value: st.lo[i], "aria-label": `${knobLabel(i)} minimum` }),
      el("input", { type: "number", id: "s-hi-" + i, step: "any", value: st.hi[i], "aria-label": `${knobLabel(i)} maximum` }),
      el("label", { class: "fx" }, el("input", { type: "checkbox", id: "s-fx-" + i, "aria-label": `keep ${knobLabel(i)} fixed`, ...(fx !== undefined ? { checked: "" } : {}) }),
        "fixed at", el("input", { type: "number", id: "s-fxv-" + i, step: "any", value: fx !== undefined ? fx : "", placeholder: knobUnit(i), "aria-label": `${knobLabel(i)} fixed value` })));
  }
  const P = $("prices");
  P.innerHTML = "";
  for (const [k, lab] of Object.entries(m.price_labels)) {
    P.append(el("label", {}, lab, el("input", { type: "number", id: "s-price-" + k, step: "any", value: st.prices[k] })));
  }
}

async function applySettings() {
  const body = {
    wcat: +$("s-wcat").value, a_spec: +$("s-aspec").value,
    max_step: ["P", "VA", "VB", "VI", "T"].map((k) => +$("s-step-" + k).value),
    lo: [0, 1, 2, 3, 4].map((i) => +$("s-lo-" + i).value), hi: [0, 1, 2, 3, 4].map((i) => +$("s-hi-" + i).value),
    fixed: {}, prices: {}, trial_cost: $("s-cost").value === "" ? null : +$("s-cost").value, hours: +$("s-hours").value, seed: +$("s-seed").value,
    spec: { S_C: $("s-spec-SC").value === "" ? null : +$("s-spec-SC").value, dT_ad: $("s-spec-dT").value === "" ? null : +$("s-spec-dT").value },
    remaining: +$("s-remaining").value, deactivation: +($("s-deact").value || 0), deact_order: +($("s-deact-order").value || 1), version: $("s-version").value,
  };
  for (let i = 0; i < 5; i++) if ($("s-fx-" + i).checked) {
    if ($("s-fxv-" + i).value === "") { setMsg("setup-msg", `give a value for the fixed ${knobLabel(i).toLowerCase()}`, "err"); return false; }
    body.fixed[i] = +$("s-fxv-" + i).value;
  }
  for (const k of Object.keys(S.meta.price_labels)) body.prices[k] = +$("s-price-" + k).value;
  try {
    S = await api("/api/settings", body); A = null; setupDirty = false;
    renderAll(); setMsg("setup-msg", "Settings applied.", "ok");
    return true;
  } catch (e) { setMsg("setup-msg", e.message, "err"); return false; }
}
$("setup").addEventListener("submit", (ev) => { ev.preventDefault(); applySettings(); });
$("setup").addEventListener("input", () => { setupDirty = true; setMsg("setup-msg", "Changed, not applied yet.", "dirty"); });
document.querySelectorAll(".help").forEach((b) => b.addEventListener("click", () => { const t = $("help-" + b.dataset.help); t.hidden = !t.hidden; }));

// ------------------------------------------------------------------ runs table + form
function runInputs() {
  const ri = $("run-inputs"); ri.innerHTML = "";
  for (let i = 0; i < 5; i++) {
    ri.append(el("label", {}, `${knobLabel(i)} `, el("span", { class: "unit" }, knobUnit(i)),
      el("input", { type: "number", id: "r-" + S.meta.knobs[i], step: "any", required: "", min: S.meta.box_lo[i], max: S.meta.box_hi[i], "aria-label": `${knobLabel(i)} of this run` })));
  }
  ri.append(el("label", {}, "Catalyst ", el("span", { class: "unit" }, "g"), el("input", { type: "number", id: "r-W", step: "any", required: "", min: "0.001", "aria-label": "catalyst mass of this run" })));
  ri.append(el("label", {}, "Run lasted ", el("span", { class: "unit" }, "h"), el("input", { type: "number", id: "r-hours", step: "any", required: "", min: "0.1", "aria-label": "duration of this run in hours" })));
  const gi = $("gc-inputs"); gi.innerHTML = "";
  for (const sp of S.meta.species) {
    gi.append(el("label", {}, sp === "I" ? "I (inert)" : sp, el("span", { class: "unit" }, "% or fraction"),
      el("input", { type: "number", id: "r-gc-" + sp, step: "any", min: "0", required: "", "aria-label": `GC reading for ${sp}` })));
  }
}
function openForm(run) {
  editIndex = run ? run.i : null;
  $("run-form-title").textContent = run ? `Edit run ${run.i + 1}` : "Add a run";
  const last = S.runs[S.runs.length - 1];
  const src = run || last || null;
  for (let i = 0; i < 5; i++) $("r-" + S.meta.knobs[i]).value = src ? src[S.meta.knobs[i]] : "";
  $("r-W").value = run ? run.W : (last ? last.W : S.settings.wcat);
  $("r-hours").value = run ? run.hours : (last ? last.hours : S.meta.hours_per_run);
  S.meta.species.forEach((sp, k) => { $("r-gc-" + sp).value = run ? (run.gc[k] * 100).toFixed(3) : ""; });
  setMsg("run-msg", "");
  $("run-form").hidden = false;
  $("r-P").focus();
}
$("btn-add").addEventListener("click", () => openForm(null));
$("run-cancel").addEventListener("click", () => { $("run-form").hidden = true; editIndex = null; });
$("run-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const body = { gc: S.meta.species.map((sp) => +$("r-gc-" + sp).value), W: +$("r-W").value, hours: +$("r-hours").value, source: "manual" };
  for (let i = 0; i < 5; i++) body[S.meta.knobs[i]] = +$("r-" + S.meta.knobs[i]).value;
  try {
    const wasEdit = editIndex !== null;
    if (!wasEdit) S = await api("/api/runs/add", body);
    else S = await api("/api/runs/update", { ...body, i: editIndex });
    A = null; closeForm(); renderAll();
    setMsg("runs-msg", wasEdit ? "Run updated." : "Run saved.", "ok");
  } catch (e) { setMsg("run-msg", e.message, "err"); }
});
$("file").addEventListener("change", async (ev) => {
  const f = ev.target.files[0]; if (!f) return;
  try {
    const text = await f.text();
    const replace = S.runs.length === 0 || confirm("Replace the runs in the table with the file? (Cancel = add the file's runs after the existing ones)");
    S = await api("/api/runs/import", { text, replace }); A = null; closeForm(); renderAll();
    setMsg("runs-msg", `Imported ${S.n} run(s) from ${f.name}.`, "ok");
  } catch (e) { setMsg("runs-msg", e.message, "err"); }
  ev.target.value = "";
});
async function loadExample() {
  try {
    busy(true, "Running the 5 screening runs on the virtual reactor…");
    S = await api("/api/example", { seed: +$("s-seed").value || 0 }); A = null; closeForm(); renderAll();
    setMsg("runs-msg", "Loaded the 5 screening runs an operator does first (temperature ladder, pressure up, more B).", "ok");
  } catch (e) { setMsg("runs-msg", e.message, "err"); } finally { busy(false); }
}
$("btn-example").addEventListener("click", loadExample);
$("btn-example-2").addEventListener("click", loadExample);
$("btn-clear").addEventListener("click", async () => {
  if (S.runs.length && !confirm("Remove all runs from the table?")) return;
  S = await api("/api/runs/clear", {}); A = null; closeForm(); renderAll(); setMsg("runs-msg", "");
});

function renderRuns() {
  const T = $("runs-table");
  const sp = S.meta.species;
  const head = T.querySelector("thead"); head.innerHTML = "";
  const tr1 = el("tr", {}, el("th", { class: "first", rowspan: 2 }, "Run"));
  for (let i = 0; i < 5; i++) tr1.append(el("th", { rowspan: 2 }, `${knobLabel(i)} (${knobUnit(i)})`));
  tr1.append(el("th", { rowspan: 2 }, "Cat. (g)"), el("th", { rowspan: 2 }, "Hours"), el("th", { class: "grp", colspan: sp.length }, "GC reading (%)"),
    el("th", { class: "grp", rowspan: 2 }, "Conv."), el("th", { rowspan: 2 }, "Select."), el("th", { rowspan: 2, title: "adiabatic temperature rise implied by the GC reading" }, "ΔT ad (K)"),
    el("th", { rowspan: 2 }, "Profit /h"), el("th", { rowspan: 2 }, "Model /h"), el("th", { rowspan: 2 }, ""));
  const tr2 = el("tr", {}); for (const s of sp) tr2.append(el("th", {}, s));
  head.append(tr1, tr2);
  const body = T.querySelector("tbody"); body.innerHTML = "";
  const checkOf = {}; S.catalyst.pairs.forEach((q) => { checkOf[q.repeat] = q.first; });
  S.runs.forEach((r, idx) => {
    const tr = el("tr", { class: (idx === S.best_idx ? "best " : "") + (idx === S.runs.length - 1 ? "last" : "") + (r.fresh ? " newbed" : "") });
    tr.append(el("td", { class: "first num" }, `${r.i + 1} `, el("span", { class: "src", title: r.source === "virtual" ? "measured on the virtual reactor" : "entered by you" }, r.source === "virtual" ? "sim" : ""),
      r.fresh ? el("span", { class: "src mark bed", title: "first run on a fresh bed of catalyst: the hours on stream start again here" }, "fresh bed") : null,
      checkOf[r.i + 1] ? el("span", { class: "src mark", title: `a check run: the settings of run ${checkOf[r.i + 1]} again` }, `check of ${checkOf[r.i + 1]}`) : null));
    for (let i = 0; i < 5; i++) tr.append(el("td", { class: "num" }, fmt(r[S.meta.knobs[i]], knobDec(i))));
    tr.append(el("td", { class: "num" }, fmt(r.W, 2)), el("td", { class: "num" }, fmt(r.hours, 0)));
    r.gc.forEach((g) => tr.append(el("td", { class: "gc" }, fmt(100 * g, 1))));
    tr.append(el("td", { class: "num" }, fmt(r.XA, 2)), el("td", { class: "num" }, fmt(r.SC, 2)), el("td", { class: "num" }, fmt(r.dT, 0)));
    tr.append(el("td", { class: "num profit" }, el("span", { class: r.profit < 0 ? "neg" : "" }, fmt(r.profit, 1))));
    tr.append(el("td", { class: "num" }, r.pred === null ? "–" : fmt(r.pred, 1)));
    tr.append(el("td", {}, el("button", { class: "row-btn", type: "button", title: "edit", "aria-label": `edit run ${r.i + 1}`, onclick: () => openForm(r) }, "✎"),
      el("button", { class: "row-btn", type: "button", title: "delete", "aria-label": `delete run ${r.i + 1}`, onclick: async () => {
        if (!confirm(`Delete run ${r.i + 1}?`)) return;
        S = await api("/api/runs/delete", { i: r.i }); A = null; renderAll();
      } }, "✕")));
    body.append(tr);
  });
  $("runs-note").textContent = S.n === 0 ? "" : `${S.n} run(s). Green = best measured profit so far; the orange edge marks your last run (the next suggestion starts from it).`;
}

// ------------------------------------------------------------------ advice
async function advise(ref) {
  if (S.n < 3) { setMsg("advice-msg", "Add at least 3 runs first (or load the 5 screening runs).", "err"); return; }
  if (setupDirty && !(await applySettings())) { setMsg("advice-msg", "Fix the campaign settings first (see the message under Apply settings).", "err"); return; }
  const v7 = S.settings.version === "v7";
  const base = "Fitting the chemistry to your GC readings and simulating candidate runs… (the first time takes 10–20 s, later ones a few seconds)"
    + (v7 ? " v7 also checks its reactions against the GC readings and may search for better ones (up to a minute)." : "");
  let poll = null;
  try {
    busy(true, base);
    if (v7) poll = setInterval(async () => {
      try { const p = (await api("/api/progress")).progress; if (p && p.message) $("overlay-text").textContent = `Checking the reactions (${fmt(p.elapsed, 0)} s): ${p.message}`; } catch (e) {}
    }, 1500);
    const out = await api("/api/analyse", { ref: ref || lsRef });
    A = out.analysis; S = out.state;
    renderAll();
    setMsg("advice-msg", `Advice ready (${A.seconds} s).`, "ok");
  } catch (e) { setMsg("advice-msg", e.message, "err"); } finally { if (poll) clearInterval(poll); busy(false); }
}
$("btn-advise").addEventListener("click", () => advise());
async function simulateDays(n) {
  for (let d = 0; d < n; d++) {
    try {
      busy(true, n === 1 ? "Running the suggested settings on the virtual reactor…" : `Day ${d + 1} of ${n}: advising, then running it on the virtual reactor…`);
      S = await api("/api/simulate", {}); A = null;
      renderAll();
    } catch (e) { setMsg("advice-msg", e.message, "err"); busy(false); return; }
  }
  busy(false);
  await advise();
}
$("btn-sim").addEventListener("click", () => simulateDays(1));
$("btn-sim5").addEventListener("click", () => simulateDays(5));

function renderAdvice() {
  const has = !!A;
  $("advice-empty").hidden = has || S.n >= 3;
  $("advice-body").hidden = !has;
  $("btn-advise").disabled = S.n < 3;
  $("btn-sim").disabled = S.n < 3; $("btn-sim5").disabled = S.n < 3;
  $("dl-next").setAttribute("aria-disabled", has ? "false" : "true");
  if (!has) {
    if (S.n >= 3) setMsg("advice-msg", S.analysis_ready ? "" : `${S.n} runs in the table. Press Get advice.`);
    return;
  }
  const nx = A.next, tiles = $("tiles");
  tiles.innerHTML = "";
  nx.moves.forEach((m, i) => {
    const fixed = S.settings.fixed[String(i)] !== undefined;
    const d = m.changed ? `${m.delta > 0 ? "▲ +" : "▼ "}${fmt(m.delta, knobDec(i))} ${m.unit} from last run` : (fixed ? "fixed" : "same as last run");
    tiles.append(el("div", { class: "tile" + (m.changed ? " changed" : "") },
      el("span", { class: "label" }, m.name),
      el("span", { class: "v" }, fmt(m.to, knobDec(i)), el("small", {}, m.unit)),
      el("span", { class: "d " + (m.changed ? (m.delta > 0 ? "up" : "down") : (fixed ? "fixed" : "")) }, d)));
  });
  $("next-pred").innerHTML = `${fmt(nx.pred, 1)} <small>/ h</small>`;
  $("next-range").textContent = `likely between ${fmt(nx.lo, 1)} and ${fmt(nx.hi, 1)}`;
  $("next-why").textContent = nx.why + (nx.same_as_last && nx.kind !== "stay" ? " (It repeats your last run to confirm it.)" : "")
    + (Object.keys(nx.spec || {}).length ? ` Meets your spec with ${fmt(100 * nx.p_spec, 0)} % probability.` : "");

  const pl = A.plan;
  $("plan-steps").textContent = pl.steps_away === 0 ? "you are there" : `${pl.steps_away} run${pl.steps_away > 1 ? "s" : ""} away`;
  $("plan-pred").textContent = `The model expects about ${fmt(pl.pred, 1)} / h there (likely ${fmt(pl.lo, 1)}–${fmt(pl.hi, 1)}).`;
  $("plan-list").innerHTML = ""; $("today-list").innerHTML = "";
  for (let i = 0; i < 5; i++) {
    const k = S.meta.knobs[i];
    $("plan-list").append(el("li", {}, el("span", {}, knobLabel(i)), el("span", {}, `${fmt(pl[k], knobDec(i))} ${knobUnit(i)}`)));
    $("today-list").append(el("li", {}, el("span", {}, knobLabel(i)), el("span", {}, `${fmt(A.today[k], knobDec(i))} ${knobUnit(i)}`)));
  }
  $("today-run").textContent = `${A.best_idx + 1}`;
  const w = A.worth;
  $("worth-pill").textContent = w.verdict === "yes" ? "YES, run it" : "PROBABLY NOT";
  $("worth-pill").className = "pill " + w.verdict;
  $("worth-text").textContent = w.text;
  const wl = $("worth-list"); wl.innerHTML = "";
  wl.append(el("li", {}, el("span", {}, "This one run, expected"), el("span", {}, `+${fmt(w.ei, 2)} / h`)));
  wl.append(el("li", {}, el("span", {}, "Reaching the predicted best"), el("span", {}, `+${fmt(w.far, 1)} / h`)));
  if (w.yearly !== undefined) {
    wl.append(el("li", {}, el("span", {}, "Worth per year"), el("span", {}, money(w.yearly))));
    wl.append(el("li", {}, el("span", {}, `Cost of ${w.runs} run(s)`), el("span", {}, money(w.cost))));
  }
}

// ------------------------------------------------------------------ chemistry
const RXC = ["var(--c1)", "var(--c2)", "var(--c3)"];
function renderLearned() {
  $("learned-empty").hidden = !!A; $("learned-body").hidden = !A;
  if (!A) return;
  const ch = A.chemistry;
  const rc = $("rx-cards"); rc.innerHTML = "";
  ch.reactions.forEach((r, j) => {
    rc.append(el("div", { class: "rx", style: `--rxc:${RXC[j]}` },
      el("span", { class: "label" }, r.name), el("span", { class: "eq" }, r.eq), el("span", { class: "role" }, r.role),
      el("span", { class: "ea", html: `activation energy <b>${fmt(r.Ea, 0)}</b> kJ/mol <span class="hint">(likely ${fmt(r.Ea_lo, 0)}–${fmt(r.Ea_hi, 0)}${r.Ea_true !== null ? `; true ${fmt(r.Ea_true, 0)}` : ""})</span>` }),
      el("span", { class: "hint" }, `near ${fmt(ch.at_T, 0)} °C every +10 °C makes it ${fmt(r.factor10, 2)}× faster`)));
  });
  const nw = ch.network;
  $("net-box").hidden = !nw;
  if (nw) {
    $("net-lines").innerHTML = ""; nw.lines.forEach((l) => $("net-lines").append(el("li", {}, l.replace(/^\d+\.\s+/, ""))));
    $("net-changed").hidden = !nw.changed;
    $("net-given").innerHTML = ""; nw.given.forEach((l) => $("net-given").append(el("li", {}, l.replace(/^\d+\.\s+/, ""))));
    const nn = $("net-notes"); nn.innerHTML = "";
    if (nw.check) nn.append(el("li", {}, `Last check: ${nw.check}`));
    nw.revisions.forEach((r) => nn.append(el("li", {}, r.words || `After run ${r.run}: ${r.change}`)));
    if (!nw.revisions.length) nn.append(el("li", {}, "No change made so far: the reactions you set up explain the GC readings, or the evidence against them is not yet strong enough to change them."));
    const last = nw.log.length ? nw.log[nw.log.length - 1] : null;
    if (last && last.outcome !== "revised" && last.words) nn.append(el("li", {}, last.words));
  }
  const notes = $("rx-notes"); notes.innerHTML = "";
  for (const n of ch.notes) notes.append(el("li", {}, n));
  notes.append(el("li", {}, `How well this chemistry explains your GC readings: typical miss ${fmt(ch.miss_pct, 2)} percentage points of composition. Your runs cover ${fmt(ch.T_range[0], 0)}–${fmt(ch.T_range[1], 0)} °C; activation energies are only pinned down inside that range.`));
  $("arr-truth-note").textContent = ch.truth_known ? "; solid = the virtual reactor's true chemistry (unknown on a real reactor)" : "";
  drawArrhenius(); drawParity();
}

// ------------------------------------------------------------------ charts (inline SVG)
function scaleLin(d0, d1, r0, r1) { const k = (r1 - r0) / ((d1 - d0) || 1); return (v) => r0 + (v - d0) * k; }
function niceTicks(lo, hi, n = 5) {
  // ticks that COVER [lo, hi]: first tick <= lo, last tick >= hi
  const span = (hi - lo) || 1, raw = span / n, p = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * p).find((s) => span / s <= n + 1) || p * 10;
  const out = []; for (let v = Math.floor(lo / step) * step; v <= hi + step - 1e-9; v += step) { out.push(+v.toFixed(10)); if (v >= hi) break; }
  return out;
}
function frame(W, H, m, xs, ys, xlab, ylab, xTicks, yTicks) {
  const X = scaleLin(xs[0], xs[1], m.l, W - m.r), Y = scaleLin(ys[0], ys[1], H - m.b, m.t);
  let s = "";
  for (const t of yTicks) s += `<line class="grid" x1="${m.l}" x2="${W - m.r}" y1="${Y(t)}" y2="${Y(t)}"/><text x="${m.l - 6}" y="${Y(t) + 4}" text-anchor="end">${t}</text>`;
  for (const t of xTicks) s += `<text x="${X(t)}" y="${H - m.b + 15}" text-anchor="middle">${t}</text>`;
  s += `<line class="ax" x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}"/>`;
  if (xlab) s += `<text class="t" x="${(m.l + W - m.r) / 2}" y="${H - 4}" text-anchor="middle">${xlab}</text>`;
  if (ylab) s += `<text class="t" transform="translate(12 ${(m.t + H - m.b) / 2}) rotate(-90)" text-anchor="middle">${ylab}</text>`;
  return { X, Y, s };
}
function path(pts) { let d = "", pen = false; for (const [x, y] of pts) { if (y === null || Number.isNaN(y)) { pen = false; continue; } d += (pen ? "L" : "M") + x.toFixed(1) + " " + y.toFixed(1); pen = true; } return d; }
function band(xs, lo, hi, X, Y) {
  const up = [], dn = [];
  xs.forEach((x, i) => { if (lo[i] !== null && hi[i] !== null) { up.push([X(x), Y(hi[i])]); dn.unshift([X(x), Y(lo[i])]); } });
  if (!up.length) return "";
  return path(up) + " " + path(dn).replace(/^M/, "L") + " Z";
}
const tip = $("tip");
function hoverLayer(container, xsPix, lines) {
  // lines(i) -> text for the nearest index; container.svg must be rendered
  const svg = container.querySelector("svg");
  const move = (ev) => {
    const r = svg.getBoundingClientRect(); const vb = svg.viewBox.baseVal;
    const px = (ev.clientX - r.left) * vb.width / r.width;
    let best = 0, bd = 1e9; xsPix.forEach((x, i) => { const d = Math.abs(x - px); if (d < bd) { bd = d; best = i; } });
    const t = lines(best); if (!t) { tip.hidden = true; return; }
    tip.innerHTML = t; tip.hidden = false;
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    tip.style.left = Math.min(ev.clientX + 14, innerWidth - tw - 8) + "px";
    tip.style.top = Math.max(ev.clientY - th - 12, 8) + "px";
  };
  svg.addEventListener("mousemove", move);
  svg.addEventListener("mouseleave", () => { tip.hidden = true; });
}

function drawProfit() {
  const se = A.series, n = se.measured.length, W = 720, H = 240, m = { l: 48, r: 14, t: 12, b: 36 };
  const all = [...se.measured, ...se.best, ...se.model];
  const ylo = Math.min(...all), yhi = Math.max(...all), pad = (yhi - ylo || 10) * .06;
  const yT = niceTicks(ylo - pad, yhi + pad), xT = niceTicks(1, n, Math.min(n, 8)).filter((t) => Number.isInteger(t) && t >= 1 && t <= n);
  const f = frame(W, H, m, [0.5, n + 0.5], [yT[0], yT[yT.length - 1]], "run number", "profit, money / h", xT, yT);
  const idx = [...Array(n).keys()];
  let s = f.s;
  s += `<path d="${path(idx.map((i) => [f.X(i + 1), f.Y(se.best[i])]))}" fill="none" style="stroke:var(--c2)" stroke-width="2"/>`;
  s += `<path d="${path(idx.map((i) => [f.X(i + 1), f.Y(se.model[i])]))}" fill="none" style="stroke:var(--c3)" stroke-width="2" stroke-dasharray="5 4"/>`;
  idx.forEach((i) => { s += `<circle cx="${f.X(i + 1)}" cy="${f.Y(se.measured[i])}" r="4" style="fill:var(--c1);stroke:var(--surface)" stroke-width="1.5"/>`; });
  if (n >= 5) s += `<rect x="${f.X(0.5)}" y="${m.t}" width="${f.X(5.5) - f.X(0.5)}" height="${H - m.b - m.t}" style="fill:var(--ink)" opacity=".05"/>`;
  const c = $("chart-profit");
  c.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="profit of every run">${s}</svg>
    <div class="legend"><span class="dot" style="--lc:var(--c1)">measured profit</span><span style="--lc:var(--c2)">best so far</span><span class="dash" style="--lc:var(--c3)">model's estimate</span></div>`;
  hoverLayer(c, idx.map((i) => f.X(i + 1)), (i) => `run ${i + 1}<br>measured ${fmt(se.measured[i], 1)} / h<br>model ${fmt(se.model[i], 1)} ± ${fmt(se.model_sd[i], 1)}<br>best so far ${fmt(se.best[i], 1)}`);
}

function drawArrhenius() {
  const ar = A.arrhenius, W = 520, H = 280, m = { l: 46, r: 14, t: 12, b: 38 };
  let lo = Infinity, hi = -Infinity;
  for (const r of ar.reactions) for (const arr of [r.lo, r.hi, r.truth || []]) for (const v of arr) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const yT = niceTicks(lo, hi), xT = niceTicks(ar.x[ar.x.length - 1], ar.x[0], 5);
  const f = frame(W, H, m, [ar.x[ar.x.length - 1], ar.x[0]], [yT[0], yT[yT.length - 1]], "1000 / T (1/K)   ← hotter", "log10 rate constant", xT, yT);
  let s = f.s;
  ar.reactions.forEach((r, j) => {
    s += `<path d="${band(ar.x, r.lo, r.hi, f.X, f.Y)}" style="fill:${RXC[j]}" opacity=".16"/>`;
    if (r.truth) s += `<path d="${path(ar.x.map((x, i) => [f.X(x), f.Y(r.truth[i])]))}" fill="none" style="stroke:${RXC[j]}" stroke-width="2"/>`;
    s += `<path d="${path(ar.x.map((x, i) => [f.X(x), f.Y(r.learned[i])]))}" fill="none" style="stroke:${RXC[j]}" stroke-width="2" stroke-dasharray="6 4"/>`;
  });
  const c = $("chart-arr");
  c.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Arrhenius plot of learned rate constants">${s}</svg>
    <div class="legend">${ar.reactions.map((r, j) => `<span class="dash" style="--lc:${RXC[j]}">${r.eq}</span>`).join("")}</div>`;
  hoverLayer(c, ar.x.map((x) => f.X(x)), (i) => `${ar.T_C[i]} °C<br>` + ar.reactions.map((r) => `${r.eq}: ${fmt(r.learned[i], 2)}${r.truth ? ` (true ${fmt(r.truth[i], 2)})` : ""}`).join("<br>"));
}

function drawParity() { parityChart($("chart-parity"), A.parity); }
function parityChart(c, pa) {
  const W = 520, H = 280, m = { l: 46, r: 14, t: 12, b: 38 };
  let mx = 0; for (const row of [...pa.meas, ...pa.pred]) for (const v of row) if (v > mx) mx = v;
  mx = Math.max(mx * 1.08, 0.05);
  const T = niceTicks(0, mx, 5);
  const f = frame(W, H, m, [0, mx], [0, mx], "GC reading (mole fraction)", "model prediction", T, T);
  let s = f.s + `<line x1="${f.X(0)}" y1="${f.Y(0)}" x2="${f.X(mx)}" y2="${f.Y(mx)}" class="ax" stroke-dasharray="3 3"/>`;
  const pts = [];
  pa.meas.forEach((row, r) => row.forEach((v, k) => { pts.push({ x: f.X(v), y: f.Y(pa.pred[r][k]), r, k, v, p: pa.pred[r][k] }); s += `<circle cx="${f.X(v)}" cy="${f.Y(pa.pred[r][k])}" r="4" style="fill:var(--c${k + 1});stroke:var(--surface)" stroke-width="1.2"/>`; }));
  c.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="GC readings against model predictions">${s}</svg>
    <div class="legend">${pa.species.map((sp, k) => `<span class="dot" style="--lc:var(--c${k + 1})">${sp}</span>`).join("")}</div>`;
  const svg = c.querySelector("svg");
  svg.addEventListener("mousemove", (ev) => {
    const r = svg.getBoundingClientRect(); const vb = svg.viewBox.baseVal;
    const px = (ev.clientX - r.left) * vb.width / r.width, py = (ev.clientY - r.top) * vb.height / r.height;
    let b = null, bd = 100; for (const p of pts) { const d = Math.hypot(p.x - px, p.y - py); if (d < bd) { bd = d; b = p; } }
    if (!b) { tip.hidden = true; return; }
    tip.innerHTML = `run ${b.r + 1}, species ${pa.species[b.k]}<br>GC ${fmt(100 * b.v, 2)} %, model ${fmt(100 * b.p, 2)} %`; tip.hidden = false;
    tip.style.left = Math.min(ev.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px"; tip.style.top = Math.max(ev.clientY - tip.offsetHeight - 12, 8) + "px";
  });
  svg.addEventListener("mouseleave", () => { tip.hidden = true; });
}

function drawLandscape() {
  const L = $("landscape"); L.innerHTML = "";
  const refName = { next: "the next run", best: "your best run", plan: "the predicted best" }[A.landscape.ref];
  A.landscape.knobs.forEach((k, i) => {
    const W = 300, H = 190, m = { l: 40, r: 10, t: 10, b: 32 };
    const idx = k.mu.map((v, j) => v === null ? null : j).filter((j) => j !== null);
    if (!idx.length) return;
    const top = Math.max(...idx.map((j) => k.mu[j] + k.sd[j]));
    const floor = Math.max(Math.min(...idx.map((j) => k.mu[j] - k.sd[j])), top - Math.max(30, 2 * Math.abs(top)));   // keep the hill readable
    const yT = niceTicks(floor, top, 4), xT = niceTicks(k.x[0], k.x[k.x.length - 1], 4).filter((t) => t >= k.x[0] - 1e-9 && t <= k.x[k.x.length - 1] + 1e-9);
    const f = frame(W, H, m, [k.x[0], k.x[k.x.length - 1]], [yT[0], yT[yT.length - 1]], `${k.name} (${k.unit})`, "", xT, yT);
    const cid = "clip-" + k.knob;
    let s = `<clipPath id="${cid}"><rect x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}"/></clipPath>` + f.s;
    s += `<rect x="${f.X(k.reach[0])}" y="${m.t}" width="${Math.max(f.X(k.reach[1]) - f.X(k.reach[0]), 1)}" height="${H - m.b - m.t}" style="fill:var(--accent)" opacity=".12"/>`;
    const loB = k.mu.map((v, j) => v === null ? null : v - k.sd[j]), hiB = k.mu.map((v, j) => v === null ? null : v + k.sd[j]);
    s += `<g clip-path="url(#${cid})"><path d="${band(k.x, loB, hiB, f.X, f.Y)}" style="fill:var(--c1)" opacity=".15"/>`;
    s += `<path d="${path(k.x.map((x, j) => [f.X(x), k.mu[j] === null ? null : f.Y(k.mu[j])]))}" fill="none" style="stroke:var(--c1)" stroke-width="2"/></g>`;
    s += `<line x1="${f.X(k.cur)}" x2="${f.X(k.cur)}" y1="${m.t}" y2="${H - m.b}" style="stroke:var(--accent)" stroke-width="1.5" stroke-dasharray="4 3"/>`;
    const d = el("div", { class: "ls" }, el("h4", {}, k.name, el("small", {}, k.fixed ? " · fixed" : "")));
    const c = el("div", { class: "chart" }); c.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="predicted profit against ${k.name}">${s}</svg>`;
    d.append(c); L.append(d);
    hoverLayer(c, k.x.map((x) => f.X(x)), (j) => k.mu[j] === null ? "" : `${k.name} ${fmt(k.x[j], knobDec(i))} ${k.unit}<br>expected ${fmt(k.mu[j], 1)} ± ${fmt(k.sd[j], 1)} / h`);
  });
  L.append(el("div", { class: "legend", style: "grid-column:1/-1" },
    el("span", { style: "--lc:var(--c1)" }, "expected profit (band = uncertainty)"),
    el("span", { class: "dash", style: "--lc:var(--accent)" }, `value at ${refName}`),
    el("span", { style: "--lc:var(--accent);opacity:.5" }, "reachable from the last run in one step")));
}
document.querySelectorAll(".seg-btn[data-ref]").forEach((b) => b.addEventListener("click", async () => {
  lsRef = b.dataset.ref;
  document.querySelectorAll(".seg-btn[data-ref]").forEach((x) => x.classList.toggle("active", x === b));
  if (!A) return;
  try {
    busy(true, "Recomputing the what-if charts…");
    const out = await api("/api/landscape", { ref: lsRef });
    A.landscape = out.landscape; drawLandscape();
  } catch (e) { setMsg("advice-msg", e.message, "err"); } finally { busy(false); }
}));

function renderExplore() {
  $("explore-empty").hidden = !!A; $("explore-body").hidden = !A;
  if (!A) return;
  drawProfit(); drawLandscape();
}

// ------------------------------------------------------------------ optional: profit vs selectivity trade-off
let TR = null;           // the curve, for the advice it was drawn from
function renderTradeoff() {
  if (TR && TR.forA !== A) TR = null;              // the advice changed: the curve no longer applies
  $("tradeoff-body").hidden = !TR;
  $("btn-tradeoff").textContent = TR ? "Draw the curve again" : "Show the trade-off curve";
  if (!TR) return;
  const T = TR.res;
  drawTradeoff(T);
  const nl = $("tradeoff-notes"); nl.innerHTML = "";
  for (const n of T.explanation || []) nl.append(el("li", {}, n));
  const tb = $("tradeoff-table");
  tb.querySelector("thead").innerHTML = "";
  tb.querySelector("thead").append(el("tr", {}, ...["", "Selectivity", "Profit / h", "Conversion", "P (bar)", "A", "B", "Inert (mL/min)", "T (°C)", "Runs away", ""].map((h) => el("th", {}, h))));
  const body = tb.querySelector("tbody"); body.innerHTML = "";
  T.points.forEach((p, i) => {
    const tag = p.label ? el("span", { class: "pill" + (p.label === "balanced" ? " yes" : "") }, p.label) : "";
    body.append(el("tr", {},
      el("td", { class: "first" }, tag, p.extrapolation ? el("span", { class: "src", title: "far from every run you have made: the model is guessing more here" }, " far from your runs") : ""),
      el("td", { class: "num" }, `${fmt(100 * p.selectivity, 1)} %`, el("span", { class: "src" }, ` ${fmt(100 * p.selectivity_lo, 0)}–${fmt(100 * p.selectivity_hi, 0)}`)),
      el("td", { class: "num profit" }, fmt(p.profit, 1), el("span", { class: "src" }, ` ${fmt(p.profit_lo, 0)}–${fmt(p.profit_hi, 0)}`)),
      el("td", { class: "num" }, `${fmt(100 * p.conversion, 0)} %`),
      el("td", { class: "num" }, fmt(p.P, 1)), el("td", { class: "num" }, fmt(p.V_A, 1)), el("td", { class: "num" }, fmt(p.V_B, 1)),
      el("td", { class: "num" }, fmt(p.V_I, 1)), el("td", { class: "num" }, fmt(p.T_C, 0)), el("td", { class: "num" }, String(p.steps_away)),
      el("td", {}, el("button", { type: "button", class: "btn seg-btn", title: `set the minimum selectivity to ${fmt(100 * (p.min_selectivity_spec ?? p.selectivity), 1)} % and get advice again`, onclick: () => aimAt(i) }, "Aim here"))));
  });
}
function drawTradeoff(T) {
  const W = 720, H = 300, m = { l: 52, r: 16, t: 14, b: 40 };
  // the axes follow the curve; a run far off it (e.g. a cold screening run) would squeeze the curve into a corner
  const xs = [...T.curve.selectivity, ...T.points.map((p) => p.selectivity)].filter((v) => v !== null).map((v) => 100 * v);
  const ys = [...T.curve.profit, ...T.points.flatMap((p) => [p.profit_lo, p.profit_hi])].filter((v) => v !== null);
  const xpad = Math.max((Math.max(...xs) - Math.min(...xs)) * 0.08, 0.5);
  const xT = niceTicks(Math.max(0, Math.min(...xs) - xpad), Math.min(100, Math.max(...xs) + xpad), 6), yT = niceTicks(Math.min(...ys), Math.max(...ys), 5);
  const inside = (r) => r && r.selectivity !== null && r.profit_measured !== null && 100 * r.selectivity >= xT[0] && 100 * r.selectivity <= xT[xT.length - 1] && r.profit_measured >= yT[0] && r.profit_measured <= yT[yT.length - 1];
  const ref = [T.reference.best_run, T.reference.last_run].map((r) => (inside(r) ? r : null));
  const f = frame(W, H, m, [xT[0], xT[xT.length - 1]], [yT[0], yT[yT.length - 1]], `selectivity to ${T.product || "C"} (%)   purer →`, "profit, money / h", xT, yT);
  let s = f.s;
  s += `<path d="${path(T.curve.selectivity.map((x, i) => [f.X(100 * x), T.curve.profit[i] === null ? null : f.Y(T.curve.profit[i])]))}" fill="none" style="stroke:var(--c1)" stroke-width="2"/>`;
  const pts = [];
  T.points.forEach((p, i) => {
    const x = f.X(100 * p.selectivity), y = f.Y(p.profit);
    s += `<line x1="${x}" x2="${x}" y1="${f.Y(p.profit_lo)}" y2="${f.Y(p.profit_hi)}" style="stroke:var(--c1)" stroke-width="1.5" opacity=".45"/>`;
    const mark = p.label === "balanced" ? "var(--c3)" : p.label ? "var(--c2)" : "var(--c1)";
    s += `<circle cx="${x}" cy="${y}" r="${p.label ? 6 : 4.5}" style="fill:${mark};stroke:var(--surface)" stroke-width="2"/>`;
    if (p.label) {
      const sel = p.label === "most selective";
      s += `<text x="${x + (sel ? -10 : 10)}" y="${y + (sel ? 18 : -10)}" text-anchor="${sel ? "end" : "start"}" class="t">${p.label}</text>`;
    }
    pts.push({ x, y, p, i });
  });
  ref.forEach((r, k) => {
    if (!r) return;
    const x = f.X(100 * r.selectivity), y = f.Y(r.profit_measured);
    s += `<rect x="${x - 5}" y="${y - 5}" width="10" height="10" style="fill:${k === 0 ? "var(--c4)" : "var(--surface)"};stroke:var(--c4)" stroke-width="2"/>`;
  });
  const out = [T.reference.best_run, T.reference.last_run].map((r, k) => (r && !ref[k] && r.selectivity !== null ? `${k === 0 ? "best" : "last"} run ${r.run}: ${fmt(100 * r.selectivity, 0)} %, ${fmt(r.profit_measured, 1)} / h` : null)).filter(Boolean);
  const c = $("chart-tradeoff");
  c.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="predicted profit against selectivity">${s}</svg>
    <div class="legend"><span style="--lc:var(--c1)">best profit expected at each selectivity</span><span class="dot" style="--lc:var(--c2)">most profitable / most selective</span><span class="dot" style="--lc:var(--c3)">balanced (the knee)</span><span class="dot" style="--lc:var(--c4)">your best run (filled) and last run, measured${out.length ? ` (outside the plotted range: ${out.join("; ")})` : ""}</span></div>`;
  const svg = c.querySelector("svg");
  svg.addEventListener("mousemove", (ev) => {
    const r = svg.getBoundingClientRect(), vb = svg.viewBox.baseVal;
    const px = (ev.clientX - r.left) * vb.width / r.width, py = (ev.clientY - r.top) * vb.height / r.height;
    let b = null, bd = 60; for (const q of pts) { const d = Math.hypot(q.x - px, q.y - py); if (d < bd) { bd = d; b = q; } }
    if (!b) { tip.hidden = true; return; }
    const p = b.p;
    tip.innerHTML = `${p.label ? p.label + "<br>" : ""}selectivity ${fmt(100 * p.selectivity, 1)} %<br>profit ${fmt(p.profit, 1)} / h (${fmt(p.profit_lo, 1)}–${fmt(p.profit_hi, 1)})<br>${fmt(p.P, 1)} bar, ${fmt(p.T_C, 0)} °C, A ${fmt(p.V_A, 1)}, B ${fmt(p.V_B, 1)}, inert ${fmt(p.V_I, 1)} mL/min<br>${p.steps_away} run(s) away`;
    tip.hidden = false;
    tip.style.left = Math.min(ev.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px"; tip.style.top = Math.max(ev.clientY - tip.offsetHeight - 12, 8) + "px";
  });
  svg.addEventListener("mouseleave", () => { tip.hidden = true; });
}
$("btn-tradeoff").addEventListener("click", async () => {
  if (!A) { setMsg("tradeoff-msg", "Get advice first.", "err"); return; }
  try {
    busy(true, "Finding the best profit at every selectivity… (a few seconds)");
    const out = await api("/api/tradeoff", {});
    TR = { res: out.tradeoff, forA: A };
    renderTradeoff();
    setMsg("tradeoff-msg", `Curve ready (${out.tradeoff.seconds} s). It changes nothing unless you press Aim here.`, "ok");
  } catch (e) { setMsg("tradeoff-msg", e.message, "err"); } finally { busy(false); }
});
async function aimAt(i) {
  const p = TR.res.points[i];
  try {
    S = await api("/api/tradeoff/aim", { i }); A = null; TR = null;
    renderAll();
    setMsg("tradeoff-msg", "");
    await advise();
    setMsg("advice-msg", `Minimum selectivity set to ${fmt(100 * S.settings.spec.S_C, 1)} % (Product spec, on the left; clear it there to go back to the most profitable run). ${$("advice-msg").textContent}`, "ok");
  } catch (e) { setMsg("tradeoff-msg", e.message, "err"); }
}

// ------------------------------------------------------------------ the reaction finder
const F = { ex: null, src: "example", cands: [], upload: null, poll: null, job: null };
function fCandRow(c, i) {
  const row = el("div", { class: "f-cand" },
    el("div", { class: "f-cand-head" },
      el("input", { type: "text", value: c.name, "aria-label": `name of candidate ${i + 1}`, oninput: (ev) => { F.cands[i].name = ev.target.value; fStartOptions(); } }),
      el("button", { type: "button", class: "row-btn", title: "remove", "aria-label": `remove candidate ${i + 1}`, onclick: () => { F.cands.splice(i, 1); fRenderCands(); } }, "✕")),
    el("textarea", { rows: "4", spellcheck: "false", "aria-label": `reactions of candidate ${i + 1}`, oninput: (ev) => { F.cands[i].text = ev.target.value; } }));
  row.querySelector("textarea").value = c.text;
  return row;
}
function fRenderCands() {
  const box = $("f-cands"); box.innerHTML = "";
  F.cands.forEach((c, i) => box.append(fCandRow(c, i)));
  if (!F.cands.length) box.append(el("p", { class: "hint" }, "No candidates yet: add one, or load the 4 examples."));
  fStartOptions();
}
function fStartOptions() {
  const sel = $("f-start"), cur = sel.value;
  sel.innerHTML = "";
  sel.append(el("option", { value: "" }, "no reactions (search from scratch)"));
  F.cands.forEach((c, i) => sel.append(el("option", { value: String(i) }, `candidate '${c.name || i + 1}' (repair it)`)));
  sel.value = [...sel.options].some((o) => o.value === cur) ? cur : "";
}
function fLoadExampleCands() { F.cands = F.ex.candidates.map((c) => ({ name: c.name, text: c.text })); fRenderCands(); }
function fShowExample() {
  const e = F.ex.examples.find((x) => x.file === $("f-example").value);
  if (!e) return;
  $("f-example-text").textContent = e.text + (e.mode === "discover" ? " Suggested: Find the reactions automatically." : " Suggested: Rank candidate networks.");
  $("f-example-dl").href = "/examples/discovery/" + e.file;
  $("f-example-dl").setAttribute("download", e.file.split("/").pop());
}
document.querySelectorAll(".f-src .seg-btn").forEach((b) => b.addEventListener("click", () => {
  F.src = b.dataset.src;
  document.querySelectorAll(".f-src .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
  ["example", "upload", "runs"].forEach((k) => { $("f-src-" + k).hidden = k !== F.src; });
  if (F.src === "runs" && S) $("f-runs-text").textContent = `Uses the ${S.n} run(s) in the table above, as they are now` + (S.n < 3 ? " (at least 3 are needed)." : ".") + " Few, step-limited runs from an optimisation campaign carry far less information about the reactions than a kinetic study: take the answer as a first guess.";
}));
$("f-example").addEventListener("change", fShowExample);
$("f-file").addEventListener("change", async (ev) => {
  const f = ev.target.files[0]; if (!f) return;
  F.upload = { name: f.name, text: await f.text() };
  $("f-file-name").textContent = `${f.name} (${F.upload.text.split(/\r?\n/).filter((l) => l.trim()).length - 1} rows)`;
});
$("f-add").addEventListener("click", () => { F.cands.push({ name: `candidate ${F.cands.length + 1}`, text: "" }); fRenderCands(); });
$("f-load-ex").addEventListener("click", fLoadExampleCands);
function fBody(mode) {
  const b = { mode, source: F.src };
  if (F.src === "example") b.example = $("f-example").value;
  if (F.src === "upload") { if (!F.upload) throw new Error("choose a CSV file first"); b.text = F.upload.text; b.name = F.upload.name; }
  if (mode === "rank") b.candidates = F.cands;
  if (mode === "discover" && $("f-start").value !== "") b.start = F.cands[+$("f-start").value].text;
  return b;
}
async function fStart(mode) {
  try {
    setMsg("f-msg", "");
    const out = await api("/api/finder/start", fBody(mode));
    fRender(out.job); fPoll();
  } catch (e) { setMsg("f-msg", e.message, "err"); }
}
$("f-discover").addEventListener("click", () => fStart("discover"));
$("f-rank").addEventListener("click", () => fStart("rank"));
$("f-stop").addEventListener("click", async () => { try { fRender((await api("/api/finder/stop", {})).job); } catch (e) { setMsg("f-msg", e.message, "err"); } });
function fPoll() {
  if (F.poll) return;
  F.poll = setInterval(async () => {
    try {
      const j = (await api("/api/finder/status")).job;
      fRender(j);
      if (!j || j.status !== "running") { clearInterval(F.poll); F.poll = null; }
    } catch (e) { clearInterval(F.poll); F.poll = null; setMsg("f-msg", e.message, "err"); }
  }, 1000);
}
function fRender(j) {
  const prevId = F.job && F.job.id, prevStatus = F.job && F.job.status;
  F.job = j;
  const running = !!j && j.status === "running";
  $("f-progress").hidden = !running;
  ["f-discover", "f-rank"].forEach((id) => { $(id).disabled = running; });
  if (!j) return;
  if (running) {
    $("f-prog-title").textContent = `${j.mode === "rank" ? "Ranking the candidates" : j.repair ? "Repairing the network" : "Searching for the reactions"} · ${j.label} (${j.n_runs} runs) · ${fmt(j.elapsed, 0)} s` + (j.stopping ? " · stopping…" : "");
    const lg = $("f-log"); lg.innerHTML = "";
    j.log.forEach((l) => lg.append(el("li", {}, el("span", { class: "src" }, `${fmt(l.t, 0)} s `), l.msg)));
    return;
  }
  if (j.status === "done") {
    if (prevId !== j.id || prevStatus !== "done") fResult(j);
    setMsg("f-msg", `Done in ${fmt(j.elapsed, 0)} s (${j.label}, ${j.n_runs} runs).`, "ok");
  } else if (j.status === "error" || j.status === "stopped") {
    setMsg("f-msg", j.error || "stopped", j.status === "error" ? "err" : "");
  }
}
function fResult(j) {
  const R = j.result, best = R.networks[0];
  $("f-result").hidden = false;
  $("f-next-body").hidden = true; setMsg("f-next-msg", "");
  const v = $("f-verdict"); v.innerHTML = "";
  v.append(el("div", { class: "f-verdict-head" },
    el("span", { class: "label" }, R.mode === "rank" ? "Best supported by the data" : "Reactions found"),
    el("span", { class: "pill " + (best.fits_noise ? "yes" : "no") }, best.fits_noise ? "fits within the GC noise" : "does not fit within the GC noise"),
    el("span", { class: "pill " + (R.decided ? "yes" : "no") }, R.decided ? "no other network comes close" : "the data cannot decide everything")));
  if (R.mode === "rank") v.append(el("p", { class: "f-best-name" }, `'${best.name}'`));
  const ol = el("ol", { class: "mono f-eqs" }); best.equations.forEach((l) => ol.append(el("li", {}, l.replace(/^\d+\.\s+/, "")))); v.append(ol);
  const verdict = (best.verdict || "").replace(/\.?\s*$/, ".");
  v.append(el("p", {}, verdict.charAt(0).toUpperCase() + verdict.slice(1) + (best.model === "inhib" ? ` ${best.model_words.charAt(0).toUpperCase()}${best.model_words.slice(1)}.` : "")));
  R.undecided.forEach((u) => v.append(el("p", { class: "hint" }, u)));
  const an = $("f-answer");
  an.hidden = !R.answer; an.innerHTML = "";
  if (R.answer) {
    an.className = "f-answer " + (R.answer.match ? "ok" : "warn");
    an.append(el("span", { class: "label" }, "The answer: the reactions this example file was calculated from"));
    const ao = el("ol", { class: "mono f-eqs" }); R.answer.equations.forEach((l) => ao.append(el("li", {}, l.replace(/^\d+\.\s+/, "")))); an.append(ao);
    an.append(el("p", {}, R.answer.match ? "✓ The finder's best network is exactly these reactions with these rate laws."
      : "✗ The finder's best network differs from these reactions or rate laws (see the table: the data may not be able to tell them apart, or the search missed it)."));
  }
  const T = $("f-table");
  T.querySelector("thead").innerHTML = "";
  T.querySelector("thead").append(el("tr", {}, ...["#", "Network", "Reactions and rate laws", "Typical miss (× GC noise)", "BIC difference", "Evidence weight", "Verdict"].map((h, k) => el("th", { class: k < 3 || k === 6 ? "first" : "" }, h))));
  const tb = T.querySelector("tbody"); tb.innerHTML = "";
  R.networks.forEach((n, k) => {
    const eqs = el("td", { class: "first mono f-eq-cell" }); n.equations.forEach((l) => eqs.append(el("div", {}, l.replace(/^\d+\.\s+/, ""))));
    if (n.model === "inhib") eqs.append(el("div", { class: "src" }, "+ product C blocks catalyst sites"));
    tb.append(el("tr", { class: k === 0 ? "best" : "" },
      el("td", { class: "first num" }, String(n.rank ?? k + 1)), el("td", { class: "first" }, n.name || (k === 0 ? "best" : `runner-up ${k}`)), eqs,
      el("td", { class: "num" }, fmt(n.x_noise, 2)), el("td", { class: "num" }, k === 0 ? "0 (best)" : (n.delta_bic > 1e4 ? n.delta_bic.toExponential(1) : fmt(n.delta_bic, 1))),
      el("td", { class: "num" }, n.weight === undefined || n.weight === null ? "–" : `${fmt(100 * n.weight, n.weight > 0.01 ? 0 : 2)} %`),
      el("td", { class: "first f-verdict-cell" }, (n.tied_with_best && k > 0 ? "cannot be told apart from the best. " : "") + (n.differs_by && k > 0 ? `Differs by: ${n.differs_by}. ` : "") + (n.verdict || ""))));
  });
  const K = $("f-k");
  K.querySelector("thead").innerHTML = "";
  K.querySelector("thead").append(el("tr", {}, ...["Reaction", "Rate law", "k at 300 °C", "Ea (kJ/mol)"].map((h, k) => el("th", { class: k < 2 ? "first" : "" }, h))));
  const kb = K.querySelector("tbody"); kb.innerHTML = "";
  best.rate_constants.forEach((r) => kb.append(el("tr", {},
    el("td", { class: "first mono" }, r.reaction), el("td", { class: "first mono" }, r.rate_law),
    el("td", { class: "num", title: `likely ${Number(r.k_lo).toExponential(2)} – ${Number(r.k_hi).toExponential(2)}` }, `${Number(r.k).toExponential(2)}`, el("span", { class: "src" }, ` ${r.units}`)),
    el("td", { class: "num" }, `${fmt(r.Ea, 0)} ± ${fmt(r.Ea_sd, 0)}`))));
  $("f-k-note").textContent = "k per gram of catalyst at the BET area of the data, at 300 °C; ± = one standard deviation of the fit; hover a k for its likely range."
    + (best.inhibition ? ` Site blocking by C: K_C = ${Number(best.inhibition.K_C).toPrecision(3)} per bar (likely ${Number(best.inhibition.K_C_low).toPrecision(2)}–${Number(best.inhibition.K_C_high).toPrecision(2)}).` : "");
  parityChart($("chart-f-parity"), R.parity);
  const su = $("f-summary"); su.innerHTML = "";
  [...R.summary].forEach((n) => su.append(el("li", {}, n)));
  su.append(el("li", {}, `${R.n_runs} runs (${R.n_settings} different settings)` + (R.n_fits ? `; ${R.n_fits} networks fitted` : "") + (R.restarts ? `; the search started again ${R.restarts} time(s)` : "") + `; ${fmt(R.seconds, 0)} s.`));
  $("f-path-fold").hidden = !R.path.length;
  const pa = $("f-path"); pa.innerHTML = "";
  R.path.forEach((p) => pa.append(el("li", {}, typeof p === "string" ? p : (p.words || p.message || JSON.stringify(p)))));
  $("f-next").disabled = R.networks.length < 2;
  if (R.networks.length < 2) setMsg("f-next-msg", "Needs at least two networks.");
}
$("f-next").addEventListener("click", async () => {
  try {
    setMsg("f-next-msg", "Searching the operating box… (10–30 s)");
    $("f-next").disabled = true;
    const nr = (await api("/api/finder/next_run", { from_last: $("f-step").checked })).next_run;
    const b = $("f-next-body"); b.innerHTML = ""; b.hidden = false;
    const r = nr.run;
    const ul = el("ul", { class: "kv mono" });
    [["Pressure", `${fmt(r.pressure_bar, 1)} bar`], ["Flow of A", `${fmt(r.flow_A_mL_min, 1)} mL/min`], ["Flow of B", `${fmt(r.flow_B_mL_min, 1)} mL/min`],
      ["Inert flow", `${fmt(r.flow_I_mL_min, 1)} mL/min`], ["Temperature", `${fmt(r.temperature_C, 0)} °C`], ["Catalyst", `${fmt(r.catalyst_g, 2)} g`]]
      .forEach(([k, v]) => ul.append(el("li", {}, el("span", {}, k), el("span", {}, v))));
    b.append(ul);
    const names = nr.networks || Object.keys(nr.predicted || {});
    const t = el("table", { class: "runs-table f-table" });
    const sp = Object.keys(nr.predicted[names[0]] || {});
    t.append(el("thead", {}, el("tr", {}, el("th", { class: "first" }, "Predicted GC (mol-%)"), ...sp.map((s) => el("th", {}, s)))));
    const tb = el("tbody");
    names.forEach((nm) => tb.append(el("tr", {}, el("td", { class: "first" }, nm), ...sp.map((s) => el("td", { class: "num" }, fmt(nr.predicted[nm][s], 2))))));
    tb.append(el("tr", {}, el("td", { class: "first" }, "difference (× GC noise)"), ...sp.map((s) => el("td", { class: "num" }, fmt((nr.difference_x_noise || {})[s], 1)))));
    t.append(tb);
    b.append(el("div", { class: "table-wrap" }, t), el("p", {}, nr.message));
    setMsg("f-next-msg", "");
  } catch (e) { setMsg("f-next-msg", e.message, "err"); } finally { $("f-next").disabled = false; }
});
async function finderInit() {
  try {
    F.ex = await api("/api/finder/examples");
    const sel = $("f-example"); sel.innerHTML = "";
    F.ex.examples.forEach((e) => sel.append(el("option", { value: e.file }, `${e.title} (${e.file})`)));
    fShowExample(); fLoadExampleCands();
    const j = (await api("/api/finder/status")).job;
    if (j) { fRender(j); if (j.status === "running") fPoll(); }
  } catch (e) { setMsg("f-msg", "The reaction finder is not available: " + e.message, "err"); }
}

// ------------------------------------------------------------------ everything
// ------------------------------------------------------------------ catalyst health (check runs, a fresh bed, when to change)
function renderHealth() {
  const c = S.catalyst, h = A ? A.health : null;
  const st = h ? h.status : (c.pairs.length ? "pairs" : "no_check");
  const pills = { ageing: ["ageing", "no"], steady: ["no ageing seen", "yes"], breaking_in: ["breaking in", "yes"], early: ["too early to say", ""],
    no_check: ["not known yet", ""], pairs: ["check run done", ""] };
  const pill = $("health-pill"); pill.textContent = pills[st][0]; pill.className = "pill " + pills[st][1];
  const lastPair = c.pairs.length ? c.pairs[c.pairs.length - 1] : null;
  const act = h && h.activity ? h.activity.now : (lastPair && lastPair.ratio !== null ? 100 * lastPair.ratio : null);
  $("health-now").textContent = act === null ? "–" : `${fmt(act, 0)} %`;
  $("health-range").textContent = h && h.activity ? `likely ${fmt(h.activity.lo, 0)}–${fmt(h.activity.hi, 0)} % of a fresh bed`
    : act !== null ? `of run ${lastPair.first}, from check run ${lastPair.repeat} alone` : "";
  const meter = $("health-meter"); meter.hidden = act === null;
  if (act !== null) {
    $("health-meter-fill").style.width = Math.max(0, Math.min(100, act)) + "%";
    $("health-meter-fill").className = act < c.min_activity ? "low" : "";
    $("health-meter-limit").style.left = c.min_activity + "%";
    $("health-meter-limit").title = `change it below ${c.min_activity} %`;
  }
  $("health-text").textContent = h ? h.text
    : S.n < 3 ? "Add runs first. The 5 screening runs on the virtual reactor are a quick way to try this: set 'Activity lost per day' under Virtual reactor on the left to make its catalyst age."
    : c.pairs.length ? "A run has been repeated. Press Get advice to fit the ageing to all your runs."
    : "Nothing can be said about ageing yet: no run has been repeated. A check run repeats the first run of the bed, so that the only thing that has changed is the catalyst.";
  const ul = $("health-advice"); ul.innerHTML = "";
  (h ? h.advice : []).forEach((t) => ul.append(el("li", {}, t)));
  const cr = c.check_run;
  if (cr) ul.append(el("li", { class: c.check_due ? "due" : "" }, (c.check_due ? `A check run is due (${c.since_check} runs since the last one). ` : "Next check run: ")
    + `repeat run ${cr.run} (${S.meta.knobs.map((k, i) => `${knobLabel(i)} ${fmt(cr[k], knobDec(i))} ${knobUnit(i)}`).join(", ")}).`));
  let bed = S.n ? `Bed ${c.bed}: ${fmt(c.t_now, 0)} h on stream over ${c.n_bed} run${c.n_bed === 1 ? "" : "s"}.` : "";
  if (c.fresh_next) bed += " A fresh bed is loaded: the next run starts its clock at zero.";
  if (c.truth && c.truth.now !== null) bed += ` The virtual reactor's real activity is ${fmt(100 * c.truth.now, 0)} % (a real reactor never tells you this).`;
  else if (c.virtual === false && S.n) bed += "";
  if (S.n && c.virtual && !c.deactivation) bed += " Its catalyst does not age: set 'Activity lost per day' under Virtual reactor on the left to try ageing.";
  $("health-bed").textContent = bed;
  $("btn-check").disabled = !cr;
  $("btn-check").textContent = c.virtual ? "Do a check run (virtual)" : "Enter a check run";
  $("btn-fresh").disabled = S.n === 0;
  $("btn-fresh").textContent = c.fresh_next ? "Undo: same catalyst" : "I changed the catalyst";
  if (document.activeElement !== $("h-cost")) $("h-cost").value = c.change_cost ?? "";
  if (document.activeElement !== $("h-hours")) $("h-hours").value = c.change_hours;
  if (document.activeElement !== $("h-min")) $("h-min").value = c.min_activity;
  // ---- what the check runs show by themselves
  $("health-checks-box").hidden = !c.pairs.length;
  if (c.pairs.length) {
    const T = $("health-checks");
    T.querySelector("thead").innerHTML = "<tr><th class='first'>Check run</th><th class='first'>repeats</th><th>hours later</th><th>conversion then</th><th>conversion now</th><th title='ln(1 - conversion now) / ln(1 - conversion then)'>activity left</th></tr>";
    const tb = T.querySelector("tbody"); tb.innerHTML = "";
    c.pairs.forEach((q) => tb.append(el("tr", {}, el("td", { class: "first num" }, `run ${q.repeat}`), el("td", { class: "first num" }, `run ${q.first}`),
      el("td", { class: "num" }, fmt(q.hours, 0)), el("td", { class: "num" }, fmt(100 * q.XA_first, 1) + " %"), el("td", { class: "num" }, fmt(100 * q.XA_repeat, 1) + " %"),
      el("td", { class: "num" }, q.ratio === null ? "–" : fmt(100 * q.ratio, 0) + " %"))));
  }
  drawHealth();
}

function drawHealth() {
  const c = S.catalyst, h = A ? A.health : null, fig = $("health-fig");
  const mine = c.beds.map((b, i) => (b === c.bed ? i : -1)).filter((i) => i >= 0);      // the runs of the bed that is loaded
  const checks = c.pairs.filter((q) => q.ratio !== null && c.beds[q.repeat - 1] === c.bed && c.tos[q.first - 1] === 0)
    .map((q) => ({ t: c.tos[q.repeat - 1], a: 100 * q.ratio, q }));
  const truth = c.truth && !c.fresh_next ? mine.map((i) => ({ t: c.tos[i], a: 100 * c.truth.runs[i] })) : [];
  if (truth.length && c.truth.now !== null) truth.push({ t: c.t_now, a: 100 * c.truth.now });
  const curve = h && h.curve ? h.curve : null;
  if (!curve && !checks.length && truth.length < 2) { fig.hidden = true; return; }
  fig.hidden = false;
  const W = 520, H = 280, m = { l: 46, r: 16, t: 14, b: 38 };
  const tmax = Math.max(curve ? curve.t[curve.t.length - 1] : 0, c.t_now * 1.15, 24);
  const all = [100, c.min_activity, ...(curve ? curve.lo : []), ...checks.map((p) => p.a), ...truth.map((p) => p.a)];
  const yT = niceTicks(Math.max(0, Math.min(...all) - 5), Math.max(...all, 100)), xT = niceTicks(0, tmax, 6);
  const f = frame(W, H, m, [0, xT[xT.length - 1]], [yT[0], yT[yT.length - 1]], "hours on stream of this bed", "activity, % of a fresh bed", xT, yT);
  let s = f.s;
  const yl = f.Y(c.min_activity);
  s += `<line x1="${m.l}" x2="${W - m.r}" y1="${yl}" y2="${yl}" style="stroke:var(--bad)" stroke-width="1.5" stroke-dasharray="2 4"/><text class="halo" x="${W - m.r - 4}" y="${yl - 5}" text-anchor="end" style="fill:var(--ink-2)">change below ${fmt(c.min_activity, 0)} %</text>`;
  if (curve) {
    const k = curve.t.findIndex((t) => t > c.t_now), cut = k < 0 ? curve.t.length : k;
    s += `<path d="${band(curve.t, curve.lo, curve.hi, f.X, f.Y)}" style="fill:var(--c1)" opacity=".16"/>`;
    const pts = curve.t.map((t, i) => [f.X(t), f.Y(curve.a[i])]);
    s += `<path d="${path(pts.slice(0, Math.max(cut, 1)))}" fill="none" style="stroke:var(--c1)" stroke-width="2"/>`;
    s += `<path d="${path(pts.slice(Math.max(cut - 1, 0)))}" fill="none" style="stroke:var(--c1)" stroke-width="2" stroke-dasharray="6 4"/>`;
  }
  if (curve && curve.first_law) s += `<path d="${path(curve.t.map((t, i) => [f.X(t), f.Y(curve.first_law[i])]))}" fill="none" style="stroke:var(--c4)" stroke-width="1.5" stroke-dasharray="2 4"/>`;
  if (truth.length > 1) s += `<path d="${path(truth.map((p) => [f.X(p.t), f.Y(p.a)]))}" fill="none" style="stroke:var(--c3)" stroke-width="2"/>`;
  s += `<line x1="${f.X(c.t_now)}" x2="${f.X(c.t_now)}" y1="${m.t}" y2="${H - m.b}" style="stroke:var(--ink-3)" stroke-width="1"/><text class="halo" x="${f.X(c.t_now) + 4}" y="${m.t + 10}" style="fill:var(--ink-2)">now</text>`;
  if (h && h.change && !h.change.never) {
    const xc = f.X(h.change.best_hours);
    if (xc <= W - m.r) s += `<line x1="${xc}" x2="${xc}" y1="${m.t}" y2="${H - m.b}" style="stroke:var(--accent)" stroke-width="1.5"/><text class="halo" x="${xc - 4}" y="${H - m.b - 6}" text-anchor="end" style="fill:var(--ink-2)">best moment to change</text>`;
  }
  checks.forEach((p) => { s += `<circle cx="${f.X(p.t)}" cy="${f.Y(p.a)}" r="5" style="fill:var(--c2);stroke:var(--surface)" stroke-width="2"/>`; });
  const lg = [];
  if (curve) lg.push(`<span style="--lc:var(--c1)">the model's estimate (band = likely range)</span><span class="dash" style="--lc:var(--c1)">where it is heading</span>`);
  if (curve && curve.first_law) lg.push(`<span class="dash" style="--lc:var(--c4)">if it lost the same share every day (the other reading)</span>`);
  if (checks.length) lg.push(`<span class="dot" style="--lc:var(--c2)">a check run by itself</span>`);
  if (truth.length > 1) lg.push(`<span style="--lc:var(--c3)">the virtual reactor's real activity</span>`);
  const box = $("chart-health");
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="activity of the catalyst bed against hours on stream">${s}</svg><div class="legend">${lg.join("")}</div>`;
  const xs = curve ? curve.t : truth.map((p) => p.t);
  const near = (arr, t) => arr.reduce((b, p) => (b === null || Math.abs(p.t - t) < Math.abs(b.t - t) ? p : b), null);
  hoverLayer(box, xs.map((t) => f.X(t)), (i) => {
    const t = xs[i]; let out = `${fmt(t, 0)} h on stream`;
    if (curve) out += `<br>model ${fmt(curve.a[i], 0)} % (${fmt(curve.lo[i], 0)}–${fmt(curve.hi[i], 0)})` + (t > c.t_now ? " · projected" : "");
    if (curve && curve.first_law) out += `<br>same share every day ${fmt(curve.first_law[i], 0)} %`;
    const tr = truth.length ? near(truth, t) : null;
    if (tr && Math.abs(tr.t - t) <= (xs[1] - xs[0] || 24)) out += `<br>real ${fmt(tr.a, 0)} %`;
    const ck = checks.length ? near(checks, t) : null;
    if (ck && Math.abs(ck.t - t) <= (xs[1] - xs[0] || 24)) out += `<br>check run ${ck.q.repeat}: ${fmt(ck.a, 0)} %`;
    return out;
  });
}

async function healthCall(path, body, okText) {
  try {
    S = await api(path, body); A = null; renderAll();
    setMsg("health-msg", okText || "", "ok");
    return true;
  } catch (e) { setMsg("health-msg", e.message, "err"); return false; }
}
$("btn-check").addEventListener("click", async () => {
  const c = S.catalyst; if (!c.check_run) return;
  if (c.virtual) {
    busy(true, `Repeating run ${c.check_run.run} on the virtual reactor…`);
    const ok = await healthCall("/api/check_run", {}, `Run ${c.check_run.run} repeated as a check run. Press Get advice to see what it says about the catalyst.`);
    busy(false);
    if (ok) $("health").scrollIntoView({ behavior: "smooth", block: "nearest" });
  } else {                          // a real reactor: the settings are filled in, the operator types the GC reading
    openForm(null);
    for (let i = 0; i < 5; i++) $("r-" + S.meta.knobs[i]).value = c.check_run[S.meta.knobs[i]];
    $("r-W").value = c.check_run.W; $("r-hours").value = c.check_run.hours;
    $("run-form-title").textContent = `Check run: repeat run ${c.check_run.run}`;
    setMsg("run-msg", `These are the settings of run ${c.check_run.run}. Run them again and type the GC reading.`);
    $("runs").scrollIntoView({ behavior: "smooth", block: "start" });
  }
});
$("btn-fresh").addEventListener("click", async () => {
  if (S.catalyst.fresh_next) { await healthCall("/api/catalyst", { action: "undo" }, "Back to the same bed."); return; }
  if (!confirm("Mark a fresh bed of the same catalyst? The hours on stream start again at zero from the next run; the chemistry learned so far is kept.")) return;
  await healthCall("/api/catalyst", { action: "change" }, "Fresh bed marked. The next run you add starts its clock at zero.");
});
$("health-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  await healthCall("/api/catalyst", { change_cost: $("h-cost").value, change_hours: $("h-hours").value, min_activity: $("h-min").value },
    S.n >= 3 ? "Saved. Press Get advice to see the when-to-change rule with these numbers." : "Saved.");
});

// ------------------------------------------------------------------ what the model takes into account
const FEAT_STATE = { on: "in use", wait: "waiting", off: "not used here" };
function renderFeatures() {
  const fs = (A && A.features) || S.features || [];
  const g = $("feat-grid"); g.innerHTML = "";
  fs.forEach((f) => g.append(el("a", { class: "feat " + f.state, href: f.where, title: f.how },
    el("span", { class: "feat-top" }, el("b", {}, f.name), el("span", { class: "feat-state" }, FEAT_STATE[f.state])),
    el("span", { class: "feat-fact" }, f.fact), el("span", { class: "feat-how" }, f.how))));
  const on = fs.filter((f) => f.state === "on").length;
  $("features-count").textContent = `${on} of ${fs.length} in use`;
  const u = $("advice-uses"); u.innerHTML = "";
  if (A) {
    u.append(el("span", { class: "label" }, "Took into account"));
    fs.filter((f) => f.state === "on").forEach((f) => u.append(el("a", { class: "use", href: f.where === "#advice" ? "#features" : f.where, title: f.fact }, f.name.toLowerCase())));
    u.append(el("a", { class: "use more", href: "#features" }, "all of it →"));
  }
}

// ------------------------------------------------------------------ heat of reaction and equilibrium (the reaction card)
const HEAT_CLS = { "gives off heat": "exo", "takes in heat": "endo", "hardly any heat": "neutral" };
function rxHeat() {
  const h = RX.chk ? RX.chk.heat : null, box = $("rx-heat");
  box.hidden = !h || !h.blocks.length;
  if (box.hidden) return;
  const rev = h.blocks.filter((b) => b.reversible && b.ceiling);
  $("rx-heat-lead").textContent = rev.length
    ? `Every block gives off or takes in heat. For a block that runs both ways the heat decides which way temperature pushes its equilibrium, at ${fmt(h.P, 0)} bar with ${fmt(100 * h.y_inert, 0)} % inert in the feed here. Change a heat under 'Numbers and rate law' of the block.`
    : "Every block gives off or takes in heat. No block runs both ways here, so there is no equilibrium ceiling: the heats decide how much the bed warms up or cools. Change a heat under 'Numbers and rate law' of the block.";
  const ul = $("rx-heat-list"); ul.innerHTML = "";
  h.blocks.forEach((b) => ul.append(el("li", {}, el("span", { class: "mono" }, b.equation), el("span", { class: "heat " + HEAT_CLS[b.word] }, b.word), el("p", {}, b.sentence))));
  const fig = $("rx-heat-fig"); fig.hidden = !rev.length;
  if (!rev.length) return;
  const W = 520, H = 260, m = { l: 46, r: 70, t: 14, b: 38 };
  const xT = niceTicks(h.T_C[0], h.T_C[h.T_C.length - 1], 6), yT = [0, 20, 40, 60, 80, 100];
  const f = frame(W, H, m, [h.T_C[0], h.T_C[h.T_C.length - 1]], [0, 100], "temperature, °C", "can react at most, %", xT.filter((t) => t >= h.T_C[0] && t <= h.T_C[h.T_C.length - 1]), yT);
  let s = f.s;
  const used = [];
  rev.slice(0, 5).forEach((b, j) => {
    s += `<path d="${path(h.T_C.map((t, i) => [f.X(t), f.Y(b.ceiling[i])]))}" fill="none" style="stroke:var(--c${j + 1})" stroke-width="2"/>`;
    let y = f.Y(b.ceiling[b.ceiling.length - 1]) + 4;
    while (used.some((u) => Math.abs(u - y) < 12)) y -= 12;          // keep the labels at the line ends apart
    used.push(y);
    s += `<text x="${W - m.r + 5}" y="${y}" style="fill:var(--ink-2)">${b.equation.length <= 10 ? b.equation : "block " + b.n}</text>`;
  });
  const c = $("rx-heat-chart");
  c.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="equilibrium ceiling of the two-way blocks against temperature">${s}</svg>
    ${rev.length > 1 ? `<div class="legend">${rev.slice(0, 5).map((b, j) => `<span style="--lc:var(--c${j + 1})">${b.equation}</span>`).join("")}</div>` : ""}`;
  hoverLayer(c, h.T_C.map((t) => f.X(t)), (i) => `${fmt(h.T_C[i], 0)} °C<br>` + rev.slice(0, 5).map((b) => `${b.equation}: at most ${fmt(b.ceiling[i], 0)} %`).join("<br>"));
}

function renderAll() {
  const sj = JSON.stringify([S.settings, S.meta.names]);
  if (sj !== renderedSettings) { renderSetup(); renderedSettings = sj; }        // keeps what is being typed otherwise
  const pj = JSON.stringify(S.meta.species);
  if (pj !== renderedSpecies) { runInputs(); closeForm(); renderedSpecies = pj; }
  renderChem(); rxSync(); renderSteps();
  renderRuns(); renderAdvice(); renderTradeoff(); renderLearned(); renderHealth(); renderFeatures(); renderExplore();
  const best = S.best_idx === null ? null : S.runs[S.best_idx].profit;
  $("status").textContent = S.n === 0 ? "no runs yet" : `${S.n} run${S.n > 1 ? "s" : ""} · best ${fmt(best, 1)} / h` + (A ? " · advice ready" : "");
}
// ------------------------------------------------------------------ public demo: a guided tour (reactor_ui.py --hosted)
// Three clicks for a first-time visitor: 5 screening runs on the virtual reactor, the advice, then 5 days on autopilot.
function demoInit() {
  const h = S && S.meta && S.meta.hosted;
  ["dl-log", "dl-next"].forEach((id) => { const a = $(id); if (a) a.href = a.getAttribute("href").split("?")[0] + "?sid=" + encodeURIComponent(SID); });
  if (!h) return;
  $("demo").hidden = false;
  const foot = document.querySelector(".foot p");
  if (h.browser) {            // the browser version (web/): the same Python, running in this browser
    $("demo-t1").textContent = "under a minute; the first advice takes longest";
    $("demo-t2").textContent = "about 2 minutes";
    $("demo-note").textContent = "This demo runs entirely in your browser: nothing you type leaves your computer, and a reload starts afresh. "
      + "Simulated reactor with placeholder kinetics and prices. It is about three times slower than on a server; everything else on the page works too, "
      + "with automatic reaction searches limited to two minutes.";
    if (foot) foot.textContent = "Suggestions only: check every run against your plant's safety limits before running it. Kinetics and prices are placeholders. "
      + "This demo runs in your browser and sends nothing anywhere. For full speed, run it on your own machine (see the README).";
  } else {
    $("demo-keep").textContent = `${h.minutes} minutes`;
    if (foot) foot.textContent = "Suggestions only: check every run against your plant's safety limits before running it. Kinetics and prices are placeholders. "
      + `This is the public demo: the runs you add stay on the demo server for ${h.minutes} minutes without a visit, are seen by no one else, and are then deleted. `
      + "Do not type in confidential data; to use your own, run it on your own machine (see the README).";
  }
  const step = (n) => document.querySelectorAll("#demo .demo-steps li").forEach((li, i) => li.classList.toggle("done", i < n));
  const sync = () => step(S.n >= 10 ? 3 : (S.n >= 5 && A) ? 1 : 0);
  $("demo-go").addEventListener("click", async () => {
    try {
      if (S.n < 3) { busy(true, "Loading the 5 screening runs an operator does first, on the virtual reactor…"); S = await api("/api/example", { seed: +$("s-seed").value || 0 }); A = null; renderAll(); busy(false); }
      await advise();
      sync();
      $("advice").scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (e) { busy(false); setMsg("demo-msg", e.message, "err"); }
  });
  $("demo-auto").addEventListener("click", async () => {
    if (S.n < 3) { setMsg("demo-msg", "Press step 1 first.", "err"); return; }
    $("advice").scrollIntoView({ behavior: "smooth", block: "start" });
    await simulateDays(5);
    sync();
    setMsg("demo-msg", `${S.n} runs so far. The green row in Your runs is the best so far; "What the model learned" shows the chemistry the AI worked out. Press it again for 5 more days.`, "ok");
  });
  $("demo-hide").addEventListener("click", () => { $("demo").hidden = true; });
  sync();
}
(async function init() {
  try {
    S = await api("/api/state");
    if (S.analysis_ready) { try { A = (await api("/api/analysis")).analysis; } catch (e) { A = null; } }
    renderAll();
    demoInit();
  } catch (e) { $("status").textContent = "cannot reach the server: " + e.message; }
  rxInit();
  finderInit();
  builderInit();
})();

// ------------------------------------------------------------------ mechanism builder (smart/mechanisms.py)
const B = { lib: null, rows: [], feedA: "", feedB: "", product: "", unmeasured: [], formulas: "", saved: [], src: "example", upload: null, poll: null, job: null, checked: null, result: null, analysis: null, next: null };
const B_OPTS = {   // which option fields each mechanism type shows
  power_law: ["orders", "dH", "dS"], lh: ["adsorb", "sites", "dH", "dS"], lh_dissociative: ["dissociative", "adsorb", "sites"],
  eley_rideal: ["adsorb", "dH", "dS"], mvk: ["n_ox"], zero_order: [], elementary: ["dH", "dS"],
};
const B_OPT_LABEL = { orders: "orders (A=1, B=0)", adsorb: "gases on the sites", sites: "sites m", dissociative: "gas that splits", n_ox: "order in oxidant", dH: "ΔH J/mol (fix K)", dS: "ΔS J/mol/K" };
const B_OPT_HINT = { orders: "default: coefficients", adsorb: "default: all", sites: "auto", dissociative: "2nd reactant", n_ox: "0.5", dH: "blank: fitted", dS: "blank: fitted" };
function bBlank(type = "power_law") { return { lhs: "", arrow: "->", rhs: "", type, orders: "", adsorb: "", sites: "", dissociative: "", n_ox: "", dH: "", dS: "" }; }
function bRow(r, i) {
  const tr = el("tr", { class: r.type === "elementary" ? "b-step" : "" });
  const inp = (key, ph, w) => el("input", { type: "text", value: r[key] ?? "", placeholder: ph, spellcheck: "false", "aria-label": `${key} of reaction ${i + 1}`,
    oninput: (ev) => { B.rows[i][key] = ev.target.value; bDirty(); }, ...(w ? { style: `width:${w}` } : {}) });
  const arrow = el("select", { "aria-label": `direction of reaction ${i + 1}`, onchange: (ev) => { B.rows[i].arrow = ev.target.value; bDirty(); } },
    el("option", { value: "->", title: "one way" }, "→"), el("option", { value: "<=>", title: "both ways (reversible)" }, "⇌"));
  arrow.title = "→ one way, ⇌ both ways";
  arrow.value = r.arrow;
  const type = el("select", { "aria-label": `mechanism of reaction ${i + 1}`, onchange: (ev) => { B.rows[i].type = ev.target.value; bRender(); bDirty(); } },
    ...B.lib.types.map((t) => el("option", { value: t.key, title: t.formula }, t.label)));
  type.value = r.type;
  const t = B.lib.types.find((x) => x.key === r.type);
  const opts = el("div", { class: "b-opts" });
  for (const k of B_OPTS[r.type] || []) {
    if ((k === "dH" || k === "dS") && r.arrow !== "<=>") continue;
    opts.append(el("label", {}, B_OPT_LABEL[k], el("input", { type: "text", value: r[k] ?? "", placeholder: B_OPT_HINT[k], spellcheck: "false",
      oninput: (ev) => { B.rows[i][k] = ev.target.value; bDirty(); } })));
  }
  if (!opts.children.length) opts.append(el("span", { class: "hint" }, "no options"));
  tr.append(el("td", { class: "first b-idx" }, String(i + 1)),
    el("td", { class: "first" }, inp("lhs", r.type === "elementary" ? "A + *" : "A + B")),
    el("td", { class: "first b-arrow" }, arrow),
    el("td", { class: "first" }, inp("rhs", r.type === "elementary" ? "A*" : "C")),
    el("td", { class: "first" }, type, el("div", { class: "src mono", title: t ? t.when : "" }, t ? t.formula : "")),
    el("td", { class: "first" }, opts),
    el("td", {}, el("button", { type: "button", class: "row-btn", title: "move up", "aria-label": `move reaction ${i + 1} up`, onclick: () => { if (i > 0) { [B.rows[i - 1], B.rows[i]] = [B.rows[i], B.rows[i - 1]]; bRender(); bDirty(); } } }, "↑"),
      el("button", { type: "button", class: "row-btn", title: "remove", "aria-label": `remove reaction ${i + 1}`, onclick: () => { B.rows.splice(i, 1); bRender(); bDirty(); } }, "✕")));
  return tr;
}
function bRender() {
  const tb = $("b-rows").querySelector("tbody"); tb.innerHTML = "";
  B.rows.forEach((r, i) => tb.append(bRow(r, i)));
  if (!B.rows.length) tb.append(el("tr", {}, el("td", { class: "first hint", colspan: "7" }, "No reactions yet: add one, or start from a template.")));
}
function bDirty() { $("b-checked").hidden = true; B.checked = null; setMsg("b-msg", ""); }
function bMech(name) {
  return { name: name || $("b-name").value || "my mechanism", reactions: B.rows, feed_A: B.feedA, feed_B: B.feedB, product: B.product, unmeasured: B.unmeasured, formulas: B.formulas };
}
function bLoad(mech) {
  B.rows = mech.reactions.map((r) => ({ ...bBlank(r.type), ...r, n_ox: r.type === "mvk" && r.n_ox !== 0.5 ? r.n_ox : "" }));
  B.feedA = mech.feed_A || ""; B.feedB = mech.feed_B || ""; B.product = mech.product || ""; B.unmeasured = mech.unmeasured || [];
  B.formulas = mech.formulas || ""; $("b-formulas").value = B.formulas;
  if (mech.name) $("b-name").value = mech.name;
  bRender(); bDirty();
}
async function bCheck() {
  try {
    const c = (await api("/api/mech/check", { mechanism: bMech() })).check;
    B.checked = c; B.feedA = c.feed_A; B.feedB = c.feed_B; B.product = c.product;
    $("b-checked").hidden = false;
    const gases = c.species.filter((s) => !s.surface && s.name !== "I").map((s) => s.name);
    const fill = (id, list, cur, none) => { const s = $(id); s.innerHTML = ""; if (none) s.append(el("option", { value: "none" }, "nothing (MFC B off)")); list.forEach((g) => s.append(el("option", { value: g }, g))); s.value = cur || (none ? "none" : list[0]); };
    fill("b-feedA", gases, c.feed_A); fill("b-feedB", gases, c.feed_B, true); fill("b-product", gases, c.product);
    const T = $("b-species");
    T.querySelector("thead").innerHTML = ""; T.querySelector("thead").append(el("tr", {}, ...["Species", "What it is", "GC sees it"].map((h) => el("th", { class: "first" }, h))));
    const tb = T.querySelector("tbody"); tb.innerHTML = "";
    for (const s of c.species) {
      const cell = s.surface || s.name === "I" ? el("span", { class: "hint" }, s.surface ? "no (on the catalyst)" : "yes (internal standard)")
        : el("input", { type: "checkbox", ...(s.measured ? { checked: "" } : {}), "aria-label": `GC sees ${s.name}`,
          onchange: (ev) => { B.unmeasured = B.unmeasured.filter((x) => x !== s.name); if (!ev.target.checked) B.unmeasured.push(s.name); } });
      tb.append(el("tr", {}, el("td", { class: "first mono" }, s.name), el("td", { class: "first" }, s.role), el("td", { class: "first" }, cell)));
    }
    const ol = $("b-laws"); ol.innerHTML = "";
    c.reactions.forEach((r) => ol.append(el("li", {}, el("span", { class: "mono" }, r.equation), el("span", { class: "hint" }, `  ${r.label}`), el("div", { class: "src" }, r.rate_law))));
    const w = $("b-warn"); w.innerHTML = "";
    c.warnings.forEach((x) => w.append(el("li", {}, x)));
    if (c.balanced && c.balanced.length) w.append(el("li", {}, `Element balance checked: reaction(s) ${c.balanced.join(", ")} balance.`));
    w.append(el("li", { class: "hint" }, `${c.n_params} numbers to fit: ${c.params.join(", ")}.`));
    setMsg("b-msg", "The mechanism reads correctly.", "ok");
  } catch (e) { $("b-checked").hidden = true; setMsg("b-msg", e.message, "err"); }
}
function bKnobs() {
  const K = $("b-knobs"); K.innerHTML = "";
  const def = [["P", "Pressure", "bar", 10], ["VA", "Flow MFC A", "mL/min", 20], ["VB", "Flow MFC B", "mL/min", 20], ["VI", "Inert flow", "mL/min", 10], ["T", "Temperature", "°C", 330]];
  def.forEach(([k, n, u, v]) => K.append(el("label", {}, `${n} `, el("span", { class: "unit" }, u), el("input", { type: "number", step: "any", id: "b-k-" + k, value: String(v) }))));
}
async function bPreview() {
  try {
    const knobs = {}; ["P", "VA", "VB", "VI", "T"].forEach((k) => { knobs[k] = +$("b-k-" + k).value; });
    const p = (await api("/api/mech/preview", { mechanism: bMech(), knobs })).preview;
    const body = $("b-prev-body"); body.innerHTML = "";
    body.append(el("p", {}, `Conversion of ${B.feedA}: ${fmt(p.conversion, 1)} %`));
    body.append(el("p", { class: "mono" }, "Outlet (mol-%): " + p.gas.map((g) => `${g.name} ${fmt(g.y, 2)}${g.measured ? "" : " (GC cannot see)"}`).join(" · ")));
    if (p.surface.length) body.append(el("p", { class: "mono" }, "Catalyst surface at the outlet (fraction of sites): " + p.surface.map((s) => `${s.name === "*" ? "free" : s.name} ${fmt(s.theta, 3)}`).join(" · ")));
    setMsg("b-prev-msg", "");
  } catch (e) { setMsg("b-prev-msg", e.message, "err"); }
}
function bRenderSaved() {
  const box = $("b-saved"); box.innerHTML = "";
  if (!B.saved.length) { box.append(el("p", { class: "hint" }, "No mechanisms saved yet: check one above and press Save, or load an example's candidates.")); return; }
  B.saved.forEach((m, i) => box.append(el("div", { class: "b-item" },
    el("b", {}, m.name), el("span", { class: "mono" }, m.reactions.map((r) => `${r.lhs} ${r.arrow === "<=>" ? "⇌" : "→"} ${r.rhs} [${r.type}]`).join(";  ")),
    el("button", { type: "button", class: "row-btn", title: "edit", "aria-label": `edit ${m.name}`, onclick: () => { bLoad(m); $("builder").scrollIntoView(); } }, "✎"),
    el("button", { type: "button", class: "row-btn", title: "remove", "aria-label": `remove ${m.name}`, onclick: () => { B.saved.splice(i, 1); bRenderSaved(); } }, "✕"))));
}
function bShowExample() {
  const e = B.lib.examples.find((x) => x.file === $("b-example").value);
  if (!e) return;
  $("b-example-text").textContent = e.text;
  $("b-example-dl").href = "/examples/mechanisms/" + e.file; $("b-example-dl").setAttribute("download", e.file);
}
async function bRank() {
  try {
    const b = { mechanisms: B.saved, source: B.src };
    if (B.src === "example") b.example = $("b-example").value;
    if (B.src === "upload") { if (!B.upload) throw new Error("choose a CSV file first"); b.text = B.upload.text; b.name = B.upload.name; }
    setMsg("b-rank-msg", "");
    bRenderJob((await api("/api/mech/start", b)).job); bPoll();
  } catch (e) { setMsg("b-rank-msg", e.message, "err"); }
}
function bPoll() {
  if (B.poll) return;
  B.poll = setInterval(async () => {
    try { const j = (await api("/api/mech/status")).job; bRenderJob(j); if (!j || j.status !== "running") { clearInterval(B.poll); B.poll = null; } }
    catch (e) { clearInterval(B.poll); B.poll = null; setMsg("b-rank-msg", e.message, "err"); }
  }, 1000);
}
function bRenderJob(j) {
  const prev = B.job; B.job = j;
  const running = !!j && j.status === "running";
  $("b-progress").hidden = !running; $("b-rank").disabled = running;
  if (!j) return;
  if (running) {
    $("b-prog-title").textContent = `Fitting ${j.total} mechanism(s) · ${j.label} (${j.n_runs} runs) · ${fmt(j.elapsed, 0)} s` + (j.stopping ? " · stopping…" : "");
    const lg = $("b-log"); lg.innerHTML = ""; j.log.forEach((l) => lg.append(el("li", {}, el("span", { class: "src" }, `${fmt(l.t, 0)} s `), l.msg)));
    return;
  }
  if (j.status === "done") { if (!prev || prev.id !== j.id || prev.status !== "done") bResult(j.result); setMsg("b-rank-msg", `Done in ${fmt(j.elapsed, 0)} s.`, "ok"); }
  else setMsg("b-rank-msg", j.error || j.status, j.status === "error" ? "err" : "");
}
function bResult(R) {
  B.result = R; B.analysis = null; B.next = null;
  $("b-next-body").innerHTML = ""; $("b-analysis").hidden = true; $("b-an-body").innerHTML = "";
  $("b-result").hidden = false;
  const T = $("b-table");
  T.querySelector("thead").innerHTML = "";
  T.querySelector("thead").append(el("tr", {}, ...["#", "Mechanism", "Rate laws", "Typical miss (× GC noise)", "Worst species", "Parameters", "BIC difference", "Evidence weight", "Verdict", ""].map((h, k) => el("th", { class: k < 3 || k >= 8 ? "first" : "" }, h))));
  const tb = T.querySelector("tbody"); tb.innerHTML = "";
  R.fits.forEach((f, k) => {
    const laws = el("td", { class: "first mono f-eq-cell" }); f.rate_laws.forEach((l, j) => laws.append(el("div", {}, `${f.equations[j]}:  ${l}`)));
    const worst = Object.entries(f.miss).sort((a, b) => b[1] - a[1])[0] || ["–", null];
    tb.append(el("tr", { class: k === 0 ? "best" : "" }, el("td", { class: "first num" }, String(k + 1)), el("td", { class: "first" }, f.name), laws,
      el("td", { class: "num" }, fmt(f.x_noise, 2)), el("td", { class: "num" }, `${worst[0]} ${fmt(worst[1], 1)}`), el("td", { class: "num" }, String(f.n_params)),
      el("td", { class: "num" }, k === 0 ? "0 (best)" : (f.delta_bic > 1e4 ? f.delta_bic.toExponential(1) : fmt(f.delta_bic, 1))),
      el("td", { class: "num" }, fmt(100 * f.weight, 1) + " %"), el("td", { class: "first" }, f.verdict),
      el("td", { class: "first" }, el("button", { type: "button", class: "btn small", onclick: () => bOpenAnalysis(f.name) }, "Analyse"),
        el("button", { type: "button", class: "btn ghost small", title: "load this mechanism into the builder above", onclick: () => { bLoad({ ...f.mechanism, name: f.name }); $("builder").scrollIntoView(); } }, "Edit"))));
  });
  const best = R.fits[0], P = $("b-params");
  P.querySelector("thead").innerHTML = ""; P.querySelector("thead").append(el("tr", {}, ...["Parameter", "Value", "Range (±1 sd)", "Unit"].map((h, k) => el("th", { class: k === 0 || k === 3 ? "first" : "" }, h))));
  const pb = P.querySelector("tbody"); pb.innerHTML = "";
  const g = (v) => (v === null || v === undefined ? "–" : Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-2 && v !== 0) ? Number(v).toExponential(2) : fmt(v, 2));
  best.table.forEach((r) => pb.append(el("tr", {}, el("td", { class: "first mono" }, r.name), el("td", { class: "num" }, g(r.value)), el("td", { class: "num" }, `${g(Math.min(r.lo, r.hi))} – ${g(Math.max(r.lo, r.hi))}`), el("td", { class: "first" }, r.unit))));
  parityChart($("chart-b-parity"), best.parity);
}
function bOpenAnalysis(name) {
  B.anName = name;
  $("b-analysis").hidden = false; $("b-an-title").textContent = `What '${name}' says at a set point`; $("b-an-body").innerHTML = "";
  const K = $("b-a-knobs");
  if (!K.children.length) {
    [["P", "Pressure", "bar", 10], ["VA", "Flow MFC A", "mL/min", 20], ["VB", "Flow MFC B", "mL/min", 20], ["VI", "Inert flow", "mL/min", 10], ["T", "Temperature", "°C", 330]]
      .forEach(([k, n, u, v]) => K.append(el("label", {}, `${n} `, el("span", { class: "unit" }, u), el("input", { type: "number", step: "any", id: "b-a-" + k, value: String(v) }))));
  }
  $("b-analysis").scrollIntoView({ block: "nearest" });
  bAnalyse();
}
function bBar(v) { if (v === null || v === undefined) return ""; const w = Math.min(Math.abs(v), 1) * 80; return el("span", { class: "b-bar" + (v < 0 ? " neg" : ""), style: `width:${w}px` }); }
async function bAnalyse() {
  try {
    const knobs = {}; ["P", "VA", "VB", "VI", "T"].forEach((k) => { knobs[k] = +$("b-a-" + k).value; });
    setMsg("b-an-msg", "working…");
    const a = (await api("/api/mech/analyse", { name: B.anName, knobs })).analysis;
    B.analysis = { ...a, knobs };
    setMsg("b-an-msg", "");
    const body = $("b-an-body"); body.innerHTML = "";
    const tab = (head, rows) => el("table", {}, el("thead", {}, el("tr", {}, ...head.map((h) => el("th", {}, h)))), el("tbody", {}, ...rows.map((r) => el("tr", {}, ...r.map((c) => el("td", {}, c))))));
    const g = (v, k = 2) => (v === null || v === undefined ? "–" : fmt(v, k));
    const grid = el("div", { class: "b-an-grid" });
    grid.append(el("div", {}, el("h4", {}, "At the outlet"),
      el("p", {}, `Conversion of ${a.feed_A} ${g(a.outlet.conversion, 1)} % · selectivity to ${a.product} ${g(a.outlet.selectivity, 1)} % · yield ${g(a.outlet.yield_, 1)} %`),
      el("p", { class: "mono" }, Object.entries(a.outlet.y).map(([s, v]) => `${s} ${g(v, 2)}`).join(" · ") + "  (mol-%)"),
      el("p", { class: "hint" }, "Selectivity and yield are molar: moles of product per mole of A converted / fed.")));
    grid.append(el("div", {}, el("h4", {}, "Apparent reaction orders (mid-bed)"),
      tab(["gas", `${a.feed_A} used`, `${a.product} made`], a.orders.map((o) => [o.species, g(o.A), g(o.product)])),
      el("p", {}, `Apparent activation energy: ${a.feed_A} used ${g(a.Ea_app.A, 0)} kJ/mol, ${a.product} made ${g(a.Ea_app.product, 0)} kJ/mol`),
      el("p", { class: "hint" }, "What a partial-pressure series and an Arrhenius plot would measure here. A negative order: that gas crowds the sites.")));
    const top = [...a.control].sort((x, y) => Math.abs(y.product ?? 0) - Math.abs(x.product ?? 0))[0];
    grid.append(el("div", { class: "wide" }, el("h4", {}, "Which step controls the rate"),
      tab(["rate constant", "reaction", `${a.product} rate`, "outlet yield"], a.control.map((c) => [c.constant, c.reaction, el("span", {}, g(c.product), bBar(c.product)), el("span", {}, g(c.yield), bBar(c.yield))])),
      el("p", { class: "b-verdict" }, top ? `Bottleneck for ${a.product}: ${top.constant} (${top.reaction}).` : ""),
      el("p", { class: "hint" }, "Degree of rate control: 1 = making this step faster speeds the product up one-for-one, 0 = irrelevant, negative = it works against the product. 'Outlet yield' is the same for the whole bed.")));
    if (a.equilibrium.length) grid.append(el("div", {}, el("h4", {}, "How close each reversible step is to equilibrium"),
      tab(["reaction", "Q/K", ""], a.equilibrium.map((e) => [e.reaction, g(e.Q_over_K, 3), e.state])),
      el("p", { class: "hint" }, "Q/K near 1: the step is fast and balanced (it does not limit). Near 0: it runs one way and can limit.")));
    if (a.coverages.length) grid.append(el("div", {}, el("h4", {}, "The catalyst surface"),
      tab(["species", "mid-bed", "outlet"], a.coverages.map((c) => [c.name === "*" ? "free sites" : c.name, g(c.mid, 3), g(c.outlet, 3)])),
      el("p", { class: "b-verdict" }, `Most abundant surface species: ${a.masi === "*" ? "free sites (a bare surface)" : a.masi}.`)));
    body.append(grid);
  } catch (e) { setMsg("b-an-msg", e.message, "err"); }
}
async function bNext(wide) {
  try {
    setMsg("b-next-msg", "searching…");
    const n = (await api("/api/mech/next_run", { wide })).next_run;
    B.next = n;
    setMsg("b-next-msg", "");
    const body = $("b-next-body"); body.innerHTML = "";
    const r = n.run;
    body.append(el("p", { class: "mono" }, `P ${fmt(r.P, 1)} bar · MFC A ${fmt(r.VA, 1)} · MFC B ${fmt(r.VB, 1)} · inert ${fmt(r.VI, 1)} mL/min · ${fmt(r.T_C, 0)} °C · ${fmt(r.wcat, 2)} g`));
    body.append(el("p", {}, n.message));
    const T = el("table", { class: "runs-table" });
    T.append(el("thead", {}, el("tr", {}, el("th", { class: "first" }, "predicted GC (mol-%)"), ...n.species.map((s) => el("th", {}, s)))));
    const tb = el("tbody"); n.mechanisms.forEach((m, k) => tb.append(el("tr", {}, el("td", { class: "first" }, m), ...n.species.map((s) => el("td", { class: "num" }, fmt(n.predicted[k][s], 2))))));
    T.append(tb); body.append(el("div", { class: "table-wrap" }, T));
  } catch (e) { setMsg("b-next-msg", e.message, "err"); }
}
function bReport() {
  const R = B.result; if (!R) return;
  const L = [];
  L.push(`# Mechanism comparison`, "", `Fitted to ${R.n_runs} runs (${B.job ? B.job.label : ""}). Misses are in units of the GC noise; a right mechanism misses by about 0.5–1.`, "");
  L.push("| # | Mechanism | Typical miss | Parameters | BIC difference | Evidence weight | Verdict |", "|---|---|---|---|---|---|---|");
  R.fits.forEach((f, k) => L.push(`| ${k + 1} | ${f.name} | ${fmt(f.x_noise, 2)} | ${f.n_params} | ${fmt(f.delta_bic, 1)} | ${fmt(100 * f.weight, 1)} % | ${f.verdict} |`));
  for (const f of R.fits) {
    L.push("", `## ${f.name}`, "", "Reactions and rate laws:", "");
    f.equations.forEach((e, j) => L.push(`- \`${e}\`: \`${f.rate_laws[j]}\``));
    L.push("", "| Parameter | Value | Range (±1 sd) | Unit |", "|---|---|---|---|");
    f.table.forEach((r) => L.push(`| ${r.name} | ${Number(r.value).toPrecision(3)} | ${Number(Math.min(r.lo, r.hi)).toPrecision(3)} – ${Number(Math.max(r.lo, r.hi)).toPrecision(3)} | ${r.unit} |`));
    L.push("", "Miss per gas (× GC noise): " + Object.entries(f.miss).map(([s, v]) => `${s} ${fmt(v, 2)}`).join(", "));
  }
  const a = B.analysis;
  if (a) {
    L.push("", `## Rate analysis of '${a.name}'`, "", `Set point: ${a.knobs.P} bar, MFC A ${a.knobs.VA}, MFC B ${a.knobs.VB}, inert ${a.knobs.VI} mL/min, ${a.knobs.T} °C.`, "");
    L.push(`Conversion of ${a.feed_A} ${fmt(a.outlet.conversion, 1)} %, selectivity to ${a.product} ${fmt(a.outlet.selectivity, 1)} % (molar).`, "");
    L.push("| Gas | Order (" + a.feed_A + " used) | Order (" + a.product + " made) |", "|---|---|---|");
    a.orders.forEach((o) => L.push(`| ${o.species} | ${fmt(o.A, 2)} | ${fmt(o.product, 2)} |`));
    L.push("", `Apparent activation energy: ${fmt(a.Ea_app.A, 0)} kJ/mol (${a.feed_A} used), ${fmt(a.Ea_app.product, 0)} kJ/mol (${a.product} made).`, "");
    L.push("| Rate constant | Reaction | Degree of rate control | Outlet-yield sensitivity |", "|---|---|---|---|");
    a.control.forEach((c) => L.push(`| ${c.constant} | \`${c.reaction}\` | ${fmt(c.product, 2)} | ${fmt(c.yield, 2)} |`));
    if (a.equilibrium.length) { L.push("", "| Reversible step | Q/K | |", "|---|---|---|"); a.equilibrium.forEach((e) => L.push(`| \`${e.reaction}\` | ${fmt(e.Q_over_K, 3)} | ${e.state} |`)); }
    if (a.coverages.length) L.push("", "Surface coverages (mid-bed): " + a.coverages.map((c) => `${c.name === "*" ? "free" : c.name} ${fmt(c.mid, 3)}`).join(", ") + `. Most abundant: ${a.masi}.`);
  }
  const n = B.next;
  if (n) {
    const r = n.run;
    L.push("", "## Suggested next run", "", `${r.P} bar, MFC A ${r.VA}, MFC B ${r.VB}, inert ${r.VI} mL/min, ${r.T_C} °C, ${r.wcat} g. ${n.message}`);
  }
  L.push("", "_Made with the mechanism builder of the reactor twin. Kinetic numbers are placeholders until fitted to real data._");
  const blob = new Blob([L.join("\n")], { type: "text/markdown" });
  const aEl = el("a", { href: URL.createObjectURL(blob), download: "mechanism-report.md" }); document.body.append(aEl); aEl.click(); aEl.remove();
}
async function builderInit() {
  try { B.lib = await api("/api/mech/library"); } catch (e) { setMsg("b-msg", "the mechanism builder is not available: " + e.message, "err"); return; }
  const ts = $("b-template");
  B.lib.templates.forEach((t) => ts.append(el("option", { value: t.key }, t.name)));
  ts.addEventListener("change", () => { const t = B.lib.templates.find((x) => x.key === ts.value); $("b-template-text").textContent = t ? t.about : ""; if (t) bLoad(t.mechanism); });
  const types = $("b-types");
  B.lib.types.forEach((t) => types.append(el("div", {}, el("b", {}, t.label), el("span", { class: "mono" }, t.formula), t.when, el("span", { class: "src" }, " Fitted: " + t.params))));
  const ex = $("b-example"); B.lib.examples.forEach((e) => ex.append(el("option", { value: e.file }, e.title)));
  ex.addEventListener("change", bShowExample); bShowExample();
  $("b-add").addEventListener("click", () => { B.rows.push(bBlank()); bRender(); bDirty(); });
  $("b-add-step").addEventListener("click", () => { B.rows.push({ ...bBlank("elementary"), arrow: "<=>" }); bRender(); bDirty(); });
  $("b-clear").addEventListener("click", () => { B.rows = []; B.feedA = B.feedB = B.product = B.formulas = ""; B.unmeasured = []; $("b-formulas").value = ""; bRender(); bDirty(); });
  $("b-formulas").addEventListener("input", (ev) => { B.formulas = ev.target.value; bDirty(); });
  $("b-report").addEventListener("click", bReport);
  $("b-next-in").addEventListener("click", () => bNext(false));
  $("b-next-wide").addEventListener("click", () => bNext(true));
  $("b-an-go").addEventListener("click", bAnalyse);
  $("b-check").addEventListener("click", bCheck);
  $("b-feedA").addEventListener("change", (ev) => { B.feedA = ev.target.value; bCheck(); });
  $("b-feedB").addEventListener("change", (ev) => { B.feedB = ev.target.value; bCheck(); });
  $("b-product").addEventListener("change", (ev) => { B.product = ev.target.value; bCheck(); });
  $("b-preview").addEventListener("click", bPreview);
  $("b-save").addEventListener("click", () => {
    if (!B.checked) { setMsg("b-msg", "check the mechanism first", "err"); return; }
    const m = JSON.parse(JSON.stringify(bMech()));
    const i = B.saved.findIndex((x) => x.name === m.name); if (i >= 0) B.saved[i] = m; else B.saved.push(m);
    bRenderSaved(); setMsg("b-msg", `Saved '${m.name}' to the comparison list.`, "ok");
  });
  $("b-load-ex").addEventListener("click", () => { const e = B.lib.examples.find((x) => x.file === $("b-example").value); if (!e) return; e.candidates.forEach((c) => { const i = B.saved.findIndex((x) => x.name === c.name); const m = { ...c.mechanism, name: c.name }; if (i >= 0) B.saved[i] = m; else B.saved.push(m); }); bRenderSaved(); });
  document.querySelectorAll(".b-src .seg-btn").forEach((b) => b.addEventListener("click", () => {
    B.src = b.dataset.bsrc; document.querySelectorAll(".b-src .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
    ["example", "upload", "runs"].forEach((k) => { $("b-src-" + k).hidden = k !== B.src; });
  }));
  $("b-file").addEventListener("change", async (ev) => { const f = ev.target.files[0]; if (!f) return; B.upload = { name: f.name, text: await f.text() }; $("b-file-name").textContent = `${f.name} (${B.upload.text.split(/\r?\n/).filter((l) => l.trim()).length - 1} runs)`; });
  $("b-rank").addEventListener("click", bRank);
  $("b-stop").addEventListener("click", async () => { try { bRenderJob((await api("/api/mech/stop", {})).job); } catch (e) { setMsg("b-rank-msg", e.message, "err"); } });
  bKnobs(); bRender(); bRenderSaved();
}

// ------------------------------------------------------------------ your reaction: building blocks (smart/blocks.py)
const RX = { lib: null, net: null, chk: null, synced: null, pick: [], gives: "wanted", existing: "", rel: "", rev: false, outlet: true, open: null, more: {} };
const rxClone = (o) => JSON.parse(JSON.stringify(o));
const rxCore = (n) => JSON.stringify([n.blocks, n.species]);
const rxEq = (reacts, gives, rel, rev) => {
  const side = (a) => { const c = {}; a.forEach((x) => { c[x] = (c[x] || 0) + 1; }); return Object.entries(c).map(([k, v]) => (v > 1 ? v + " " : "") + k).join(" + "); };
  return `${side(reacts) || "…"} ${rev ? "⇌" : "→"} ${side([gives].concat(rel ? [rel] : [])) || "…"}`;
};
function rxInUse() { return !!(S && RX.net && rxCore(RX.net) === rxCore(S.meta.network)); }

async function rxSet(net, okText) {
  try {
    const c = (await api("/api/blocks/check", { network: net })).check;
    RX.chk = c; RX.net = c.network;
    setMsg("rx-msg", okText || "", okText ? "ok" : undefined);
    rxRender();
    return true;
  } catch (e) { setMsg("rx-msg", e.message, "err"); return false; }
}
function rxTidy(net) {            // drop the switches of species no block gives any more
  const made = new Set(net.blocks.map((b) => b.gives));
  for (const k of Object.keys(net.species || {})) if (!made.has(k)) delete net.species[k];
  return net;
}

// ---- the diagram: species in columns by how many steps they are from the feeds, one junction per block
function rxDiagram(c) {
  if (!c.blocks.length) return `<p class="hint rx-empty-fig">The diagram appears with the first block.</p>`;
  const depth = { A: 0, B: 0 };
  let moved = true;
  while (moved) {
    moved = false;
    for (const b of c.blocks) if (!(b.gives in depth) && b.reacts.every((s) => s in depth)) { depth[b.gives] = Math.max(...b.reacts.map((s) => depth[s])) + 1; moved = true; }
  }
  const names = c.species.map((s) => s.name).filter((n) => n in depth);
  const cols = [];
  names.forEach((n) => { (cols[depth[n]] = cols[depth[n]] || []).push(n); });
  const nCol = cols.length, NW = 62, NH = 38, GY = 62;
  const W = Math.max(560, 170 * (nCol - 1) + 2 * NW + 120), maxRows = Math.max(...cols.map((a) => (a || []).length));
  const H = Math.max(170, GY * maxRows + 56);
  const pos = {};
  const place = (arr, d) => arr.forEach((n, k) => { pos[n] = { x: 70 + d * ((W - 140) / Math.max(nCol - 1, 1)), y: H / 2 + (k - (arr.length - 1) / 2) * GY }; });
  place(cols[0], 0);
  for (let d = 1; d < nCol; d++) {              // order a column by where its makers sit, to keep lines from crossing
    const score = (n) => { const b = c.blocks.find((q) => q.gives === n && q.reacts.every((s) => pos[s])); return b ? b.reacts.reduce((a, s) => a + pos[s].y, 0) / b.reacts.length : H / 2; };
    place((cols[d] || []).slice().sort((a, b) => score(a) - score(b)), d);
  }
  const role = Object.fromEntries(c.species.map((s) => [s.name, s]));
  let edges = "", nodes = "";
  const taken = [];
  c.blocks.forEach((b) => {
    if (!b.runs || !pos[b.gives]) return;
    const R = [...new Set(b.reacts)], P = pos[b.gives];
    const rx = Math.max(...R.map((s) => pos[s].x)), ry = R.reduce((a, s) => a + pos[s].y, 0) / R.length;
    let jx = (rx + P.x) / 2, jy = (ry + P.y) / 2;
    if (Math.abs(P.x - rx) < 1) jx = rx + 92;                               // same column: bow out to the right
    else if (P.x < rx) { jx = (rx + P.x) / 2; jy = Math.max(ry, P.y) + 46; }  // back toward the feeds: go below
    while (taken.some((t) => Math.abs(t[0] - jx) < 26 && Math.abs(t[1] - jy) < 22)) jy += 24;
    taken.push([jx, jy]);
    const cls = `rx-edge ${role[b.gives].role}`;
    for (const s of R) {
      const p = pos[s], x1 = p.x + (jx >= p.x ? NW / 2 : -NW / 2), mx = (x1 + jx) / 2;
      edges += `<path class="${cls}" d="M${x1} ${p.y} C${mx} ${p.y} ${mx} ${jy} ${jx} ${jy}"/>`;
      if (b.reacts.filter((q) => q === s).length === 2) edges += `<text class="rx-two" x="${x1 + (jx >= p.x ? 8 : -8)}" y="${p.y - 6}" text-anchor="middle">2</text>`;
    }
    const x2 = P.x + (jx <= P.x ? -NW / 2 - 3 : NW / 2 + 3), mx2 = (jx + x2) / 2;
    edges += `<path class="${cls}" marker-end="url(#rx-arrow)" ${b.reversible ? 'marker-start="url(#rx-arrow-back)"' : ""} d="M${jx} ${jy} C${mx2} ${jy} ${mx2} ${P.y} ${x2} ${P.y}"/>`;
    if (b.releases && pos[b.releases]) {
      const q = pos[b.releases], below = Math.max(jy, q.y) + 44;
      edges += `<path class="rx-edge free" marker-end="url(#rx-arrow)" d="M${jx} ${jy} Q${(jx + q.x) / 2} ${below} ${q.x + (jx >= q.x ? NW / 2 + 3 : -NW / 2 - 3)} ${q.y + 6}"/>`;
    }
    edges += `<circle class="rx-junction" cx="${jx}" cy="${jy}" r="10"/><text class="rx-jn" x="${jx}" y="${jy + 4}" text-anchor="middle">${b.n}</text>`;
  });
  for (const n of names) {
    const p = pos[n], s = role[n];
    nodes += `<g class="rx-node ${s.role}${s.outlet ? "" : " hidden-x"}"><rect x="${p.x - NW / 2}" y="${p.y - NH / 2}" width="${NW}" height="${NH}" rx="9"/>`
      + `<text class="rx-name" x="${p.x}" y="${p.y + (s.role === "feed" ? 5 : 1)}" text-anchor="middle">${n}</text>`
      + (s.role === "feed" ? "" : `<text class="rx-formula" x="${p.x}" y="${p.y + 14}" text-anchor="middle">${s.formula}</text>`) + `</g>`;
  }
  const lowest = Math.max(H, ...taken.map((t) => t[1] + 60));
  return `<svg viewBox="0 0 ${W} ${lowest}" preserveAspectRatio="xMidYMid meet"><defs>`
    + `<marker id="rx-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z"/></marker>`
    + `<marker id="rx-arrow-back" viewBox="0 0 10 10" refX="1" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M10 0L0 5L10 10z"/></marker>`
    + `</defs>${edges}${nodes}</svg>`;
}

function rxRender() {
  const c = RX.chk; if (!c || !S) return;
  const net = RX.net, inUse = rxInUse();
  // ---- head
  const pill = $("rx-state");
  pill.textContent = inUse ? "in use by the campaign" : c.ready ? "changed · not in use yet" : "not finished";
  pill.className = "pill " + (inUse ? "yes" : "no");
  $("rx-line").textContent = (inUse ? "" : "In use now: ") + S.meta.cards.map((r) => r.eq).join("   ·   ");
  if (RX.open === null) RX.open = S.n === 0;
  $("rx-body").hidden = !RX.open;
  $("rx-toggle").textContent = RX.open ? "Hide the builder" : "Change the reaction";
  $("rx-toggle").setAttribute("aria-expanded", RX.open ? "true" : "false");
  // ---- diagram and problems
  $("rx-diagram").innerHTML = rxDiagram(c);
  const pr = $("rx-problems"); pr.innerHTML = "";
  c.errors.forEach((t) => pr.append(el("p", { class: "rx-note bad" }, t)));
  c.todo.forEach((t) => pr.append(el("p", { class: "rx-note todo" }, "To do: " + t)));
  c.notes.forEach((t) => pr.append(el("p", { class: "rx-note" }, t)));
  if (c.ready) pr.append(el("p", { class: "rx-note good" }, "✓ Mass balance closed (" + c.balance.join(", ") + "); every block can run; heats of reaction consistent over every route."));
  // ---- the blocks
  const bl = $("rx-blocks"); bl.innerHTML = "";
  if (!c.blocks.length) bl.append(el("p", { class: "hint" }, "No blocks yet. Pick one on the right."));
  c.blocks.forEach((b, i) => {
    const kind = b.card.role.split(",")[0];
    const head = el("div", { class: "rx-block-head" }, el("span", { class: "rx-n" }, String(b.n)), el("span", { class: "eq mono" }, b.equation),
      el("span", { class: "pill" }, b.card.name),
      b.heat ? el("span", { class: "heat " + HEAT_CLS[b.heat], title: `heat of reaction ${fmt(b.dH_kJ, 0)} kJ/mol` }, `${b.heat} · ${b.dH_kJ > 0 ? "+" : ""}${fmt(b.dH_kJ, 0)} kJ/mol`) : null,
      el("button", { class: "row-btn", type: "button", title: "remove this block", "aria-label": `remove block ${b.n}`, onclick: () => { const n2 = rxClone(net); n2.blocks.splice(i, 1); rxSet(rxTidy(n2), `Removed block ${b.n}.`); } }, "✕"));
    const num = (key, label, unit, val, hint, off) => el("label", {}, label + " ", el("span", { class: "unit" }, unit),
      el("input", { type: "number", step: "any", value: val ?? "", placeholder: hint || "", ...(off ? { disabled: "" } : {}), "aria-label": `${label} of block ${b.n}`,
        onchange: (ev) => { const n2 = rxClone(net); n2.blocks[i][key] = ev.target.value === "" ? null : +ev.target.value; rxSet(n2); } }));
    const rate = el("select", { "aria-label": `rate law of block ${b.n} in the mechanism builder`, onchange: (ev) => { const n2 = rxClone(net); n2.blocks[i].rate = ev.target.value; rxSet(n2); } },
      ...RX.lib.rate_types.map((t) => el("option", { value: t.key }, t.label)));
    rate.value = b.rate;
    const more = el("details", { class: "rx-more", ...(RX.more[i] ? { open: "" } : {}), ontoggle: (ev) => { RX.more[i] = ev.target.open; } },
      el("summary", {}, "Numbers and rate law"),
      el("p", { class: "mono src" }, b.rate_law),
      b.runs ? el("div", { class: "rx-nums" },
        num("k", `Speed: k at ${S.meta.t_ref_C ?? 300} °C`, "per g", b.k ?? b.k_used, ""),
        num("Ea", "Activation energy", "kJ/mol", b.Ea ?? b.Ea_used, ""),
        num("dH", "Heat of reaction", "kJ/mol", b.dH_kJ, "", !b.thermo_free)) : null,
      b.runs ? el("p", { class: "hint" }, "Placeholders: they are the hidden truth of the virtual reactor, never told to the advisor. "
        + (b.thermo_free ? "" : "The heat follows from the other blocks (Hess's law). ")
        + (b.K_300C !== null && b.K_300C !== undefined ? `Equilibrium constant at 300 °C: ${Number(b.K_300C).toPrecision(3)}.` : "")) : null,
      el("label", { class: "rx-inline" }, "Rate law when fitted in the Mechanism builder ", rate));
    bl.append(el("div", { class: "rx-block " + (b.runs ? kind.replace(/ .*/, "") : "stuck") },
      head, el("p", { class: "rx-sent" }, b.sentence || "This block cannot run yet (see above)."),
      el("label", { class: "rx-switch" }, el("input", { type: "checkbox", ...(b.reversible ? { checked: "" } : {}), "aria-label": `block ${b.n} is reversible`,
        onchange: (ev) => { const n2 = rxClone(net); n2.blocks[i].reversible = ev.target.checked; rxSet(n2); } }), "Reversible (runs both ways, stops at equilibrium)"),
      more));
  });
  // ---- ready-made blocks
  const sg = $("rx-suggest"); sg.innerHTML = "";
  const full = c.blocks.length >= RX.lib.max_blocks;
  $("rx-suggest-lead").textContent = full ? `That is the most blocks a campaign can pin down (${RX.lib.max_blocks}).`
    : c.suggestions.length ? "One click adds a block that fits your reaction as it stands:" : "";
  if (!full) c.suggestions.forEach((sgn) => sg.append(el("button", { type: "button", class: "rx-sug", onclick: () => {
    const n2 = rxClone(net); n2.blocks.push({ reacts: sgn.reacts, gives: sgn.gives, releases: sgn.releases, reversible: false }); rxSet(n2, `Added ${sgn.equation}.`);
  } }, el("span", { class: "mono" }, sgn.equation), el("small", {}, sgn.why))));
  rxComposer();
  // ---- species
  const T = $("rx-species");
  T.querySelector("thead").innerHTML = "<tr><th class='first'>Species</th><th class='first'>What it is</th><th class='first'>At the outlet?</th><th title='what it costs to get rid of one mmol that leaves the reactor'>Disposal cost / mmol</th></tr>";
  const tb = T.querySelector("tbody"); tb.innerHTML = "";
  c.species.forEach((sp) => {
    const out = sp.role === "intermediate"
      ? el("label", { class: "rx-switch" }, el("input", { type: "checkbox", ...(sp.outlet ? { checked: "" } : {}), "aria-label": `${sp.name} reaches the outlet`,
        onchange: (ev) => { const n2 = rxClone(net); n2.species[sp.name] = { ...(n2.species[sp.name] || {}), outlet: ev.target.checked }; rxSet(n2); } }), sp.outlet ? "yes, the GC sees it" : "no, it reacts away")
      : sp.role === "feed" ? "what is left over" : "yes";
    const cost = sp.disposal === null || sp.disposal === undefined ? "–"
      : el("input", { type: "number", step: "any", min: "0", value: sp.disposal, "aria-label": `disposal cost of ${sp.name}`,
        onchange: (ev) => { const n2 = rxClone(net); n2.species[sp.name] = { ...(n2.species[sp.name] || {}), disposal: +ev.target.value }; rxSet(n2); } });
    tb.append(el("tr", {}, el("td", { class: "first" }, el("span", { class: `rx-chip ${sp.role}${sp.outlet ? "" : " hidden-x"}` }, sp.name)),
      el("td", { class: "first" }, sp.role === "intermediate" ? "intermediate" : sp.words, sp.role === "feed" ? null : el("small", { class: "rx-made" }, `made of ${sp.formula}`)),
      el("td", { class: "first" }, out), el("td", { class: "num" }, cost)));
  });
  // ---- what the advisor does with it
  const av = $("rx-advisor"); av.innerHTML = "";
  let can = false;
  if (!c.ready) av.append(el("p", { class: "hint" }, "Finish the reaction (see 'To do' above) to use it."));
  else if (c.advisor && c.advisor.ok) {
    can = true;
    av.append(el("p", {}, el("b", {}, "The advisor will work with: "), el("span", { class: "mono" }, c.advisor.reactions.map((r) => r.eq).join("   ·   ")),
      el("span", { class: "hint" }, `  (GC columns: ${c.advisor.species.join(", ")})`)));
    c.advisor.lumped.concat(c.advisor.notes).forEach((t) => av.append(el("p", { class: "rx-note" }, t)));
  } else if (c.advisor) av.append(el("p", { class: "rx-note todo" }, c.advisor.why));
  $("rx-use").disabled = !can || inUse;
  $("rx-use").textContent = inUse ? "This reaction is in use" : "Use this reaction for the campaign";
  $("rx-to-builder").disabled = !c.ready;
  rxHeat();
  renderSteps();
}

function rxComposer() {
  const c = RX.chk, have = c.species.map((s) => s.name);
  RX.pick = RX.pick.filter((s) => have.includes(s));
  const pk = $("rx-pick"); pk.innerHTML = "";
  c.species.forEach((sp) => {
    const n = RX.pick.filter((s) => s === sp.name).length;
    pk.append(el("button", { type: "button", class: `rx-chip pick ${sp.role}${sp.outlet ? "" : " hidden-x"}${n ? " on" : ""}`, "aria-pressed": n ? "true" : "false", title: sp.words,
      onclick: () => {
        if (n === 0 && RX.pick.length < 2) RX.pick.push(sp.name);
        else if (n === 1 && RX.pick.length < 2) RX.pick.push(sp.name);
        else RX.pick = RX.pick.filter((s) => s !== sp.name);
        rxComposer();
      } }, sp.name, n === 2 ? el("small", {}, "×2") : null));
  });
  const nx = c.next, gv = $("rx-gives"); gv.innerHTML = "";
  const others = c.species.filter((s) => s.role !== "feed" && !RX.pick.includes(s.name)).map((s) => s.name);
  const opts = [["wanted", "The product you want", "C", !RX.pick.includes("C")],
    ["unwanted", "An unwanted product", nx.unwanted ? `new: ${nx.unwanted}` : "no names left", !!nx.unwanted],
    ["intermediate", "An intermediate", nx.intermediate ? `new: ${nx.intermediate}` : "no names left", !!nx.intermediate],
    ["existing", "A species already there", "a second route to it", others.length > 0]];
  if (!opts.find((o) => o[0] === RX.gives)[3]) RX.gives = opts.find((o) => o[3])[0];
  opts.forEach(([key, label, sub, ok]) => gv.append(el("label", { class: "rx-give" + (RX.gives === key ? " on" : "") + (ok ? "" : " off") },
    el("input", { type: "radio", name: "rx-gives", value: key, ...(RX.gives === key ? { checked: "" } : {}), ...(ok ? {} : { disabled: "" }), onchange: () => { RX.gives = key; rxComposer(); } }),
    el("b", {}, label), el("small", {}, sub))));
  if (RX.gives === "existing") {
    if (!others.includes(RX.existing)) RX.existing = others[0] || "";
    const sel = el("select", { "aria-label": "species already there", onchange: (ev) => { RX.existing = ev.target.value; rxComposer(); } }, ...others.map((s) => el("option", { value: s }, s)));
    sel.value = RX.existing; gv.append(sel);
  }
  const gives = RX.gives === "wanted" ? "C" : RX.gives === "unwanted" ? nx.unwanted : RX.gives === "intermediate" ? nx.intermediate : RX.existing;
  const rel = $("rx-rel"); rel.innerHTML = "";
  rel.append(el("option", { value: "" }, "nothing"));
  have.filter((s) => !RX.pick.includes(s) && s !== gives).forEach((s) => rel.append(el("option", { value: s }, s)));
  if (![...rel.options].some((o) => o.value === RX.rel)) RX.rel = "";
  rel.value = RX.rel;
  $("rx-rev").checked = RX.rev;
  $("rx-outlet-wrap").hidden = RX.gives !== "intermediate";
  $("rx-outlet").checked = RX.outlet;
  $("rx-heat-kind").value = RX.heat || "";
  $("rx-heat-size-wrap").hidden = !RX.heat || RX.heat === "neutral";
  if (document.activeElement !== $("rx-heat-size")) $("rx-heat-size").value = RX.heatSize ?? 80;
  $("rx-preview").textContent = RX.pick.length ? rxEq(RX.pick, gives || "…", RX.rel, RX.rev) : "pick what reacts";
  $("rx-add-btn").disabled = !RX.pick.length || !gives || RX.chk.blocks.length >= RX.lib.max_blocks;
  $("rx-add-btn").dataset.gives = gives || "";
}

function renderSteps() {
  const t = (id, txt, done) => { $(id).textContent = txt; $(id).closest("li").classList.toggle("done", !!done); };
  const dirty = RX.net && !rxInUse();
  t("step-1", dirty ? "changed, not in use yet" : `${S.meta.cards.length} reaction${S.meta.cards.length > 1 ? "s" : ""} in use`, !dirty);
  t("step-2", S.n ? `${S.n} run${S.n > 1 ? "s" : ""}` : "at least 3", S.n >= 3);
  t("step-3", A ? "ready" : S.n >= 3 ? "press Get advice" : "", !!A);
  t("step-4", A ? "below" : "", !!A);
  const cur = dirty ? 1 : S.n < 3 ? 2 : !A ? 3 : 4;
  document.querySelectorAll("#steps li").forEach((li, k) => li.classList.toggle("current", k + 1 === cur));
}
function renderChem() {
  const ol = $("chem-summary"); ol.innerHTML = "";
  S.meta.cards.forEach((r) => ol.append(el("li", {}, el("span", { class: "mono" }, r.eq), el("small", {}, r.role))));
  $("chem-badge").textContent = S.settings.system === "custom" ? "your blocks" : S.settings.system;
}
function rxSync() {               // the campaign's reaction changed somewhere else: show it in the builder
  const key = rxCore(S.meta.network);
  if (!RX.lib || RX.synced === key) { if (RX.chk) rxRender(); return; }
  RX.synced = key;
  rxSet(rxClone(S.meta.network));
}
async function rxInit() {
  try { RX.lib = await api("/api/blocks/library"); } catch (e) { setMsg("rx-msg", "the block builder is not available: " + e.message, "err"); return; }
  const ps = $("rx-preset");
  RX.lib.presets.forEach((p) => ps.append(el("option", { value: p.key }, p.name)));
  ps.addEventListener("change", () => {
    const p = RX.lib.presets.find((x) => x.key === ps.value); $("rx-preset-text").textContent = p ? p.about : "";
    if (p) { RX.more = {}; rxSet(rxClone(p.network), `Loaded '${p.name}'.`); }
  });
  $("rx-empty").addEventListener("click", () => { ps.value = ""; $("rx-preset-text").textContent = ""; RX.more = {}; RX.pick = []; rxSet({ blocks: [], species: {} }); });
  $("rx-toggle").addEventListener("click", () => { RX.open = !RX.open; rxRender(); });
  $("chem-change").addEventListener("click", () => { RX.open = true; rxRender(); });
  $("rx-rev").addEventListener("change", (ev) => { RX.rev = ev.target.checked; rxComposer(); });
  $("rx-outlet").addEventListener("change", (ev) => { RX.outlet = ev.target.checked; });
  $("rx-rel").addEventListener("change", (ev) => { RX.rel = ev.target.value; rxComposer(); });
  $("rx-heat-kind").addEventListener("change", (ev) => { RX.heat = ev.target.value; rxComposer(); });
  $("rx-heat-size").addEventListener("change", (ev) => { RX.heatSize = Math.abs(+ev.target.value || 0); });
  $("rx-add-btn").addEventListener("click", async () => {
    const gives = $("rx-add-btn").dataset.gives; if (!gives || !RX.pick.length) return;
    const n2 = rxClone(RX.net);
    const size = RX.heatSize ?? 80;
    const dH = RX.heat === "exo" ? -size : RX.heat === "endo" ? size : RX.heat === "neutral" ? 0 : null;
    n2.blocks.push({ reacts: RX.pick.slice(), gives, releases: RX.rel, reversible: RX.rev, dH });
    if (RX.gives === "intermediate" && !RX.outlet) n2.species[gives] = { ...(n2.species[gives] || {}), outlet: false };
    const eq = rxEq(RX.pick, gives, RX.rel, RX.rev);
    if (await rxSet(n2, `Added ${eq}.`)) { RX.pick = []; RX.rel = ""; RX.rev = false; RX.outlet = true; RX.heat = ""; rxComposer(); }
  });
  $("rx-use").addEventListener("click", async () => {
    try {
      const out = await api("/api/blocks/use", { network: RX.net });
      S = out.state; A = null; RX.chk = out.check; RX.net = out.check.network; RX.synced = rxCore(S.meta.network);
      closeForm(); renderAll();
      setMsg("rx-use-msg", "This reaction is now the chemistry of the campaign." + (S.n < 3 ? " Next: add runs below, or load the 5 screening runs on the virtual reactor." : " Press Get advice to fit it to your runs."), "ok");
    } catch (e) { setMsg("rx-use-msg", e.message, "err"); }
  });
  $("rx-to-builder").addEventListener("click", () => {
    if (!RX.chk || !RX.chk.mechanism) return;
    bLoad({ ...RX.chk.mechanism, name: RX.net.name || "my reaction" });
    setMsg("b-msg", "Loaded from your blocks. Change a rate-law type if you like, press Check, then save it to the list and fit it to runs.", "ok");
    $("builder").scrollIntoView({ behavior: "smooth", block: "start" });
  });
  if (S) rxSync();
}
