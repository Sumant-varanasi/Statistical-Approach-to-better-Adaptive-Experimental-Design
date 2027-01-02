/* Reactor Advisor, browser version: the page half (loaded before ui/app.js by web/loader.js).

   The page (ui/index.html + ui/app.js) is the same as on a server.  Here its requests to /api/... and /examples/...
   never reach a network: they go to a Web Worker (web/worker.js) where the Python code runs in this browser.  This
   file starts that worker, shows progress while Python and its libraries download, answers the page's progress
   polls while the worker is busy, and turns download links into files saved from the browser. */
(function () {
  "use strict";
  const me = document.currentScript;
  const BASE = me.dataset.base || new URL("../", me.src).href;          // the repository root
  const realFetch = window.fetch.bind(window);
  const waiting = new Map();                                             // request id -> resolve
  const cache = new Map([["/api/progress", '{"progress": null}']]);     // the latest answer to each polled path
  const POLLED = new Set(["/api/progress", "/api/finder/status", "/api/mech/status"]);
  const STATUS_OF = { "/api/finder/start": "/api/finder/status", "/api/finder/stop": "/api/finder/status",
                      "/api/mech/start": "/api/mech/status", "/api/mech/stop": "/api/mech/status" };
  let worker = null;
  let nextId = 1;
  let jobs = 0;                                                          // background jobs the worker is running
  let t0 = Date.now();

  // ------------------------------------------------------------------ the loading screen
  const css = document.createElement("style");
  css.textContent = `
    #wb-boot{position:fixed;inset:0;z-index:9999;display:flex;align-items:center;justify-content:center;
      background:rgba(246,244,239,.96);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;color:#1d2433}
    #wb-boot .box{max-width:560px;margin:24px;padding:28px 30px;background:#fff;border:1px solid #e3ded3;border-radius:14px;
      box-shadow:0 10px 40px rgba(0,0,0,.08)}
    #wb-boot h2{margin:0 0 6px;font-size:20px}
    #wb-boot .bar{height:8px;border-radius:4px;background:#eee8dc;overflow:hidden;margin:16px 0 10px}
    #wb-boot .bar i{display:block;height:100%;width:5%;background:#c2410c;transition:width .6s}
    #wb-boot .small{color:#5b6473;font-size:13px}
    #wb-boot.err .bar i{background:#b91c1c}`;
  document.head.appendChild(css);
  const boot = document.createElement("div");
  boot.id = "wb-boot";
  boot.innerHTML = `<div class="box" role="status" aria-live="polite">
    <h2>Loading the AI into your browser</h2>
    <div>Everything runs here on your computer: nothing you type is sent anywhere.</div>
    <div class="bar"><i></i></div>
    <div id="wb-step">Starting…</div>
    <div class="small" id="wb-time">The first visit downloads about 50 MB (Python and its maths libraries), usually
      1–2 minutes; your browser keeps it, so later visits start faster. A desktop browser works best.</div></div>`;
  document.body.appendChild(boot);
  const tick = setInterval(() => {
    const s = Math.round((Date.now() - t0) / 1000);
    const el = document.getElementById("wb-elapsed");
    if (el) el.textContent = `${s} s`;
  }, 1000);

  function step(n, of, text) {
    boot.querySelector(".bar i").style.width = `${Math.round((n / (of + 1)) * 100)}%`;
    document.getElementById("wb-step").innerHTML = `Step ${n} of ${of}: ${text}… <span id="wb-elapsed" class="small"></span>`;
  }

  function fail(msg) {
    clearInterval(tick);
    boot.classList.add("err");
    boot.querySelector("h2").textContent = "The demo could not start in this browser";
    document.getElementById("wb-step").textContent = msg;
    document.getElementById("wb-time").textContent = "Try a current desktop Chrome, Edge or Firefox, or run it on your own " +
      "machine: see the README of the GitHub repository (pip install -r requirements.txt, then python reactor_ui.py).";
    for (const [, r] of waiting) r({ status: 503, ctype: "application/json", body: JSON.stringify({ error: msg }), download: "" });
    waiting.clear();
  }

  // ------------------------------------------------------------------ the worker
  function onMessage(e) {
    const m = e.data;
    if (m.type === "boot") return step(m.step, m.of, m.text);
    if (m.type === "ready") {
      clearInterval(tick);
      boot.remove();
      return;
    }
    if (m.type === "fatal") return fail(m.error);
    if (m.type === "push") {
      cache.set(m.path, m.body);
      if (m.path !== "/api/progress") {
        try { const j = JSON.parse(m.body).job; if (!j || j.status !== "running") jobs = Math.max(0, jobs - 1); } catch (err) { /* keep */ }
      }
      return;
    }
    if (m.type === "res") {
      const r = waiting.get(m.id);
      waiting.delete(m.id);
      if (r) r(m);
    }
  }

  async function start() {
    try {
      const code = await (await realFetch(BASE + "web/worker.js", { cache: "no-cache" })).text();
      worker = new Worker(URL.createObjectURL(new Blob([code], { type: "text/javascript" })));
      worker.onmessage = onMessage;
      worker.onerror = (e) => fail(e.message || "the worker stopped");
      worker.postMessage({ type: "boot", base: BASE });
    } catch (err) {
      fail(String((err && err.message) || err));
    }
  }

  function ask(method, path, query, body) {
    return new Promise((resolve) => {
      const id = nextId++;
      waiting.set(id, resolve);
      if (worker) worker.postMessage({ type: "req", id, method, path, query, body });
      else resolve({ status: 503, ctype: "application/json", body: '{"error": "the demo is not running"}', download: "" });
    });
  }

  function reply(m) {
    const headers = { "Content-Type": m.ctype || "application/json" };
    if (m.download) headers["Content-Disposition"] = `attachment; filename="${m.download}"`;
    return new Response(m.body, { status: m.status, headers });
  }

  // ------------------------------------------------------------------ the page's requests
  window.fetch = function (input, init) {
    const url = typeof input === "string" ? input : (input && input.url) || String(input);
    if (!url.startsWith("/api/") && !url.startsWith("/examples/")) return realFetch(input, init);
    const u = new URL(url, "https://page.invalid");
    const method = ((init && init.method) || "GET").toUpperCase();
    const body = init && typeof init.body === "string" ? init.body : "";
    // While the worker is busy (advice, a search), a poll is answered with the latest progress it handed over.
    if (method === "GET" && POLLED.has(u.pathname) && (waiting.size > 0 || jobs > 0) && cache.has(u.pathname)) {
      return Promise.resolve(reply({ status: 200, ctype: "application/json", body: cache.get(u.pathname) }));
    }
    return ask(method, u.pathname, u.search.slice(1), body).then((m) => {
      if (m.status === 200 && (POLLED.has(u.pathname) || STATUS_OF[u.pathname])) {
        cache.set(STATUS_OF[u.pathname] || u.pathname, m.body);
        if (u.pathname.endsWith("/start")) {
          try { if (JSON.parse(m.body).job.status === "running") jobs += 1; } catch (err) { /* keep */ }
        }
      }
      return reply(m);
    });
  };

  // Links to a log, a next run or an example file: made here and saved as a file.
  document.addEventListener("click", async (ev) => {
    const a = ev.target.closest && ev.target.closest("a[href]");
    const href = a && a.getAttribute("href");
    if (!href || !/^\/(api\/export|examples)\//.test(href)) return;
    ev.preventDefault();
    try {
      const r = await window.fetch(href);
      if (!r.ok) throw new Error((await r.text()).slice(0, 200));
      const name = (r.headers.get("Content-Disposition") || "").match(/filename="([^"]+)"/);
      const link = document.createElement("a");
      link.href = URL.createObjectURL(await r.blob());
      link.download = name ? name[1] : decodeURIComponent(href.split("?")[0].split("/").pop());
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(link.href), 20000);
    } catch (err) {
      alert("Could not make the file: " + err.message);
    }
  }, true);

  start();
})();
