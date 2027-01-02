/* Reactor Advisor, browser version: the Python half, in a Web Worker (started by web/browser.js).

   Loads Python (Pyodide) with numpy, scipy and scikit-learn, copies the app's own files (web/manifest.json) into the
   browser's in-memory file system, and answers each request of the page with reactor_ui.respond(): the same code
   that answers it on a server.  Nothing leaves the browser.  A background job (the reaction finder, the mechanism
   builder) runs right after its "started" answer, and hands its progress to the page as it goes (reactor_ui.push),
   because this single Python thread cannot answer the page's polls while it works. */
"use strict";

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";   // tested with numpy 2.4, scipy 1.18, scikit-learn 1.8

const GLUE = `
import os, sys, warnings
warnings.filterwarnings("ignore")
os.chdir("/app")
sys.path.insert(0, "/app")
import js
from pyodide.ffi import create_once_callable, to_js
import reactor_ui as UI

UI.BROWSER = True
UI.FINDER_MAX_SECONDS = 120.0            # an automatic reaction search in the browser: at most two minutes


def _js(d):
    return to_js(d, dict_converter=js.Object.fromEntries)


def _push(path, obj):
    js.postMessage(_js(dict(type="push", path=path, body=UI.json_body(obj))))


def _later(fn, *args):
    js.setTimeout(create_once_callable(lambda: fn(*args)), 0)


UI.PUSH, UI.LATER = _push, _later


def handle(method, path, query, body):
    r = UI.respond(method, path, query or "", None, (body or "").encode("utf-8"))
    if r is None:
        return _js(dict(status=404, ctype="text/plain", body="not found", download=""))
    status, ctype, out, download = r
    return _js(dict(status=status, ctype=ctype, body=out.decode("utf-8") if isinstance(out, bytes) else out,
                    download=download or ""))
`;

let py = null;
let handle = null;
let ready = null;

function say(step, text) {
  postMessage({ type: "boot", step, of: 4, text });
}

async function boot(base) {
  say(1, "Starting Python in your browser");
  importScripts(PYODIDE + "pyodide.js");
  py = await loadPyodide({ indexURL: PYODIDE });
  say(2, "Downloading numpy, scipy and scikit-learn (the big part; your browser keeps it for next time)");
  await py.loadPackage(["numpy", "scipy", "scikit-learn"]);
  say(3, "Loading the advisor's code");
  const man = await (await fetch(base + "web/manifest.json", { cache: "no-cache" })).json();
  await Promise.all(man.files.map(async (f) => {
    const r = await fetch(base + f);
    if (!r.ok) throw new Error(`could not load ${f} (HTTP ${r.status})`);
    const bytes = new Uint8Array(await r.arrayBuffer());
    py.FS.mkdirTree("/app/" + f.split("/").slice(0, -1).join("/"));
    py.FS.writeFile("/app/" + f, bytes);
  }));
  say(4, "Starting the advisor");
  py.runPython(GLUE);
  handle = py.globals.get("handle");
  postMessage({ type: "ready" });
}

self.onmessage = async (e) => {
  const m = e.data;
  if (m.type === "boot") {
    ready = boot(m.base).catch((err) => {
      postMessage({ type: "fatal", error: String((err && err.message) || err) });
      throw err;
    });
    return;
  }
  if (m.type !== "req") return;
  let res;
  try {
    await ready;
    const r = handle(m.method, m.path, m.query, m.body);
    res = { status: r.status, ctype: r.ctype, body: r.body, download: r.download };
  } catch (err) {
    res = { status: 500, ctype: "application/json", body: JSON.stringify({ error: String((err && err.message) || err) }), download: "" };
  }
  postMessage({ type: "res", id: m.id, ...res });
};
