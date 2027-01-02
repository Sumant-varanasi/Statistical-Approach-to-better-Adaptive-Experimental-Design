"""Quick end-to-end check of the web app as reviewers and the public demo use it (under a minute).

    python smoke_test.py

Starts reactor_ui.py in public-demo mode on a free port, then over HTTP: two visitors each get their own
campaign, the 5 screening runs load, the AI gives advice within the step limits, the virtual reactor runs
it, the log exports, and oversized or malformed requests are refused.  The full checks are the test_*.py
files (see the README)."""
import http.client
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name, flush=True)
    if not cond:
        raise SystemExit(1)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def call(base, path, body=None, sid=None, raw=None, timeout=300):
    data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
    req = urllib.request.Request(base + path, data=data, method="POST" if data is not None else "GET")
    req.add_header("Content-Type", "application/json")
    if sid:
        req.add_header("X-Session", sid)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            text = r.read().decode()
            return r.status, (json.loads(text) if r.headers.get("Content-Type", "").startswith("application/json") else text)
    except urllib.error.HTTPError as e:
        text = e.read().decode()
        try:
            return e.code, json.loads(text)
        except ValueError:
            return e.code, text


def oversized_status(port):
    """Announce a 2.1 MB body and send none of it: the server must answer 413 from the headers alone (sending the
    body too would race the server closing the connection)."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.putrequest("POST", "/api/settings")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", "2100000")
        conn.putheader("X-Session", "smokeVisitorB02")
        conn.endheaders()
        return conn.getresponse().status
    finally:
        conn.close()


def main():
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    env = dict(os.environ, ACOD_HOSTED="1", PYTHONUNBUFFERED="1")
    proc = subprocess.Popen([sys.executable, os.path.join(HERE, "reactor_ui.py"), "--host", "127.0.0.1", "--port", str(port)],
                            cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for _ in range(120):                               # wait for the server (imports take a second or two)
            try:
                if call(base, "/healthz", timeout=2)[1] == "ok":
                    break
            except OSError:
                time.sleep(0.5)
        else:
            raise SystemExit("FAIL the server did not start:\n" + (proc.stdout.read() if proc.poll() is not None else ""))
        check("server answers /healthz in public-demo mode", True)

        st, page = call(base, "/")
        check("the page is served", st == 200 and "Reactor Advisor" in page and 'id="demo"' in page)

        a, b = "smokeVisitorA01", "smokeVisitorB02"
        st, s = call(base, "/api/example", {"seed": 0}, sid=a)
        check("visitor A loads the 5 screening runs", st == 200 and s["n"] == 5 and s["meta"]["hosted"]["minutes"] > 0)
        check("visitor B has a campaign of their own (still empty)", call(base, "/api/state", sid=b)[1]["n"] == 0)

        t0 = time.time()
        st, out = call(base, "/api/analyse", {"ref": "next"}, sid=a)
        check(f"the AI gives advice ({time.time() - t0:.1f} s)", st == 200 and "next" in out.get("analysis", {}))
        last, nxt, step = out["state"]["runs"][-1], out["analysis"]["next"], out["state"]["settings"]["max_step"]
        moves = [abs(nxt[k] - last[k]) for k in ("P", "VA", "VB", "VI", "T")]
        check("the suggested run is within the step limits of the last run", all(m <= s_ + 1e-6 for m, s_ in zip(moves, step)))

        st, s = call(base, "/api/simulate", {}, sid=a)
        check("the virtual reactor runs the suggestion (6 runs)", st == 200 and s["n"] == 6 and s["runs"][-1]["source"] == "virtual")

        st, csv_text = call(base, f"/api/export/log.csv?sid={a}")
        check("visitor A's log exports as CSV", st == 200 and csv_text.count("\n") == 7)

        check("an oversized request is refused (from its headers, before the body is read)", oversized_status(port) == 413)
        st, out = call(base, "/api/settings", raw=b"[1, 2]", sid=b)
        check("a request that is not a JSON object is refused", st == 400)
        st, out = call(base, "/../reactor_ui.py")
        check("files outside the page are not served", st == 404)
        check("visitor B is still untouched", call(base, "/api/state", sid=b)[1]["n"] == 0)
        print("\nAll smoke checks passed.")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
