#!/usr/bin/env python3
"""End-to-end tests: spins up a small local website and runs app.py exactly like the harness would."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.join(HERE, "app.py")
OUT = ""

PAGES = {
    "index.html": """<html><head><title>Acme Hardware</title></head><body>
<nav><a href="/products.html">Products</a> <a href="/about.html">About us</a> <a href="/support/contact.html">Contact</a></nav>
<h1>Welcome to Acme</h1><p>We build compute accelerators for developers.</p></body></html>""",
    "products.html": """<html><head><title>Products</title></head><body><h1>Products</h1>
<table><tr><th>Model</th><th>Price</th><th>Memory</th><th>Release date</th></tr>
<tr><td>Falcon X1</td><td>$1,299.00</td><td>24 GB</td><td>March 3, 2025</td></tr>
<tr><td>Falcon X2 Pro</td><td>$2,499.00</td><td>48 GB</td><td>June 18, 2026</td></tr></table>
<a href="/specs/falcon.html">Falcon technical specs</a></body></html>""",
    "about.html": """<html><head><title>About Acme</title></head><body><h1>About us</h1>
<p>Acme was founded in 2011 by Maria Fernandez in Austin, Texas. The company has 340 employees.</p>
<p>Our CEO is Daniel Okafor.</p></body></html>""",
    "specs/falcon.html": """<html><head><title>Falcon specs</title></head><body>
<table><tr><td>Peak power</td><td>350 W</td></tr><tr><td>Warranty period</td><td>3 years</td></tr></table>
<p>Latest driver version 7.2.1 supports every Falcon card.</p></body></html>""",
    "support/contact.html": """<html><body><h1>Contact</h1><p>Email us at help@acme.example or call +1 512 555 0147.</p></body></html>""",
}

CASES = [
    ("What is the price of the Falcon X2 Pro?", "$2,499.00", "products.html"),
    ("How much memory does the Falcon X1 have?", "24 GB", "products.html"),
    ("When was the Falcon X2 Pro released?", "June 18, 2026", "products.html"),
    ("In what year was Acme founded?", "2011", "about.html"),
    ("How many employees does Acme have?", "340", "about.html"),
    ("What is the warranty period of the Falcon?", "3 years", "falcon.html"),
    ("What is the peak power of the Falcon?", "350 W", "falcon.html"),
    ("What is the latest driver version?", "7.2.1", "falcon.html"),
    ("What is the support email address?", "help@acme.example", "contact.html"),
    ("Who is the CEO of Acme?", "Daniel Okafor", "about.html"),
]


def main():
    root = tempfile.mkdtemp()
    for name, body in PAGES.items():
        p = os.path.join(root, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w").write(body)
    handler = partial(SimpleHTTPRequestHandler, directory=root)
    handler.log_message = lambda *a, **k: None
    import http.server; http.server.BaseHTTPRequestHandler.log_message = lambda *a, **k: None
    srv = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}/index.html"
    fails = 0
    global OUT
    OUT = tempfile.mkdtemp()

    def run(args=None, stdin=None):
        t = time.time()
        r = subprocess.run([sys.executable, APP] + (args or []), input=stdin, capture_output=True, text=True, timeout=40, env=dict(os.environ, OUTPUT_DIR=OUT))
        return json.loads(r.stdout.strip().splitlines()[-1]), time.time() - t

    for q, want, src in CASES:
        out, dt = run([json.dumps({"question": q, "url": base})])
        ok = out["answer"].strip() == want and src in out["source"]
        fails += not ok
        print(("PASS" if ok else "FAIL"), f"{dt:4.1f}s", q, "->", out["answer"], "|", out["source"].rsplit("/", 1)[-1])

    # alternative input styles
    out, _ = run(stdin=json.dumps({"query": CASES[0][0], "start_url": base}))
    ok = out["answer"] == "$2,499.00"; fails += not ok; print("PASS" if ok else "FAIL", "stdin JSON")
    out, _ = run([f"{CASES[3][0]} Start at {base}"])
    ok = out["answer"] == "2011"; fails += not ok; print("PASS" if ok else "FAIL", "URL inside plain text")
    out, _ = run(["--question", CASES[4][0], "--url", base])
    ok = out["answer"] == "340"; fails += not ok; print("PASS" if ok else "FAIL", "--question/--url flags")
    # official-style flags + output file <id>_output.json
    out, _ = run(["--id", "q7", "--query", CASES[0][0], "--url", base])
    f = os.path.join(OUT, "q7_output.json")
    ok = out["answer"] == "$2,499.00" and os.path.exists(f) and json.load(open(f))["source_url"].endswith("products.html")
    fails += not ok; print("PASS" if ok else "FAIL", "--id/--query + output file")
    # batch input file
    bf = os.path.join(OUT, "batch.json")
    json.dump({"queries": [{"id": "a1", "query": CASES[3][0], "url": base}, {"id": "a2", "question": CASES[4][0], "start_url": base}]}, open(bf, "w"))
    r = subprocess.run([sys.executable, APP, "--input", bf], capture_output=True, text=True, timeout=60, env=dict(os.environ, OUTPUT_DIR=OUT))
    ok = os.path.exists(os.path.join(OUT, "a1_output.json")) and json.load(open(os.path.join(OUT, "a2_output.json")))["answer"] == "340"
    fails += not ok; print("PASS" if ok else "FAIL", "batch --input")
    # saved local copy (directory of html files)
    out, _ = run([json.dumps({"question": CASES[0][0], "url": root})])
    ok = out["answer"] == "$2,499.00"; fails += not ok; print("PASS" if ok else "FAIL", "saved copy (local dir)")
    # unreachable site / garbage must still return valid JSON quickly
    out, dt = run([json.dumps({"question": "price?", "url": "http://127.0.0.1:1/"})])
    ok = isinstance(out, dict) and dt < 25; fails += not ok; print("PASS" if ok else "FAIL", f"unreachable site ({dt:.1f}s)")
    out, dt = run([])
    ok = isinstance(out, dict); fails += not ok; print("PASS" if ok else "FAIL", "empty input")
    print("\nALL PASSED" if not fails else f"\n{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
