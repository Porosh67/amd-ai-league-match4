#!/usr/bin/env python3
"""Tests the LLM safety logic with a fake model (no GPU needed)."""
import json, os, subprocess, sys, tempfile, threading
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler
import http.server

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm

fails = 0
def check(name, cond):
    global fails
    fails += not cond
    print("PASS" if cond else "FAIL", name)

class Fake(llm.LLM):
    def __init__(self, reply): super().__init__(); self.reply = reply; self.ready = True
    def generate(self, system, user, max_new=64): return self.reply

C = [("Acme was founded in 2011 by Maria Fernandez.", "u/about"), ("Price: $2,499.00 today", "u/prod")]
r = llm.pick(Fake('{"passage": 1, "answer": "2011"}'), "when founded?", C); check("accepts grounded answer", r and r[0] == "2011" and r[1] == "u/about")
r = llm.pick(Fake('{"passage": 1, "answer": "1999"}'), "when founded?", C); check("rejects hallucinated answer", r is None)
r = llm.pick(Fake('{"passage": 1, "answer": "$2,499.00"}'), "price?", C); check("fixes wrong passage number", r and r[1] == "u/prod")
r = llm.pick(Fake('Sure! {"passage": 2, "answer": "2499.00"}'), "price?", C); check("comma-insensitive + chatter around JSON", r and r[0] == "2499.00")
r = llm.pick(Fake('{"passage": 0, "answer": ""}'), "x?", C); check("empty answer -> None", r is None)
r = llm.pick(Fake('garbage'), "x?", C); check("garbage reply -> None", r is None)
check("grounded case/space", llm.grounded("maria  fernandez", C[0][0]))

# end-to-end with stub backend: a hallucinated LLM answer must NOT replace the rule-based one
root = tempfile.mkdtemp()
open(os.path.join(root, "index.html"), "w").write("<html><title>Acme</title><body><p>Acme has 340 employees and was founded in 2011.</p></body></html>")
http.server.BaseHTTPRequestHandler.log_message = lambda *a, **k: None
srv = HTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=root))
threading.Thread(target=srv.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{srv.server_port}/index.html"
env = dict(os.environ, OUTPUT_DIR=tempfile.mkdtemp(), AGENT_LLM_BACKEND="stub", AGENT_LLM_STUB_REPLY='{"passage": 1, "answer": "777777"}')
r = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "app.py"), "--query", "How many employees?", "--url", url],
                   capture_output=True, text=True, timeout=40, env=env)
out = json.loads(r.stdout.strip().splitlines()[-1])
check("e2e: hallucinated LLM answer ignored", out["answer"] != "777777" and "340" in out["answer"])
env["AGENT_LLM_STUB_REPLY"] = '{"passage": 1, "answer": "340"}'
r = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "app.py"), "--query", "How many employees?", "--url", url],
                   capture_output=True, text=True, timeout=40, env=env)
check("e2e: grounded LLM answer accepted", json.loads(r.stdout.strip().splitlines()[-1])["answer"] == "340")
env["AGENT_LLM_BACKEND"] = "hf"; env.pop("AGENT_LLM_STUB_REPLY")  # no model dir -> must fall back silently
r = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "app.py"), "--query", "How many employees?", "--url", url],
                   capture_output=True, text=True, timeout=40, env=dict(env, MODEL_DIR="/nonexistent"))
check("e2e: no model -> rule-based fallback", "340" in json.loads(r.stdout.strip().splitlines()[-1])["answer"])
print("\nALL PASSED" if not fails else f"\n{fails} FAILED"); sys.exit(1 if fails else 0)
