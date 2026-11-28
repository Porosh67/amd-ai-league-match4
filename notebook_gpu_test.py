#!/usr/bin/env python3
"""Run this inside the AMD notebook (GPU). It checks the GPU, downloads Qwen3-4B, measures load/answer time and
runs the real agent end-to-end exactly like the grader would (one fresh process per question)."""
import json, os, subprocess, sys, tempfile, threading, time, http.server
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("MODEL_DIR", "/tmp/model")
MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen3-4B-Instruct-2507")
os.environ["MODEL_DIR"] = MODEL_DIR
sys.path.insert(0, HERE)

print("=== 1. GPU check ===")
import torch
print("torch", torch.__version__, "| hip", getattr(torch.version, "hip", None), "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
else:
    print("!! No GPU visible - the LLM part cannot be tested here."); 

print("\n=== 2. Model download ===")
if not os.path.isdir(MODEL_DIR) or not any(f.endswith(".safetensors") for f in os.listdir(MODEL_DIR)):
    t = time.time()
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=MODEL_ID, local_dir=MODEL_DIR,
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*", "merges.txt", "vocab.json"])
    print(f"downloaded in {time.time()-t:.0f}s")
else:
    print("already present:", MODEL_DIR)

print("\n=== 3. Load + answer timing ===")
import llm
m = llm.LLM(); t = time.time(); m.start(); ok = m.wait(300)
print(f"load: {time.time()-t:.1f}s | ready: {ok} | error: {m.error!r}")
if ok:
    cands = [("Acme was founded in 2011 by Maria Fernandez in Austin.", "u1"),
             ("Support is available Monday to Friday, 9am to 5pm Eastern Time.", "u2")]
    for q in ("Who founded Acme?", "What are the support hours?"):
        t = time.time(); r = llm.pick(m, q, cands)
        print(f"  {q!r} -> {r}  ({time.time()-t:.1f}s)")

print("\n=== 4. End-to-end (fresh process per question, like the grader) ===")
root = tempfile.mkdtemp()
open(os.path.join(root, "index.html"), "w").write("""<html><head><title>Acme</title></head><body>
<p>Acme was founded in 2011 by Maria Fernandez. The company has 340 employees.</p>
<p>Support is available Monday to Friday, 9am to 5pm Eastern Time.</p>
<table><tr><th>Model</th><th>Price</th></tr><tr><td>Falcon X2 Pro</td><td>$2,499.00</td></tr></table></body></html>""")
http.server.BaseHTTPRequestHandler.log_message = lambda *a, **k: None
srv = HTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=root))
threading.Thread(target=srv.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{srv.server_port}/index.html"
extra = [a for a in sys.argv[1:]]  # optional: python notebook_gpu_test.py "question" https://real-site.com
tests = [("Who founded Acme?", url), ("How many employees does Acme have?", url),
         ("What are the support hours?", url), ("What is the price of the Falcon X2 Pro?", url)]
if len(extra) == 2:
    tests.append((extra[0], extra[1]))
for q, u in tests:
    t = time.time()
    r = subprocess.run([sys.executable, os.path.join(HERE, "app.py"), "--query", q, "--url", u],
                       capture_output=True, text=True, timeout=120, env=dict(os.environ, OUTPUT_DIR=tempfile.mkdtemp()))
    dt = time.time() - t
    try:
        out = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        out = {"answer": "<no JSON>", "stderr": r.stderr[-300:]}
    llm_lines = [l for l in r.stderr.splitlines() if "llm" in l.lower()]
    print(f"\nQ: {q}\n   answer: {out['answer']!r} | {dt:.1f}s {'(OVER 24s!)' if dt > 24 else ''}\n   {' / '.join(llm_lines) or 'no llm line'}")
print("\nDone. Copy-paste everything above back to Claude.")
