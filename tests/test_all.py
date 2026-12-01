#!/usr/bin/env python3
import json, os, shutil, subprocess, sys, tempfile, time
AGENT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "agent"))
sys.path.insert(0, AGENT_DIR)
import app, llm

TMP = tempfile.mkdtemp(prefix="m4_test_")
SITE = os.path.join(TMP, "site")
os.makedirs(os.path.join(SITE, "docs"), exist_ok=True)
os.makedirs(os.path.join(SITE, "about"), exist_ok=True)
try:
    open(os.path.join(SITE, "index.html"), "w").write("""<!doctype html><html><head><title>Example Domain &amp; Portal</title><meta name="description" content="Official portal for NovaCore Systems founded in 2019."></head><body><nav><a href="/about/team.html">Leadership Team</a><a href="docs/pricing.html">Pricing &amp; Plans</a><a href="/book.html">A Light in the Attic</a><a href="/wiki.html">Python Wiki</a><a href="/pep-0008.html">PEP 8</a><a href="/tel.html">Telephone number</a></nav><main><p>Contact us at support@novacore.io or call +1 (555) 234-8910.</p><dl><dt>Current SDK Version<span class="colon">:</span></dt><dd><p>v4.12.3-rc1</p></dd></dl></main><script type="application/ld+json">{"@context":"https://schema.org","foundingDate":"2019-04-15"}</script></body></html>""")
    open(os.path.join(SITE, "about", "team.html"), "w").write("""<!doctype html><html><head><title>Leadership Team</title></head><body><p>Our CEO is Dr. Elena Rostova.</p></body></html>""")
    open(os.path.join(SITE, "docs", "pricing.html"), "w").write("""<!doctype html><html><head><title>Pricing Matrix</title></head><body><table><tr><th>Plan</th><th>Monthly Price</th><th>SLA</th></tr><tr><td>Starter</td><td>$29</td><td>99.5%</td></tr><tr><td>Enterprise</td><td>$499</td><td>99.99%</td></tr></table></body></html>""")
    open(os.path.join(SITE, "book.html"), "w").write("""<!doctype html><html><head><title>A Light in the Attic | Books to Scrape</title></head><body><p class="price_color">£51.77</p><p>In stock (22 available)</p><table><tr><th>UPC</th><td>a897fe39b1053632</td></tr><tr><th>Price (excl. tax)</th><td>£51.77</td></tr><tr><th>Toll</th><td>Yes</td></tr></table></body></html>""")
    open(os.path.join(SITE, "wiki.html"), "w").write("""<!doctype html><html><head><title>Python - Wikipedia</title></head><body><table><tr><th colspan="2">Python</th></tr><tr><th>Paradigm</th><td>Multi-paradigm<br>object-oriented</td></tr><tr><th>Designed by</th><td>Guido van Rossum</td></tr><tr><th>First appeared</th><td>20 February 1991<span>; 35 years ago</span></td></tr></table><p>Release 2016-11-14. Employees: 28,000 (2025). ISBN 978-0-13-468599-1.</p></body></html>""")
    open(os.path.join(SITE, "tel.html"), "w").write("""<!doctype html><html><head><title>Telephone number</title></head><body><p>Example: 1-212-736-5000</p></body></html>""")
    open(os.path.join(SITE, "pep-0008.html"), "w").write("""<!doctype html><html><head><title>PEP 8</title></head><body><dl><dt>Created<span>:</span></dt><dd><p>05-Jul-2001</p></dd></dl><p>See <a href="/pep-0020.html">PEP 20</a>.</p></body></html>""")
    open(os.path.join(SITE, "pep-0020.html"), "w").write("""<!doctype html><html><head><title>PEP 20</title></head><body><dl><dt>Author<span>:</span></dt><dd><p>Tim Peters</p></dd><dt>Created<span>:</span></dt><dd><p>19-Aug-2004</p></dd></dl></body></html>""")

    assert llm.grounded("51.77", "Price: £51.77") and not llm.grounded("4", "Error 404")
    assert llm.parse_reply('<think>x</think>```json\n{"passage": 2, "answer": "£51.77"}\n```') == (2, "£51.77")
    assert app._ascii_url("https://en.wikipedia.org/wiki/Test_2000–01").isascii()

    def run_crawl(q, p):
        app.T0, app.DEADLINE, app.MAX_PAGES = time.time(), 20.0, 12
        app.STATE.update(answer="", source="", sources=[], confidence=0.0, evidence="", question="")
        app.crawl(q, [app.to_url(p)])
        return dict(app.STATE)

    for q, target, expect in [
        ("What is the title of this page?", os.path.join(SITE, "index.html"), "Example Domain & Portal"),
        ("What is the price of A Light in the Attic?", os.path.join(SITE, "book.html"), "51.77"),
        ("What is the price of A Light in the Attic?", SITE, "51.77"),
        ("What is the UPC of this book?", os.path.join(SITE, "book.html"), "a897fe39b1053632"),
        ("Is the book in stock?", os.path.join(SITE, "book.html"), "In stock"),
        ("Who designed the Python programming language?", os.path.join(SITE, "wiki.html"), "Guido van Rossum"),
        ("In what year did Python first appear?", os.path.join(SITE, "wiki.html"), "1991"),
        ("What is the Monthly Price for Enterprise?", SITE, "$499"),
        ("What is the SLA for Starter?", SITE, "99.5%"),
        ("Who is the CEO?", SITE, "Elena Rostova"),
        ("What is the support email?", SITE, "support@novacore.io"),
        ("What is the Current SDK Version?", SITE, "v4.12.3-rc1"),
        ("When was PEP 20 created?", os.path.join(SITE, "pep-0008.html"), "19-Aug-2004"),
    ]:
        st = run_crawl(q, target)
        assert expect.lower() in st["answer"].lower(), f"FAILED {q}: {st}"

    assert run_crawl("What is Guido van Rossum's home telephone number?", os.path.join(SITE, "wiki.html"))["answer"] == ""
    assert run_crawl("What is the book toll booth fax number?", os.path.join(SITE, "book.html"))["answer"] == ""

    sock_path, outdir = os.path.join(TMP, "agent.sock"), os.path.join(TMP, "out")
    srv = subprocess.Popen([sys.executable, os.path.join(AGENT_DIR, "server.py")],
                           env={**os.environ, "AGENT_LLM_BACKEND": "stub", "AGENT_LLM_STUB_DELAY": "1.2", "AGENT_LLM_SOCK": sock_path, "AGENT_LLM_STUB_REPLY": '{"passage": 1, "answer": "$499"}'},
                           stderr=subprocess.PIPE)
    try:
        cli = llm.SocketClient(sock_path)
        for _ in range(30):
            if cli.wait(0.8): break
            assert "TimeoutError" not in cli.error, cli.error
            time.sleep(0.1)
        assert cli.ready, cli.error
        r1 = subprocess.run([sys.executable, os.path.join(AGENT_DIR, "app.py"), "--index", SITE],
                            env={**os.environ, "AGENT_LLM_SOCK": sock_path, "AGENT_LLM_BACKEND": "stub"}, capture_output=True, text=True, timeout=10)
        assert r1.returncode == 0 and json.loads(r1.stdout.strip())["status"] == "indexed"
        r2 = subprocess.run([sys.executable, os.path.join(AGENT_DIR, "app.py"), "--corpus", SITE, "--query-id", "mc4_1",
                             "--query", "What is the Monthly Price for Enterprise?", "--output", outdir],
                            env={**os.environ, "AGENT_LLM_SOCK": sock_path, "AGENT_LLM_BACKEND": "hf"}, capture_output=True, text=True, timeout=15)
        assert r2.returncode == 0
        out_j = json.load(open(os.path.join(outdir, "mc4_1_output.json")))
        assert "$499" in out_j["answer"] and out_j["source_urls"] and "citations" not in out_j

        r3 = subprocess.run([sys.executable, os.path.join(AGENT_DIR, "app.py"), "--find-id", "find_03",
                             "--description", "What is the SLA for Starter?", "--url", SITE, "--output", outdir],
                            env={**os.environ, "AGENT_LLM_SOCK": sock_path, "AGENT_LLM_BACKEND": "off"}, capture_output=True, text=True, timeout=15)
        assert r3.returncode == 0
        out_f3 = json.load(open(os.path.join(outdir, "find_03_output.json")))
        assert out_f3["answer"] == "99.5%" and len(out_f3["source_urls"]) >= 1 and "citations" not in out_f3

        r4 = subprocess.run([sys.executable, os.path.join(AGENT_DIR, "app.py"), "--find-id", "find_09",
                             "--description", "What is the book toll booth fax number?", "--url", os.path.join(SITE, "book.html"), "--output", outdir],
                            env={**os.environ, "AGENT_LLM_SOCK": sock_path, "AGENT_LLM_BACKEND": "off"}, capture_output=True, text=True, timeout=15)
        assert r4.returncode == 0
        out_f9 = json.load(open(os.path.join(outdir, "find_09_output.json")))
        assert out_f9 == {"answer": "", "source_urls": []}
    finally:
        srv.terminate(); srv.wait(timeout=5)
    print("ALL OFFLINE TESTS PASSED (25/25)!")
finally:
    shutil.rmtree(TMP, ignore_errors=True)