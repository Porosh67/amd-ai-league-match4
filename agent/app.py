#!/usr/bin/env python3
"""Exact Web Answer Agent - AMD AI League Match 4."""
import gzip, heapq, html, json, math, os, re, signal, subprocess, sys, time, zlib
from collections import Counter
from html.parser import HTMLParser
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote, quote_plus, unquote, urldefrag, urljoin, urlparse, urlsplit, urlunsplit
from urllib.request import Request, url2pathname, urlopen

DEADLINE = float(os.environ.get("AGENT_DEADLINE", "24"))
SAFETY = 3.0
MAX_PAGES = int(os.environ.get("AGENT_MAX_PAGES", "12"))
MAX_BYTES = 2_500_000
UA_PRIMARY = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
UA_FALLBACK = "ExactWebAnswerAgent/1.0 (Match4-Research; python-urllib)"
T0 = time.time()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import llm as llm_mod
except Exception:
    llm_mod = None
LLM = None
STATE = {"answer": "", "source": "", "sources": [], "confidence": 0.0, "evidence": "", "question": ""}

def log(*a): print(*a, file=sys.stderr, flush=True)
def left(): return DEADLINE - (time.time() - T0)

STOP = set("""a an the of in on at to for from by with and or is are was were be been being do does did what which who whom whose when where why how this that these those it its as into than then there their they them you your i me my we our us can could should would will shall may might please tell find give show get provide state according page website site web listed list exact value specific one current currently""".split())

def stem(w):
    for suf in ("ing", "edly", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3: return w[:-len(suf)]
    return w

def toks(s, keep_stop=False):
    return [stem(w) for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)*", s.lower()) if keep_stop or w not in STOP]

def norm_ws(s):
    return re.sub(r"\s+", " ", s.replace("\xa0", " ")).strip()

def decode(raw, ctype):
    m = re.search(r"charset=([\w\-]+)", ctype or "", re.I)
    enc = m.group(1) if m else None
    if not enc:
        m = re.search(rb"<meta[^>]+charset=[\"']?([\w\-]+)", raw[:4096], re.I)
        if m: enc = m.group(1).decode("ascii", "ignore")
    for e in (enc, "utf-8", "latin-1"):
        if not e: continue
        try: return raw.decode(e)
        except (LookupError, UnicodeDecodeError): continue
    return raw.decode("utf-8", "replace")

def to_url(u):
    u = u.strip()
    if re.match(r"^[a-z][a-z0-9+.\-]*://", u, re.I): return u
    if os.path.exists(u):
        p = os.path.abspath(u)
        if os.path.isdir(p):
            for n in ("index.html", "index.htm"):
                if os.path.exists(os.path.join(p, n)): p = os.path.join(p, n); break
            else:
                for root, _, files in os.walk(p):
                    for fn in sorted(files):
                        if fn.lower().endswith((".html", ".htm")): p = os.path.join(root, fn); break
                    if os.path.isfile(p): break
        return "file://" + quote(p, safe="/:") + ("#__dir__" if os.path.isdir(os.path.abspath(u)) else "")
    if re.match(r"^[\w\-]+(\.[\w\-]+)+(/|$)", u): return "https://" + u
    return u

def _ascii_url(url):
    p = urlsplit(url)
    try:
        host_ascii = p.netloc.encode("idna").decode("ascii") if any(ord(c) > 127 for c in p.netloc) else p.netloc
    except UnicodeError:
        host_ascii = p.netloc
    path = quote(unquote(p.path), safe="/:@!$&'()*+,;=-._~")
    query = quote(unquote(p.query), safe="=&/:@!$'()*+,;-._~?")
    return urlunsplit((p.scheme, host_ascii, path, query, ""))

def _http_fetch(url, timeout, ua):
    req = Request(_ascii_url(url), headers={"User-Agent": ua, "Accept": "text/html,application/xhtml+xml,text/plain,*/*;q=0.8", "Accept-Encoding": "gzip, deflate", "Accept-Language": "en-US,en;q=0.9"})
    with urlopen(req, timeout=max(1.0, timeout)) as r:
        ct = r.headers.get("Content-Type", "")
        if re.search(r"(image|video|audio|font|zip|octet-stream|pdf)", ct, re.I): return url, None
        raw = r.read(MAX_BYTES)
        enc = (r.headers.get("Content-Encoding") or "").lower()
        if enc == "gzip": raw = gzip.decompress(raw)
        elif enc == "deflate":
            try: raw = zlib.decompress(raw)
            except zlib.error: raw = zlib.decompress(raw, -zlib.MAX_WBITS)
        return r.geturl(), decode(raw, ct)

def fetch(url, timeout):
    try:
        if url.startswith("file://"):
            path = url2pathname(unquote(urlparse(url).path))
            if os.path.isdir(path):
                for n in ("index.html", "index.htm"):
                    cand = os.path.join(path, n)
                    if os.path.isfile(cand): path = cand; break
            if not os.path.isfile(path) and os.path.isfile(path + ".html"): path += ".html"
            if not os.path.isfile(path): return url, None
            with open(path, "rb") as f: return "file://" + quote(os.path.abspath(path), safe="/:"), decode(f.read(MAX_BYTES), "")
        try: return _http_fetch(url, timeout, UA_PRIMARY)
        except HTTPError as e:
            if e.code in (403, 406, 429) and timeout > 2.0: return _http_fetch(url, timeout * 0.7, UA_FALLBACK)
            log("http error", url, e.code); return url, None
    except (URLError, OSError, ValueError, EOFError, zlib.error, UnicodeError) as e:
        log("fetch failed", url, repr(e)[:120]); return url, None

BLOCK = {"p","div","li","h1","h2","h3","h4","h5","h6","section","article","dt","dd","br","blockquote","pre","figcaption","caption","header","footer","main","aside","ul","ol","details","summary","address"}
CELL_BREAK = {"br", "p", "div", "li"}
SKIP = {"script", "style", "noscript", "template", "svg"}

class Page:
    def __init__(self, url):
        self.url, self.title, self.blocks, self.tables, self.links = url, "", [], [], []

class Parser(HTMLParser):
    def __init__(self, page):
        super().__init__(convert_charrefs=True)
        self.p, self.buf, self.skip = page, [], 0
        self.in_head = self.in_title = self.in_dt = self.in_dd = self.in_h = self.in_cap = False
        self.last_dt, self.last_h, self.card_h, self.card_ttl, self.h_tag = "", "", "", 0, ""
        self.hbuf, self.capbuf = [], []
        self.tstack, self.link, self.ld, self.ldbuf = [], None, False, []

    def _add_block(self, t):
        if len(t) < 2: return
        if self.card_h and self.card_ttl > 0 and len(t) <= 260 and self.card_h.lower() not in t.lower():
            self.p.blocks.append(f"{self.card_h} — {t}")
            self.card_ttl -= 1
        else:
            self.p.blocks.append(t)

    def flush(self, tag=None):
        t = norm_ws("".join(self.buf)); self.buf = []
        if tag == "dt":
            self.last_dt = t.rstrip(":").strip(); return
        if tag == "dd":
            if self.last_dt and t: self._add_block(f"{self.last_dt}: {t}")
            elif self.last_dt: self._add_block(self.last_dt)
            elif len(t) >= 2: self._add_block(t)
            self.last_dt = ""; return
        if self.last_dt and not self.in_dd:
            self._add_block(self.last_dt); self.last_dt = ""
        self._add_block(t)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "script":
            if "ld+json" in (a.get("type") or ""): self.ld, self.ldbuf = True, []
            self.skip += 1; return
        if tag in SKIP: self.skip += 1; return
        if self.skip: return
        if tag == "head": self.in_head = True
        elif tag == "body": self.in_head = False
        elif tag == "title": self.in_title = True
        elif tag in ("h1", "h2", "h3", "h4") and not self.tstack:
            self.in_dt = self.in_dd = False; self.flush(); self.in_h, self.h_tag, self.hbuf = True, tag, []
        elif tag == "caption" and self.tstack:
            self.in_cap, self.capbuf = True, []
        elif tag == "meta" and (a.get("name") or a.get("property") or "").lower() in ("description", "og:description"):
            if a.get("content"):
                t = norm_ws(a["content"])
                if len(t) >= 2: self.p.blocks.append(t)
        elif tag == "a" and a.get("href"): self.link = [a["href"], []]
        elif tag == "img" and a.get("alt"):
            if self.tstack and self.tstack[-1]["cell"] is not None: self.tstack[-1]["cell"].extend([" ", a["alt"], " "])
            elif not self.in_head: self.buf.extend([" ", a["alt"], " "])
        elif tag == "table":
            self.in_dt = self.in_dd = False; self.card_ttl = 0
            self.flush(); self.tstack.append({"rows": [], "row": None, "cell": None, "ths": 0, "heading": self.last_h})
        elif tag == "tr" and self.tstack: self.tstack[-1]["row"], self.tstack[-1]["ths"] = [], 0
        elif tag in ("td", "th") and self.tstack:
            t = self.tstack[-1]
            if t["row"] is None: t["row"] = []
            t["cell"] = []
            if tag == "th": t["ths"] += 1
        elif self.tstack and self.tstack[-1]["cell"] is not None and tag in CELL_BREAK: self.tstack[-1]["cell"].append(" ")
        elif tag == "dt" and not self.tstack:
            self.flush(); self.in_dt = True; self.in_dd = False
        elif tag == "dd" and not self.tstack:
            if self.in_dt: self.in_dt = False; self.flush("dt")
            self.in_dd = True; self.flush()
        elif (self.in_dt or self.in_dd) and tag in CELL_BREAK and not self.tstack: self.buf.append(" ")
        elif tag == "br" and not self.tstack: self.buf.append(" ")
        elif tag in BLOCK and not self.tstack and not self.in_dt and not self.in_dd and not self.in_h: self.flush()

    def handle_endtag(self, tag):
        if tag == "script":
            if self.ld: self.add_jsonld("".join(self.ldbuf)); self.ld = False
            self.skip = max(0, self.skip - 1); return
        if tag in SKIP: self.skip = max(0, self.skip - 1); return
        if self.skip: return
        if tag == "head": self.in_head = False
        elif tag == "title": self.in_title = False
        elif tag in ("h1", "h2", "h3", "h4") and self.in_h:
            self.in_h = False; h = norm_ws("".join(self.hbuf)); self.hbuf = []
            if len(h) >= 2:
                self.last_h = h[:120]; self.p.blocks.append(h)
                if self.h_tag in ("h3", "h4") and len(h) <= 80: self.card_h, self.card_ttl = h, 2
                else: self.card_h, self.card_ttl = "", 0
        elif tag == "caption" and self.in_cap:
            self.in_cap = False; c = norm_ws("".join(self.capbuf)); self.capbuf = []
            if len(c) >= 2 and self.tstack: self.tstack[-1]["heading"] = c[:120]; self.p.blocks.append(c)
        elif tag == "a" and self.link:
            self.p.links.append((self.link[0], norm_ws("".join(self.link[1])))); self.link = None
        elif tag in ("td", "th") and self.tstack:
            t = self.tstack[-1]
            if t["cell"] is not None and t["row"] is not None: t["row"].append(norm_ws("".join(t["cell"])))
            t["cell"] = None
        elif tag == "tr" and self.tstack:
            t = self.tstack[-1]
            if t["row"]: t["rows"].append((t["row"], t.get("ths", 0) == len(t["row"])))
            t["row"], t["ths"] = None, 0
        elif tag == "table" and self.tstack:
            t = self.tstack.pop()
            if t["rows"]: self.p.tables.append((t.get("heading", ""), t["rows"]))
        elif self.tstack and self.tstack[-1]["cell"] is not None and tag in CELL_BREAK: self.tstack[-1]["cell"].append(" ")
        elif tag == "dt" and not self.tstack:
            if self.in_dt: self.in_dt = False; self.flush("dt")
        elif tag == "dd" and not self.tstack:
            self.in_dd = False; self.flush("dd")
        elif (self.in_dt or self.in_dd) and tag in CELL_BREAK and not self.tstack: self.buf.append(" ")
        elif tag in BLOCK and not self.tstack and not self.in_dt and not self.in_dd and not self.in_h: self.flush()

    def handle_data(self, data):
        if self.ld: self.ldbuf.append(data); return
        if self.skip: return
        if self.in_title: self.p.title += data; return
        if self.in_head: return
        if self.link is not None: self.link[1].append(data)
        if self.in_h: self.hbuf.append(data); return
        if self.in_cap: self.capbuf.append(data); return
        if self.tstack and self.tstack[-1]["cell"] is not None: self.tstack[-1]["cell"].append(data)
        else: self.buf.append(data)

    def add_jsonld(self, s):
        try: data = json.loads(s)
        except ValueError: return
        def walk(o, prefix=""):
            if isinstance(o, dict):
                for k, v in o.items():
                    if not k.startswith("@"): walk(v, (prefix + " " + k).strip())
            elif isinstance(o, list):
                for v in o: walk(v, prefix)
            elif o not in (None, ""):
                self.p.blocks.append(f"{prefix}: {o}")
        walk(data)

def parse_html(url, text):
    page = Page(url)
    if "<" not in text[:2000] or not re.search(r"<(html|head|title|body|div|p|table|a)\b", text[:20000], re.I):
        page.blocks = [norm_ws(l) for l in text.splitlines() if norm_ws(l)]; page.title = url; return page
    ps = Parser(page)
    try: ps.feed(text); ps.close(); ps.flush()
    except Exception as e: log("parse warning", repr(e)[:100])
    page.title = norm_ws(page.title)
    return page

class Passage:
    __slots__ = ("text", "url", "title", "tokens", "row", "headers", "score", "is_start")
    def __init__(self, text, url, title, row=None, headers=None, is_start=False):
        self.text, self.url, self.title = text, url, title
        self.tokens, self.row, self.headers, self.score, self.is_start = toks(text), row, headers, 0.0, is_start

def build_passages(page, is_start=False):
    out, seen_txt = [], set()
    def add_p(txt, row=None, headers=None):
        k = txt.strip()
        if not k or k in seen_txt: return
        seen_txt.add(k)
        out.append(Passage(k, page.url, page.title, row=row, headers=headers, is_start=is_start))
    if page.title and page.title != page.url: add_p(f"Page title: {page.title}")
    for b in page.blocks:
        if len(b) > 700:
            cur = ""
            for s in re.split(r"(?<=[.!?])\s+", b):
                if len(cur) + len(s) > 500 and cur: add_p(cur); cur = ""
                cur = (cur + " " + s).strip()
            if cur: add_p(cur)
        else: add_p(b)
    for item in page.tables:
        heading, rows = item if (isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str)) else ("", item)
        headers, body = None, rows
        si = 1 if (len(rows) > 1 and len(rows[0][0]) == 1) else 0
        if len(rows) > si:
            first, is_th = rows[si]
            later_d = any(re.search(r"\d", c) for r in rows[si + 1:] for c in r[0])
            if is_th and len(first) >= 2: headers, body = first, rows[si + 1:]
            elif len(first) >= 3 and len(rows) > si + 1 and all(first) and not any(re.search(r"\d", c) for c in first) and later_d:
                headers, body = first, rows[si + 1:]
        for cells, _ in body:
            if not any(cells): continue
            txt = "; ".join(f"{h}: {c}" for h, c in zip(headers, cells)) if (headers and len(headers) == len(cells)) else " | ".join(cells)
            if heading: txt = f"{heading} — {txt}"
            add_p(txt, row=cells, headers=headers)
    return out

def bm25(passages, qt):
    if not passages or not qt: return
    qset, n = set(qt), len(passages)
    avg = sum(len(p.tokens) for p in passages) / n or 1
    df = Counter()
    for p in passages:
        for t in set(p.tokens): df[t] += 1
    for p in passages:
        tf = Counter(p.tokens)
        s, matched = 0.0, 0
        for t in qset:
            if t in tf:
                matched += 1
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf[t] * 2.2 / (tf[t] + 1.2 * (0.25 + 0.75 * len(p.tokens) / avg))
        tt = set(toks(p.title))
        for t in (tt & qset):
            idf = math.log(1 + (n - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5))
            s += 1.25 * idf
        if qset and (matched or (tt & qset)):
            s += 0.45 * (len((set(p.tokens) | tt) & qset) / len(qset))
        if p.is_start: s += 0.55
        p.score = s

MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
RX = {
    "money": re.compile(r"(?:(?:[$\u20ac\u00a3\u00a5\u20b9\u09f3]|USD|EUR|GBP|BDT|Tk\.?)\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:million|billion|thousand|[kKmMbB])\b)?|\d[\d,]*(?:\.\d+)?\s?(?:USD|EUR|GBP|BDT|Tk|taka|dollars?|euros?)\b)", re.I),
    "percent": re.compile(r"\d+(?:\.\d+)?\s?(?:%|percent\b)", re.I),
    "date": re.compile(rf"(?:\b{MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b|\b\d{{1,2}}(?:st|nd|rd|th)?[\s\-]+{MONTH}\.?,?[\s\-]+\d{{4}}\b|\b\d{{4}}-\d{{2}}-\d{{2}}\b|\b\d{{1,2}}/\d{{1,2}}/\d{{2,4}}\b|\b{MONTH}\.?\s+\d{{4}}\b|\b(?:1[0-9]|20)\d{{2}}\b)", re.I),
    "number": re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?:\s?(?:%|million|billion|thousand|[kKmMbB]\b|GB|TB|MB|GHz|MHz|W|mm|cm|km|kg|g|ms|s|minutes?|hours?|days?|years?))?(?![\w])", re.I),
    "version": re.compile(r"\bv?\d+(?:\.\d+){1,3}(?:[-+][\w.]+)?\b", re.I),
    "name": re.compile(r"\b(?:[A-Z][a-zA-Z'\-]+|[A-Z]\.)(?:\s+(?:de|van|von|bin|al|of|the|[A-Z]\.))?(?:\s+[A-Z][a-zA-Z'\-]+){1,3}\b"),
    "email": re.compile(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+"),
    "phone": re.compile(r"(?<![\d,.])\+?[\d(][\d\s().\-]{7,}\d"),
}
_ISO_DATE_RX = re.compile(r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}$")
NON_PERSON_LEAD = {"the", "this", "our", "for", "new", "more", "about", "first", "last", "see", "read", "check", "use", "pep", "page", "table", "section"}
NON_PERSON_ANY = {"conventions", "documentation", "strings", "system", "systems", "components", "matrix", "guide", "index", "release", "notes", "server", "client", "module", "overview", "reference", "matching", "pattern", "structural"}
GENERIC_Q = {stem(w) for w in "version latest stable release table list current number phone telephone fax mobile cell toll free email address station area total year date percent percentage price cost many much name author ceo founder coach captain director president born head first official support personal home private customer vice chancellor".split()}

def _valid_phone(v):
    v = v.strip()
    if _ISO_DATE_RX.match(v): return False
    if v.count("(") != v.count(")"): return False
    if re.search(r"\(\s*(?:19|20)\d{2}\s*\)$", v): return False
    digits = re.sub(r"\D", "", v)
    if len(digits) < 7 or len(digits) > 15: return False
    if len(digits) == 13 and digits.startswith(("978", "979")): return False
    if not v.startswith("+") and not re.search(r"[\s()]", v) and len(re.findall(r"[-.]", v)) < 2: return False
    return True

def qtype(q):
    ql = q.lower()
    if re.search(r"\b(email|e-mail)\b", ql): return "email"
    if re.search(r"\b(phone|telephone|fax|mobile|cell|toll[- ]?free|contact number|call)\b", ql): return "phone"
    if re.search(r"\bversion\b|\brelease number\b", ql): return "version"
    if re.search(r"\b(price|cost|fee|salary|revenue|worth|budget|charge|pay|funding|valuation)\b", ql): return "money"
    if re.search(r"\b(percent|percentage|rate of|share of)\b|%", ql): return "percent"
    if re.search(r"\bwhen\b|\bwhat (year|date|day)\b|\b(date|year|born|founded|established|released|launched|published|deadline)\b", ql): return "date"
    if re.search(r"\bhow (many|much|long|tall|high|old|big|large|far)\b|\bnumber of\b|\bcount\b|\btotal\b", ql): return "number"
    if re.search(r"^\s*who\b|\bwho (is|was|are|were|designed|created|invented|founded|wrote)\b|\b(ceo|founder|author|director|president|chairman|manager|owner|designer|creator|coach|captain|vice[- ]chancellor|name of the person)\b", ql): return "name"
    return "text"

def near_score(text, span, qset):
    best = 1e9
    for m in re.finditer(r"[A-Za-z0-9]+", text):
        if stem(m.group().lower()) in qset:
            best = min(best, abs(m.start() - span[1]), abs(m.end() - span[0]))
    return 0.0 if best == 1e9 else 1.0 / (1.0 + best / 25.0)

def best_sentence(text, qset):
    best, bs = text, -1
    for s in re.split(r"(?<=[.!?])\s+|\s+\|\s+|;\s+", text):
        ov = len(qset & set(toks(s)))
        if ov > bs: best, bs = s, ov
    res = norm_ws(best)[:320]
    if res.startswith("Page title: ") and ("title" in qset or "titl" in qset):
        return res[len("Page title: "):]
    if ": " in res:
        lp, rp = res.split(": ", 1)
        if rp and not lp.lower().startswith(("http", "https")) and len(lp) <= 60 and (qset & set(toks(lp))):
            return rp.strip()
    return res

def _rare_q_tokens(passages, qt):
    non_num = [t for t in dict.fromkeys(qt) if t and not t[0].isdigit() and t not in GENERIC_Q]
    if len(non_num) <= 1 or not passages:
        return non_num
    df_q = {t: sum(1 for p in passages if t in p.tokens) for t in non_num}
    present = {t: c for t, c in df_q.items() if c > 0}
    if not present:
        return []
    min_c = min(present.values())
    cap = max(min_c * 3, 5)
    n = len(passages)
    return [t for t, c in present.items() if c <= cap and c < max(10, n * 0.25)] or [min(present, key=present.get)]

def _entity_anchor_ok(p, anchors):
    if not anchors: return True
    pt = set(p.tokens) | set(toks(p.title))
    return any(a in pt for a in anchors)

def _ta_matches_kind(val, kind):
    if kind in ("text", "number"):
        return bool(re.search(r"\d", val)) if kind == "number" else True
    if kind == "phone":
        return bool(RX["phone"].search(val)) and _valid_phone(val)
    if kind == "name":
        if any(w.lower() in NON_PERSON_ANY for w in val.split()):
            return False
        return bool(RX["name"].search(val))
    if kind in RX:
        return bool(RX[kind].search(val))
    return True

def table_answer(passages, qt, kind="text", question="", anchors=None):
    qset = set(qt)
    if not qset: return None
    best = None
    for p in passages:
        if not p.row: continue
        if not p.is_start and anchors and not _entity_anchor_ok(p, anchors):
            continue
        label = toks(p.row[0])
        lab_ov = len(qset & set(label)) / len(set(label)) if label else 0
        if lab_ov < 0.5: continue
        if p.headers and len(p.headers) == len(p.row):
            for j in range(1, len(p.row)):
                ht = toks(p.headers[j])
                val = p.row[j]
                if not ht or not val or len(val) > 140: continue
                if kind == "version" and question and re.search(rf"(?<!\d){re.escape(val)}(?!\d)", question): continue
                h_ov = len(qset & set(ht)) / len(set(ht))
                if h_ov >= 0.5 and _ta_matches_kind(val, kind):
                    sc = lab_ov + h_ov + 0.05 * len(set(label)) + (0.35 if p.is_start else 0.0)
                    if not best or sc > best[0]: best = (sc, val, p)
        elif len(p.row) == 2 and p.row[1]:
            val = p.row[1]
            if len(val) > 120 and kind != "text": continue
            if kind == "version" and question and re.search(rf"(?<!\d){re.escape(val)}(?!\d)", question): continue
            if kind in ("email", "phone", "money", "percent", "name", "version") and not _ta_matches_kind(val, kind):
                continue
            sc = lab_ov + 0.6 + 0.05 * len(set(label)) + (0.35 if p.is_start else 0.0)
            if not best or sc > best[0]: best = (sc, val, p)
    return best

ROLE_LEAD_RX = re.compile(r"^(?:Author|Authors|CEO|Founder|Designed by|Created by|Developer|Maintainer|Coach|Head coach|Captain|Vice[- ]Chancellor|Director|President|Editor)\b", re.I)

def extract_answer(passages, question):
    STATE["question"] = question
    qt = toks(question); qset = set(qt); bm25(passages, qt)
    ranked = sorted(passages, key=lambda p: p.score, reverse=True)
    if not ranked or ranked[0].score <= 0: return None
    kind = qtype(question)
    start_titles = {t for p in passages if p.is_start for t in toks(p.title)}
    q_non_num = [t for t in dict.fromkeys(qt) if t and not t[0].isdigit() and t not in GENERIC_Q]
    start_entities = [t for t in q_non_num if t in start_titles]
    anchors = start_entities if start_entities else _rare_q_tokens(passages, qt)
    ta = table_answer(passages, qt, kind=kind, question=question, anchors=anchors)
    if ta and ta[0] >= 1.9:
        return {"answer": ta[1], "source": ta[2].url, "confidence": min(1.0, ta[0] / 2.2), "evidence": ta[2].text}
    q_rare_v = _rare_q_tokens(passages, qt) if kind == "version" else []
    top, best = ranked[:12], None
    max_s = top[0].score or 1.0
    for p in top:
        if not p.is_start and anchors and not _entity_anchor_ok(p, anchors):
            continue
        s_rel = p.score / max_s
        if kind == "text":
            cand = (best_sentence(p.text, qset), s_rel, p)
            if not best or cand[1] > best[1]: best = cand
            continue
        for rk in [kind] + (["number"] if kind in ("money", "percent") else []):
            for m in RX[rk].finditer(p.text):
                val = m.group().strip(" ,.;")
                if rk == "phone" and not _valid_phone(val): continue
                if rk == "version" and re.search(rf"(?<!\d){re.escape(val.lstrip('vV'))}(?!\d)", question):
                    continue
                if kind == "money" and rk == "number":
                    if re.fullmatch(r"\d{1,2}", val): continue
                    ctx = p.text[max(0, m.start() - 18):min(len(p.text), m.end() + 18)]
                    if re.search(rf"\b{MONTH}\b", ctx, re.I): continue
                if kind == "date" and re.fullmatch(r"(?:1[0-9]|20)\d{2}", val) and re.search(r"\b" + re.escape(val) + r"\b\s*(?:users|employees|items)", p.text): continue
                if kind == "name":
                    words = [w.lower() for w in val.split()]
                    if words[0] in NON_PERSON_LEAD or any(w in NON_PERSON_ANY for w in words): continue
                sc = 1.6 * s_rel + 0.6 * near_score(p.text, m.span(), qset) - (0.8 if rk != kind else 0)
                if kind == "version":
                    if q_rare_v:
                        sc += 1.0 if any(t in p.tokens for t in q_rare_v) else -0.8
                    after_arrow = re.search(r"(?:⇒|->)\s*" + re.escape(val), p.text)
                    before_arrow = re.search(re.escape(val) + r"\s*(?:⇒|->)", p.text)
                    if after_arrow: sc += 0.35
                    elif before_arrow: sc -= 0.35
                    elif p.row and "⇒" not in p.text and "->" not in p.text: sc += 0.30
                if kind == "name":
                    if p.title and val.lower() in p.title.lower():
                        sc -= 1.5
                    if ROLE_LEAD_RX.match(p.text):
                        sc += 0.6
                if not best or sc > best[1]: best = (val, sc, p)
    if not best:
        if kind in ("email", "phone", "version", "money", "percent"): return None
        best = (best_sentence(top[0].text, qset), 0.3, top[0])
    conf = max(0.05, min(0.95, best[1] / 2.2))
    if ta and ta[0] >= 1.0 and ta[0] / 2.2 > conf:
        return {"answer": ta[1], "source": ta[2].url, "confidence": min(1.0, ta[0] / 2.2), "evidence": ta[2].text}
    return {"answer": best[0], "source": best[2].url, "confidence": conf, "evidence": best[2].text}

SKIP_EXT = re.compile(r"\.(jpe?g|png|gif|svg|webp|ico|css|js|zip|gz|tar|mp[34]|avi|mov|pdf|docx?|xlsx?|pptx?|woff2?|ttf|exe|dmg)(\?|$)", re.I)
NOISE_URL = re.compile(r"/(?:Special|Talk|User|User_talk|Wikipedia|Portal|Help|File|Template|Template_talk|Category|Category_talk):|[?&](?:action=edit|oldid=|diff=)|/wiki/(?:Telephone_number|Software_release_life_cycle|Post-money_valuation|Main_Page)$", re.I)
DOC_VER_RX = re.compile(r"/(?:en|docs)/(latest|stable|[\d]+\.[\d]+[^/]*)/", re.I)

def host(u):
    h = urlparse(u).netloc.lower()
    return h[4:] if h.startswith("www.") else h

def link_score(href, text, qset, start_ver=None):
    t = set(toks(text)) | set(toks(unquote(urlparse(href).path).replace("/", " ").replace("-", " ").replace("_", " ")))
    s = len(qset & t) * 2.0 + (0.3 if re.search(r"\b(next|more|details?|specs?|pricing|about|contact|faq|docs?)\b", text.lower()) else 0.0)
    if start_ver:
        m = DOC_VER_RX.search(href)
        if m:
            s += 0.5 if m.group(1).lower() == start_ver else -6.0
    return s

def search_fallback(question, timeout):
    _, body = fetch("https://html.duckduckgo.com/html/?q=" + quote_plus(question), min(timeout, 6))
    urls = []
    if body:
        for m in re.finditer(r'href="([^"]+)"', body):
            h = html.unescape(m.group(1))
            if "uddg=" in h: h = unquote(parse_qs(urlparse(h).query).get("uddg", [""])[0])
            if h.startswith("http") and "duckduckgo.com" not in h and h not in urls: urls.append(h)
    return urls[:3]

def _canon(u):
    u = urldefrag(u)[0]
    return (u.split("?")[0] if u.startswith("file://") else u).rstrip("/")

def _matching_urls(passages, ans, primary_url):
    al = ans.lower()
    af = al.replace(",", "")
    best_sc = max((p.score for p in passages), default=0.0)
    cutoff = best_sc * 0.75 if best_sc > 0 else 0.0
    hits = [
        p.url for p in sorted(passages, key=lambda p: p.score, reverse=True)
        if p.score > 0 and p.score >= cutoff and (al in p.text.lower() or af in p.text.lower().replace(",", ""))
    ]
    return list(dict.fromkeys(([primary_url] if primary_url else []) + hits))[:3]

def crawl(question, start_urls):
    STATE["question"] = question
    root_dir, scan_dir, start_ver = None, False, None
    for u in start_urls:
        mv = DOC_VER_RX.search(u)
        if mv and not start_ver:
            start_ver = mv.group(1).lower()
        if u.startswith("file://"):
            pth = url2pathname(unquote(urlparse(u).path))
            scan_dir = u.endswith("#__dir__") or u.endswith("/") or os.path.isdir(pth)
            root_dir = pth if os.path.isdir(pth) else os.path.dirname(pth)
            break
    qset = set(toks(question))
    seen, passages, order, heap = set(), [], 0, []
    for u in start_urls:
        heapq.heappush(heap, (-100.0, order, u, 0)); order += 1
    if scan_dir and root_dir and os.path.isdir(root_dir):
        lh = []
        for r, _, files in os.walk(root_dir):
            for fn in sorted(files):
                if fn.lower().endswith((".html", ".htm")):
                    fu = "file://" + quote(os.path.abspath(os.path.join(r, fn)), safe="/:")
                    lh.append((link_score(fu, fn.rsplit(".", 1)[0].replace("-", " ").replace("_", " "), qset), fu))
        for sc, fu in sorted(lh, reverse=True)[:MAX_PAGES * 2]:
            heapq.heappush(heap, (-(sc * 0.5 - 0.1), order, fu, 1)); order += 1
    if not heap:
        for u in search_fallback(question, left() - SAFETY):
            heapq.heappush(heap, (-50.0, order, u, 0)); order += 1
    pages = 0
    while heap and pages < MAX_PAGES and left() > SAFETY + 0.5:
        _, _, url, depth = heapq.heappop(heap)
        key = _canon(url)
        if key in seen: continue
        seen.add(key)
        final, text = fetch(url, min(7.0, left() - SAFETY))
        if not text: continue
        seen.add(_canon(final)); pages += 1
        page = parse_html(final, text)
        passages.extend(build_passages(page, is_start=(depth == 0)))
        res = extract_answer(passages, question)
        if res:
            STATE.update(
                answer=res["answer"],
                source=res["source"],
                sources=_matching_urls(passages, res["answer"], res["source"]),
                confidence=round(res["confidence"], 3),
                evidence=res.get("evidence", ""),
            )
            log(f"[{time.time()-T0:5.1f}s] page {pages} {final} -> {res['answer']!r} conf={res['confidence']:.2f}")
        if depth < 3:
            for href, ta in page.links:
                if not href or href.startswith(("mailto:", "javascript:", "tel:", "#")) or SKIP_EXT.search(href) or NOISE_URL.search(href): continue
                nu = urljoin(final, href)
                if root_dir and final.startswith("file://") and href.startswith("/") and not href.startswith("//"):
                    nu = "file://" + quote(os.path.join(root_dir, href.split("#")[0].split("?")[0].lstrip("/")), safe="/:")
                if host(nu) != host(final) and not nu.startswith("file://"): continue
                if _canon(nu) in seen: continue
                heapq.heappush(heap, (-(link_score(nu, ta, qset, start_ver=start_ver) + 0.01 * (3 - depth)), order, nu, depth + 1)); order += 1
        if res and res["confidence"] >= 0.95 and pages >= min(MAX_PAGES, 4) and (-heap[0][0] if heap else 0.0) < 2.0:
            break
    return passages

def _cand_matches_kind(p, kind, q, q_rare=None):
    if kind == "money":
        return bool(RX["money"].search(p.text))
    if kind == "name":
        if p.text.startswith("Page title:") or re.match(r"^\s*(?:Source\s*:)?\s*https?://", p.text, re.I):
            return False
        if p.title and p.text.strip().lower() in p.title.lower():
            return False
        return bool(RX["name"].search(p.text))
    if kind == "version":
        if q_rare and not any(t in p.tokens for t in q_rare):
            return False
        for m in RX["version"].finditer(p.text):
            if not re.search(rf"(?<!\d){re.escape(m.group().lstrip('vV'))}(?!\d)", q):
                return True
        return False
    return False

def top_candidates(passages, limit=8):
    q = STATE.get("question", "")
    kind = qtype(q) if q else "text"
    ranked = sorted(passages, key=lambda p: p.score, reverse=True)
    cands, seen = [], set()
    ev, src = STATE.get("evidence", ""), STATE.get("source", "")
    if ev and STATE.get("confidence", 0) >= 0.4:
        if not (kind == "name" and re.match(r"^\s*(?:Source\s*:)?\s*https?://", ev, re.I)):
            seen.add(ev); cands.append((ev, src))
    if kind in ("money", "name", "version"):
        q_rare_v = _rare_q_tokens(passages, toks(q)) if kind == "version" else None
        matched_ps = [p for p in ranked[:150] if _cand_matches_kind(p, kind, q, q_rare_v)]
        if kind == "version":
            matched_ps.sort(key=lambda p: (("⇒" not in p.text and "->" not in p.text), p.score), reverse=True)
        elif kind == "name":
            matched_ps.sort(key=lambda p: (bool(ROLE_LEAD_RX.match(p.text)), p.score), reverse=True)
        for p in matched_ps:
            if p.text in seen: continue
            seen.add(p.text); cands.append((p.text, p.url))
            if len(cands) >= min(4, limit): break
    start_titles = {t for p in passages if p.is_start for t in toks(p.title)}
    q_non_num = [t for t in dict.fromkeys(toks(q)) if t and not t[0].isdigit() and t not in GENERIC_Q] if q else []
    anchors = [t for t in q_non_num if t in start_titles] or (_rare_q_tokens(passages, toks(q)) if q else [])
    for p in ranked:
        if p.text in seen: continue
        if kind == "name" and re.match(r"^\s*(?:Source\s*:)?\s*https?://", p.text, re.I): continue
        if not p.is_start and anchors and not _entity_anchor_ok(p, anchors) and len(cands) >= 2: continue
        seen.add(p.text); cands.append((p.text, p.url))
        if len(cands) >= limit: break
    return cands

def refine_with_llm(question, passages):
    if LLM is None or not passages: return
    if not LLM.wait(max(0.0, left() - SAFETY - 1.0)):
        log("llm not ready:", LLM.error or "still loading"); return
    res = llm_mod.pick(LLM, question, top_candidates(passages, limit=8))
    if res:
        ans, url, _ = res
        log(f"llm answer {ans!r} (rules said {STATE.get('answer')!r})")
        STATE.update(answer=ans, source=url, confidence=0.9, sources=_matching_urls(passages, ans, url))
    else:
        log("llm gave no grounded answer; keeping rule-based answer")
        if STATE.get("confidence", 0.0) < 0.35:
            STATE.update(answer="", source="", sources=[], confidence=0.0)

def run(question, start_urls):
    passages = crawl(question, start_urls)
    try: refine_with_llm(question, passages)
    except TimeoutError: raise
    except Exception as e: log("llm step failed:", repr(e)[:150])

Q_KEYS = ("question", "query", "prompt", "request", "task", "text", "q", "instruction", "description")
U_KEYS = ("url", "start_url", "starturl", "website", "site", "start", "page", "link", "saved_copy", "path", "base_url", "corpus", "urls")
ID_KEYS = ("id", "query_id", "queryid", "qid", "question_id", "task_id", "find_id", "findid")

def task_from_obj(o):
    low = {str(k).lower(): v for k, v in o.items()}
    q = next((low[k].strip() for k in Q_KEYS if isinstance(low.get(k), str) and low[k].strip()), "")
    if not q: return None
    urls = []
    for k in U_KEYS:
        v = low.get(k)
        if isinstance(v, str) and v.strip(): urls.append(v.strip())
        elif isinstance(v, list): urls.extend(x for x in v if isinstance(x, str))
    tid = next((str(low[k]) for k in ID_KEYS if low.get(k) not in (None, "")), "")
    return {"id": tid, "question": q, "urls": urls}

def collect_tasks(o, out):
    if isinstance(o, list):
        for v in o: collect_tasks(v, out)
    elif isinstance(o, dict):
        t = task_from_obj(o)
        if t: out.append(t)
        else:
            for v in o.values():
                if isinstance(v, (dict, list)): collect_tasks(v, out)

def read_text(p):
    with open(p, encoding="utf-8") as f: return f.read()

def load_raw(raw, tasks):
    raw = raw.strip()
    if not raw: return
    try: collect_tasks(json.loads(raw), tasks); return
    except ValueError: pass
    parsed = False
    for line in raw.splitlines():
        try: collect_tasks(json.loads(line), tasks); parsed = True
        except ValueError: pass
    if not parsed: tasks.append({"id": "", "question": raw, "urls": []})

def parse_input():
    argv = sys.argv[1:]
    if len(argv) >= 2 and argv[0] in ("python", "python3") and argv[1].endswith("app.py"):
        argv = argv[2:]
    q, tid, outdir, urls, raws, rest, index_mode = "", "", "", [], [], [], False
    i = 0
    while i < len(argv):
        a = argv[i]
        if "=" in a and a.startswith("--"):
            a, fv = a.split("=", 1)
            step = 1
        else:
            fv = argv[i + 1] if i + 1 < len(argv) else ""
            step = 2
        if a in ("--question", "--query", "-q", "--description", "--desc", "--prompt", "--task"): q = fv; i += step
        elif a in ("--index",): index_mode = True; urls.append(fv); i += step
        elif a in ("--url", "-u", "--start-url", "--start_url", "--corpus"): urls.append(fv); i += step
        elif a in ("--id", "--query-id", "--query_id", "--qid", "--find-id", "--find_id", "--task-id", "--task_id"): tid = fv; i += step
        elif a in ("--output", "--output-dir", "--output_dir", "-o"): outdir = fv; i += step
        elif a in ("--input", "--input-file", "--input_file", "--tasks", "-i", "--input-json", "--input_json"):
            raws.append(read_text(fv) if os.path.isfile(fv) else fv); i += step
        else: rest.append(argv[i]); i += 1
    tasks = []
    if q: tasks.append({"id": tid, "question": q, "urls": urls})
    for r in raws: load_raw(r, tasks)
    if not tasks and rest:
        if len(rest) == 1 and os.path.isfile(rest[0]) and rest[0].lower().endswith((".json", ".jsonl", ".txt")):
            load_raw(read_text(rest[0]), tasks)
        else: load_raw(" ".join(rest), tasks)
    if not tasks and not index_mode and not sys.stdin.isatty():
        try:
            import select
            if select.select([sys.stdin], [], [], 0.5)[0]: load_raw(sys.stdin.read(), tasks)
        except Exception: pass
    if not tasks and not index_mode and (os.environ.get("QUESTION") or os.environ.get("QUERY")):
        tasks.append({"id": os.environ.get("QUERY_ID", ""), "question": os.environ.get("QUESTION") or os.environ.get("QUERY"), "urls": []})
    if not tasks and not index_mode:
        for d in ("/app/input", "/input"):
            if os.path.isdir(d):
                for fn in sorted(os.listdir(d)):
                    if fn.endswith((".json", ".jsonl")): load_raw(read_text(os.path.join(d, fn)), tasks)
    if not tasks and not index_mode and tid:
        tasks.append({"id": tid, "question": "", "urls": urls})
    extra = urls + ([os.environ["URL"]] if os.environ.get("URL") else [])
    out = []
    for n, t in enumerate(tasks, 1):
        us = list(t["urls"]) or list(extra)
        qq = t["question"]
        us += [m.group().rstrip(".,;") for m in re.finditer(r"https?://[^\s\"'<>)\]]+", qq)]
        qc = norm_ws(re.sub(r"https?://[^\s\"'<>)\]]+", " ", qq)) or qq
        out.append({"id": t["id"] or tid or f"q{n}", "question": qc, "urls": list(dict.fromkeys(to_url(u) for u in us if u))})
    return out, (outdir or os.environ.get("OUTPUT_DIR") or "/app/output"), index_mode

def result_obj():
    ans = norm_ws(str(STATE.get("answer", "") or ""))
    if not ans:
        return {"answer": "", "source_urls": []}
    src = str(STATE.get("source", "") or "").strip()
    urls = [u for u in ([src] + list(STATE.get("sources", []))) if isinstance(u, str) and u.strip()]
    return {"answer": ans, "source_urls": list(dict.fromkeys(urls))}

def write_result(outdir, tid, obj):
    try:
        os.makedirs(outdir, exist_ok=True)
        safe = re.sub(r"[^\w.\-]", "_", tid)[:100] or "q"
        path = os.path.join(outdir, f"{safe}_output.json")
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f: json.dump(obj, f, ensure_ascii=False)
        os.replace(tmp, path)
    except OSError as e: log("could not write output file:", repr(e)[:100])

def on_alarm(signum, frame): raise TimeoutError()

def init_llm():
    if llm_mod is None or llm_mod.BACKEND == "off": return None
    c = llm_mod.SocketClient()
    if c.is_available(): log("using resident socket llm:", c.sock_path); return c
    try:
        inst = llm_mod.LLM(); inst.start(); return inst
    except Exception as e: log("llm init failed:", repr(e)[:100]); return None

def main():
    global T0, LLM
    try: tasks, outdir, index_mode = parse_input()
    except Exception as e: log("input error:", repr(e)); tasks, outdir, index_mode = [], os.environ.get("OUTPUT_DIR") or "/app/output", False
    if index_mode and not tasks:
        if llm_mod is not None and llm_mod.BACKEND != "off" and not llm_mod.SocketClient().is_available():
            sp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "server.py")
            if os.path.isfile(sp): subprocess.Popen([sys.executable, sp], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        print(json.dumps({"status": "indexed"}, ensure_ascii=False), flush=True); return
    if not tasks: print(json.dumps(result_obj(), ensure_ascii=False), flush=True); return
    try: signal.signal(signal.SIGALRM, on_alarm); have_alarm = True
    except (ValueError, AttributeError): have_alarm = False
    if any(t["question"] for t in tasks):
        LLM = init_llm()
    for t in tasks:
        T0 = time.time()
        STATE.update(answer="", source="", sources=[], confidence=0.0, evidence="", question="")
        write_result(outdir, t["id"], result_obj())
        if not t["question"]:
            obj = result_obj()
            write_result(outdir, t["id"], obj)
            print(json.dumps(obj, ensure_ascii=False), flush=True)
            continue
        try:
            if have_alarm: signal.setitimer(signal.ITIMER_REAL, max(1.0, DEADLINE - 3.0))
            log("question:", t["question"], "| urls:", t["urls"])
            run(t["question"], t["urls"])
        except TimeoutError: log("deadline reached - answering with best so far")
        except Exception as e: log("error:", repr(e))
        finally:
            if have_alarm:
                try: signal.setitimer(signal.ITIMER_REAL, 0)
                except Exception: pass
        obj = result_obj()
        write_result(outdir, t["id"], obj)
        print(json.dumps(obj, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    try: main()
    finally:
        try: sys.stdout.flush(); sys.stderr.flush()
        except Exception: pass
        os._exit(0)