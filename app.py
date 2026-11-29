#!/usr/bin/env python3
"""Exact Web Answer Agent - AMD AI League Match 4 (Intelligent Web Information Retrieval).

Reads a natural-language request (argv / stdin / env, JSON or plain text), navigates the
given website (live URL, file:// URL, local file or saved directory), and prints ONE JSON
object with the single specific value asked for plus the page it came from.

Pure standard library: no downloads at start-up, no GPU needed, never crashes,
always answers before its internal deadline.
"""
import gzip
import heapq
import html
import json
import math
import os
import re
import signal
import sys
import time
import zlib
from collections import Counter
from html.parser import HTMLParser
from urllib.error import URLError
from urllib.parse import parse_qs, quote, quote_plus, unquote, urldefrag, urljoin, urlparse
from urllib.request import Request, url2pathname, urlopen

DEADLINE = float(os.environ.get("AGENT_DEADLINE", "24"))  # hard limit (seconds)
SAFETY = 3.0  # stop working this many seconds before the deadline
MAX_PAGES = int(os.environ.get("AGENT_MAX_PAGES", "12"))
MAX_BYTES = 2_500_000
UA = "Mozilla/5.0 (compatible; ExactWebAnswerAgent/1.0)"
T0 = time.time()
try:
    import llm as llm_mod  # optional local LLM; absent/unusable -> pure rule-based path
except Exception:  # noqa
    llm_mod = None
LLM = None

STATE = {"answer": "", "source": "", "sources": [], "confidence": 0.0}


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def left():
    return DEADLINE - (time.time() - T0)


# ----------------------------------------------------------------------------- text utils
STOP = set(
    """a an the of in on at to for from by with and or is are was were be been being do does did
    what which who whom whose when where why how this that these those it its as into than then
    there their they them you your i me my we our us can could should would will shall may might
    please tell find give show get provide state according page website site web listed list
    exact value specific one current currently
    """.split()
)


def stem(w):
    for suf in ("ing", "edly", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def toks(s, keep_stop=False):
    out = []
    for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", s.lower()):
        if not keep_stop and w in STOP:
            continue
        out.append(stem(w))
    return out


def norm_ws(s):
    return re.sub(r"\s+", " ", s.replace("\xa0", " ")).strip()


# ----------------------------------------------------------------------------- fetching
def decode(raw, ctype):
    enc = None
    m = re.search(r"charset=([\w\-]+)", ctype or "", re.I)
    if m:
        enc = m.group(1)
    if not enc:
        m = re.search(rb"<meta[^>]+charset=[\"']?([\w\-]+)", raw[:4096], re.I)
        if m:
            enc = m.group(1).decode("ascii", "ignore")
    for e in (enc, "utf-8", "latin-1"):
        if not e:
            continue
        try:
            return raw.decode(e)
        except (LookupError, UnicodeDecodeError):
            continue
    return raw.decode("utf-8", "replace")


def to_url(u):
    """Accept http(s) URLs, file:// URLs and local paths."""
    u = u.strip()
    if re.match(r"^[a-z][a-z0-9+.\-]*://", u, re.I):
        return u
    if os.path.exists(u):
        p = os.path.abspath(u)
        if os.path.isdir(p):
            for n in ("index.html", "index.htm"):
                if os.path.exists(os.path.join(p, n)):
                    p = os.path.join(p, n)
                    break
        return "file://" + quote(p, safe="/:")
    if re.match(r"^[\w\-]+(\.[\w\-]+)+(/|$)", u):
        return "https://" + u
    return u


def fetch(url, timeout):
    """Return (final_url, text) or (url, None)."""
    try:
        if url.startswith("file://"):
            path = url2pathname(unquote(urlparse(url).path))
            if os.path.isdir(path):
                path = os.path.join(path, "index.html")
            with open(path, "rb") as f:
                return url, decode(f.read(MAX_BYTES), "")
        req = Request(url, headers={"User-Agent": UA, "Accept": "text/html,application/xhtml+xml,text/plain,*/*;q=0.8",
                                    "Accept-Encoding": "gzip, deflate", "Accept-Language": "en"})
        with urlopen(req, timeout=max(1.0, timeout)) as r:
            ctype = r.headers.get("Content-Type", "")
            if re.search(r"(image|video|audio|font|zip|octet-stream|pdf)", ctype, re.I):
                return url, None
            raw = r.read(MAX_BYTES)
            enc = (r.headers.get("Content-Encoding") or "").lower()
            if enc == "gzip":
                raw = gzip.decompress(raw)
            elif enc == "deflate":
                try:
                    raw = zlib.decompress(raw)
                except zlib.error:
                    raw = zlib.decompress(raw, -zlib.MAX_WBITS)
            return r.geturl(), decode(raw, ctype)
    except (URLError, OSError, ValueError, EOFError, zlib.error) as e:
        log("fetch failed", url, repr(e)[:120])
        return url, None


# ----------------------------------------------------------------------------- html parsing
BLOCK = {"p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "dt", "dd", "br",
         "blockquote", "pre", "figcaption", "caption", "header", "footer", "main", "aside", "ul", "ol",
         "details", "summary", "address"}
SKIP = {"script", "style", "noscript", "template", "svg", "head"}


class Page:
    def __init__(self, url):
        self.url = url
        self.title = ""
        self.blocks = []  # plain text blocks
        self.tables = []  # list of list-of-rows
        self.links = []  # (href, anchor text)


class Parser(HTMLParser):
    def __init__(self, page):
        super().__init__(convert_charrefs=True)
        self.p = page
        self.buf = []
        self.skip = 0
        self.in_title = False
        self.tstack = []  # each: {"rows": [], "row": None, "cell": None, "th": False}
        self.link = None
        self.ld = None
        self.ldbuf = []

    def flush(self):
        t = norm_ws(" ".join(self.buf))
        self.buf = []
        if len(t) >= 2:
            self.p.blocks.append(t)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "script":
            if "ld+json" in (a.get("type") or ""):
                self.ld = True
                self.ldbuf = []
            self.skip += 1
            return
        if tag in SKIP:
            self.skip += 1
            return
        if self.skip:
            return
        if tag == "title":
            self.in_title = True
        elif tag == "meta" and (a.get("name") or a.get("property") or "").lower() in ("description", "og:description"):
            if a.get("content"):
                self.p.blocks.append(norm_ws(a["content"]))
        elif tag == "a" and a.get("href"):
            self.link = [a["href"], []]
        elif tag == "img" and a.get("alt"):
            self.buf.append(a["alt"])
        elif tag == "table":
            self.flush()
            self.tstack.append({"rows": [], "row": None, "cell": None, "th": False})
        elif tag == "tr" and self.tstack:
            self.tstack[-1]["row"] = []
        elif tag in ("td", "th") and self.tstack:
            t = self.tstack[-1]
            if t["row"] is None:
                t["row"] = []
            t["cell"] = []
            t["th"] = tag == "th"
            if tag == "th":
                t.setdefault("ths", 0)
                t["ths"] += 1
        elif tag in BLOCK and not self.tstack:
            self.flush()

    def handle_endtag(self, tag):
        if tag == "script":
            if self.ld:
                self.add_jsonld("".join(self.ldbuf))
                self.ld = None
            self.skip = max(0, self.skip - 1)
            return
        if tag in SKIP:
            self.skip = max(0, self.skip - 1)
            return
        if self.skip:
            return
        if tag == "title":
            self.in_title = False
        elif tag == "a" and self.link:
            self.p.links.append((self.link[0], norm_ws(" ".join(self.link[1]))))
            self.link = None
        elif tag in ("td", "th") and self.tstack:
            t = self.tstack[-1]
            if t["cell"] is not None and t["row"] is not None:
                t["row"].append(norm_ws(" ".join(t["cell"])))
            t["cell"] = None
        elif tag == "tr" and self.tstack:
            t = self.tstack[-1]
            if t["row"]:
                t["rows"].append((t["row"], t.get("ths", 0) == len(t["row"])))
            t["row"] = None
            t["ths"] = 0
        elif tag == "table" and self.tstack:
            t = self.tstack.pop()
            if t["rows"]:
                self.p.tables.append(t["rows"])
        elif tag in BLOCK and not self.tstack:
            self.flush()

    def handle_data(self, data):
        if self.ld:
            self.ldbuf.append(data)
            return
        if self.skip:
            return
        if self.in_title:
            self.p.title += data
            return
        if self.link is not None:
            self.link[1].append(data)
        if self.tstack and self.tstack[-1]["cell"] is not None:
            self.tstack[-1]["cell"].append(data)
        else:
            self.buf.append(data)

    def add_jsonld(self, s):
        try:
            data = json.loads(s)
        except ValueError:
            return

        def walk(o, prefix=""):
            if isinstance(o, dict):
                for k, v in o.items():
                    if k.startswith("@"):
                        continue
                    walk(v, (prefix + " " + k).strip())
            elif isinstance(o, list):
                for v in o:
                    walk(v, prefix)
            elif o not in (None, ""):
                self.p.blocks.append(f"{prefix}: {o}")

        walk(data)


def parse_html(url, text):
    page = Page(url)
    if "<" not in text[:2000] or not re.search(r"<(html|body|div|p|table|a)\b", text[:20000], re.I):
        page.blocks = [norm_ws(l) for l in text.splitlines() if norm_ws(l)]  # plain text
        page.title = url
        return page
    ps = Parser(page)
    try:
        ps.feed(text)
        ps.close()
        ps.flush()
    except Exception as e:  # malformed html must never kill the run
        log("parse warning", repr(e)[:100])
    page.title = norm_ws(page.title)
    return page


# ----------------------------------------------------------------------------- passages / BM25
class Passage:
    __slots__ = ("text", "url", "title", "tokens", "row", "headers", "score")

    def __init__(self, text, url, title, row=None, headers=None):
        self.text, self.url, self.title = text, url, title
        self.tokens = toks(text)
        self.row, self.headers, self.score = row, headers, 0.0


def build_passages(page):
    out = []
    for b in page.blocks:
        if len(b) > 700:  # split long blocks into sentence windows
            sents = re.split(r"(?<=[.!?])\s+", b)
            cur = ""
            for s in sents:
                if len(cur) + len(s) > 500 and cur:
                    out.append(Passage(cur, page.url, page.title))
                    cur = ""
                cur = (cur + " " + s).strip()
            if cur:
                out.append(Passage(cur, page.url, page.title))
        else:
            out.append(Passage(b, page.url, page.title))
    for rows in page.tables:
        headers = None
        body = rows
        if rows:
            first = rows[0][0]
            later_digits = any(re.search(r"\d", c) for r in rows[1:] for c in r[0])
            if rows[0][1] and len(first) >= 2:
                headers, body = first, rows[1:]
            elif len(first) >= 3 and len(rows) > 1 and all(first) and not any(re.search(r"\d", c) for c in first) and later_digits:
                headers, body = first, rows[1:]
        for cells, _ in body:
            if not any(cells):
                continue
            if headers and len(headers) == len(cells):
                txt = "; ".join(f"{h}: {c}" for h, c in zip(headers, cells))
            else:
                txt = " | ".join(cells)
            out.append(Passage(txt, page.url, page.title, row=cells, headers=headers))
    return out


def bm25(passages, qt):
    if not passages or not qt:
        return
    n = len(passages)
    avg = sum(len(p.tokens) for p in passages) / n or 1
    df = Counter()
    for p in passages:
        for t in set(p.tokens):
            df[t] += 1
    for p in passages:
        tf = Counter(p.tokens)
        s = 0.0
        for t in set(qt):
            if t in tf:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf[t] * 2.2 / (tf[t] + 1.2 * (0.25 + 0.75 * len(p.tokens) / avg))
        # small title bonus
        tt = set(toks(p.title))
        s += 0.15 * len(tt & set(qt))
        p.score = s


# ----------------------------------------------------------------------------- answer extraction
MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
RX = {
    "money": re.compile(r"(?:(?:[$€£¥₹৳]|USD|EUR|GBP|BDT|Tk\.?)\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:million|billion|thousand|[kKmMbB])\b)?|\d[\d,]*(?:\.\d+)?\s?(?:USD|EUR|GBP|BDT|Tk|taka|dollars?|euros?)\b)", re.I),
    "percent": re.compile(r"\d+(?:\.\d+)?\s?(?:%|percent\b)", re.I),
    "date": re.compile(
        rf"(?:\b{MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b|\b\d{{1,2}}(?:st|nd|rd|th)?\s+{MONTH}\.?,?\s+\d{{4}}\b|\b\d{{4}}-\d{{2}}-\d{{2}}\b|\b\d{{1,2}}/\d{{1,2}}/\d{{2,4}}\b|\b{MONTH}\.?\s+\d{{4}}\b|\b(?:1[0-9]|20)\d{{2}}\b)",
        re.I),
    "number": re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?:\s?(?:%|million|billion|thousand|[kKmMbB]\b|GB|TB|MB|GHz|MHz|W|mm|cm|km|kg|g|ms|s|minutes?|hours?|days?|years?))?(?![\w])", re.I),
    "version": re.compile(r"\bv?\d+(?:\.\d+){1,3}(?:[-+][\w.]+)?\b", re.I),
    "name": re.compile(r"\b(?:[A-Z][a-z]+\.?(?:\s+(?:de|van|von|bin|al|of|the))?\s+){1,3}[A-Z][a-z]+\b"),
    "email": re.compile(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+"),
    "phone": re.compile(r"\+?\d[\d\s().\-]{7,}\d"),
}


def qtype(q):
    ql = q.lower()
    if re.search(r"\b(email|e-mail)\b", ql):
        return "email"
    if re.search(r"\b(phone|telephone|contact number|call)\b", ql):
        return "phone"
    if re.search(r"\bversion\b|\brelease number\b", ql):
        return "version"
    if re.search(r"\b(price|cost|fee|salary|revenue|worth|budget|charge|pay|funding|valuation)\b", ql):
        return "money"
    if re.search(r"\b(percent|percentage|rate of|share of)\b|%", ql):
        return "percent"
    if re.search(r"\bwhen\b|\bwhat (year|date|day)\b|\b(date|year|born|founded|established|released|launched|published|deadline)\b", ql):
        return "date"
    if re.search(r"\bhow (many|much|long|tall|high|old|big|large|far)\b|\bnumber of\b|\bcount\b|\btotal\b", ql):
        return "number"
    if re.search(r"^\s*who\b|\bwho (is|was|are|were)\b|\b(ceo|founder|author|director|president|chairman|manager|owner|name of the person)\b", ql):
        return "name"
    return "text"


def near_score(text, span, qset):
    """Higher when query tokens are close to the candidate span."""
    best = 1e9
    for m in re.finditer(r"[A-Za-z0-9]+", text):
        if stem(m.group().lower()) in qset:
            d = min(abs(m.start() - span[1]), abs(m.end() - span[0]))
            best = min(best, d)
    return 0.0 if best == 1e9 else 1.0 / (1.0 + best / 25.0)


def best_sentence(text, qset):
    sents = re.split(r"(?<=[.!?])\s+|\s+\|\s+|;\s+", text)
    best, bs = text, -1
    for s in sents:
        ov = len(qset & set(toks(s)))
        if ov > bs:
            best, bs = s, ov
    return norm_ws(best)[:320]


def table_answer(passages, qt):
    """Look for the cell addressed by (row label, column header) in the question."""
    qset = set(qt)
    if not qset:
        return None
    best = None
    for p in passages:
        if not p.row:
            continue
        label = toks(p.row[0])
        lab_ov = len(qset & set(label)) / len(set(label)) if label else 0
        if lab_ov < 0.5:
            continue
        if p.headers and len(p.headers) == len(p.row):
            for j in range(1, len(p.row)):
                ht = toks(p.headers[j])
                if not ht or not p.row[j]:
                    continue
                h_ov = len(qset & set(ht)) / len(set(ht))
                if h_ov >= 0.5:
                    sc = lab_ov + h_ov + 0.05 * len(set(label))
                    if not best or sc > best[0]:
                        best = (sc, p.row[j], p)
        elif len(p.row) == 2 and p.row[1]:
            sc = lab_ov + 0.6 + 0.05 * len(set(label))
            if not best or sc > best[0]:
                best = (sc, p.row[1], p)
    return best


def extract_answer(passages, question):
    qt = toks(question)
    qset = set(qt)
    bm25(passages, qt)
    ranked = sorted(passages, key=lambda p: p.score, reverse=True)
    if not ranked or ranked[0].score <= 0:
        return None
    ta = table_answer(passages, qt)
    if ta and ta[0] >= 1.5:
        return {"answer": ta[1], "source": ta[2].url, "confidence": min(1.0, ta[0] / 2.2), "evidence": ta[2].text}
    kind = qtype(question)
    top = ranked[:10]
    max_s = top[0].score or 1.0
    best = None
    for p in top:
        s_rel = p.score / max_s
        if kind == "text":
            cand = (best_sentence(p.text, qset), s_rel, p)
            if not best or cand[1] > best[1]:
                best = cand
            continue
        rxs = [kind] + (["number"] if kind in ("money", "percent") else [])
        for rk in rxs:
            for m in RX[rk].finditer(p.text):
                val = m.group().strip(" ,.;")
                if kind == "date" and re.fullmatch(r"(?:1[0-9]|20)\d{2}", val) and re.search(r"\b" + re.escape(val) + r"\b\s*(?:users|employees|items)", p.text):
                    continue
                if kind == "name" and val.split()[0].lower() in {"the", "this", "our", "for"}:
                    continue
                sc = s_rel + 0.8 * near_score(p.text, m.span(), qset) - (0.3 if rk != kind else 0)
                if not best or sc > best[1]:
                    best = (val, sc, p)
    if not best:  # fall back to sentence
        p = top[0]
        best = (best_sentence(p.text, qset), 0.3, p)
    conf = max(0.05, min(0.95, best[1] / 1.8))
    if ta and ta[0] >= 1.0 and ta[0] / 2.2 > conf:
        return {"answer": ta[1], "source": ta[2].url, "confidence": min(1.0, ta[0] / 2.2), "evidence": ta[2].text}
    return {"answer": best[0], "source": best[2].url, "confidence": conf, "evidence": best[2].text}


# ----------------------------------------------------------------------------- crawling
SKIP_EXT = re.compile(r"\.(jpe?g|png|gif|svg|webp|ico|css|js|zip|gz|tar|mp[34]|avi|mov|pdf|docx?|xlsx?|pptx?|woff2?|ttf|exe|dmg)(\?|$)", re.I)


def host(u):
    h = urlparse(u).netloc.lower()
    return h[4:] if h.startswith("www.") else h


def link_score(href, text, qset):
    t = set(toks(text)) | set(toks(unquote(urlparse(href).path).replace("/", " ").replace("-", " ").replace("_", " ")))
    s = len(qset & t) * 2.0
    if re.search(r"\b(next|more|details?|specs?|pricing|about|contact|faq|docs?)\b", text.lower()):
        s += 0.3
    return s


def search_fallback(question, timeout):
    """Best-effort: only used when no start URL was supplied."""
    u = "https://html.duckduckgo.com/html/?q=" + quote_plus(question)
    _, body = fetch(u, min(timeout, 6))
    urls = []
    if body:
        for m in re.finditer(r'href="([^"]+)"', body):
            h = html.unescape(m.group(1))
            if "uddg=" in h:
                h = unquote(parse_qs(urlparse(h).query).get("uddg", [""])[0])
            if h.startswith("http") and "duckduckgo.com" not in h and h not in urls:
                urls.append(h)
    return urls[:3]


def crawl(question, start_urls):
    root_dir = None
    for u in start_urls:
        if u.startswith('file://'):
            pth = url2pathname(unquote(urlparse(u).path))
            root_dir = pth if os.path.isdir(pth) else os.path.dirname(pth)
            break
    qt = toks(question)
    qset = set(qt)
    seen, passages, order = set(), [], 0
    heap = []
    for u in start_urls:
        heapq.heappush(heap, (-100.0, order, u, 0))
        order += 1
    if not heap:
        for u in search_fallback(question, left() - SAFETY):
            heapq.heappush(heap, (-50.0, order, u, 0))
            order += 1
    pages = 0
    while heap and pages < MAX_PAGES and left() > SAFETY + 0.5:
        negs, _, url, depth = heapq.heappop(heap)
        key = urldefrag(url)[0].rstrip("/")
        if key in seen:
            continue
        seen.add(key)
        final, text = fetch(url, min(7.0, left() - SAFETY))
        if not text:
            continue
        pages += 1
        page = parse_html(final, text)
        passages.extend(build_passages(page))
        res = extract_answer(passages, question)
        if res:
            srcs = [res["source"]] + [p.url for p in sorted(passages, key=lambda p: p.score, reverse=True)[:6]]
            uniq = list(dict.fromkeys(srcs))[:3]
            STATE.update(answer=res["answer"], source=res["source"], sources=uniq,
                         confidence=round(res["confidence"], 3), evidence=res.get("evidence", ""))
            log(f"[{time.time()-T0:5.1f}s] page {pages} {final} -> {res['answer']!r} conf={res['confidence']:.2f}")
            if res["confidence"] >= 0.9 and pages >= 1:
                break
        if depth < 3:
            for href, text_a in page.links:
                if not href or href.startswith(("mailto:", "javascript:", "tel:", "#")) or SKIP_EXT.search(href):
                    continue
                nu = urljoin(final, href)
                if root_dir and final.startswith('file://') and href.startswith('/') and not href.startswith('//'):
                    nu = 'file://' + quote(os.path.join(root_dir, href.split('#')[0].lstrip('/')), safe='/:')
                if host(nu) != host(final) and not nu.startswith("file://"):
                    continue
                if urldefrag(nu)[0].rstrip("/") in seen:
                    continue
                sc = link_score(nu, text_a, qset)
                heapq.heappush(heap, (-(sc + 0.01 * (3 - depth)), order, nu, depth + 1))
                order += 1


    return passages


def refine_with_llm(question, passages):
    """Hybrid step: let the local LLM re-check the answer, but only accept values found verbatim in a passage."""
    if LLM is None or not passages or STATE.get("confidence", 0) >= 0.9:
        return
    if not LLM.wait(left() - SAFETY - 3.0):
        log("llm not ready:", LLM.error or "still loading")
        return
    ranked = sorted(passages, key=lambda p: p.score, reverse=True)[:6]
    res = llm_mod.pick(LLM, question, [(p.text, p.url) for p in ranked])
    if res:
        ans, url, _ = res
        log(f"llm answer {ans!r} (rules said {STATE.get('answer')!r})")
        STATE.update(answer=ans, source=url, confidence=0.85,
                     sources=list(dict.fromkeys([url] + STATE.get("sources", [])))[:3])
    else:
        log("llm gave no grounded answer; keeping rule-based answer")


def run(question, start_urls):
    passages = crawl(question, start_urls)
    try:
        refine_with_llm(question, passages)
    except TimeoutError:
        raise
    except Exception as e:
        log("llm step failed:", repr(e)[:150])


# ----------------------------------------------------------------------------- I/O
# NOTE: the official Match 4 I/O contract was not public when this was written. This layer follows the
# conventions shared by the earlier Matches / public Match 4 entries and accepts many spellings.
Q_KEYS = ("question", "query", "prompt", "request", "task", "text", "q", "instruction")
U_KEYS = ("url", "start_url", "starturl", "website", "site", "start", "page", "link", "saved_copy", "path",
          "base_url", "corpus", "urls")
ID_KEYS = ("id", "query_id", "queryid", "qid", "question_id", "task_id")


def task_from_obj(o):
    low = {str(k).lower(): v for k, v in o.items()}
    q = next((low[k].strip() for k in Q_KEYS if isinstance(low.get(k), str) and low[k].strip()), "")
    if not q:
        return None
    urls = []
    for k in U_KEYS:
        v = low.get(k)
        if isinstance(v, str) and v.strip():
            urls.append(v.strip())
        elif isinstance(v, list):
            urls.extend(x for x in v if isinstance(x, str))
    tid = next((str(low[k]) for k in ID_KEYS if low.get(k) not in (None, "")), "")
    return {"id": tid, "question": q, "urls": urls}


def collect_tasks(o, out):
    if isinstance(o, list):
        for v in o:
            collect_tasks(v, out)
    elif isinstance(o, dict):
        t = task_from_obj(o)
        if t:
            out.append(t)
        else:
            for v in o.values():
                if isinstance(v, (dict, list)):
                    collect_tasks(v, out)


def read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def load_raw(raw, tasks):
    raw = raw.strip()
    if not raw:
        return
    try:
        collect_tasks(json.loads(raw), tasks)
        return
    except ValueError:
        pass
    parsed = False  # JSON-lines
    for line in raw.splitlines():
        try:
            collect_tasks(json.loads(line), tasks)
            parsed = True
        except ValueError:
            pass
    if not parsed:
        tasks.append({"id": "", "question": raw, "urls": []})


def parse_input():
    argv = sys.argv[1:]
    q, tid, outdir, urls, raws, rest = "", "", "", [], [], []
    i = 0
    flag_val = lambda: argv[i + 1] if i + 1 < len(argv) else ""
    while i < len(argv):
        a = argv[i]
        if a in ("--question", "--query", "-q"):
            q = flag_val(); i += 2
        elif a in ("--url", "-u", "--start-url", "--start_url", "--corpus", "--index"):
            urls.append(flag_val()); i += 2
        elif a in ("--id", "--query-id", "--query_id", "--qid"):
            tid = flag_val(); i += 2
        elif a in ("--output", "--output-dir", "--output_dir", "-o"):
            outdir = flag_val(); i += 2
        elif a in ("--input", "--input-file", "--input_file", "--tasks", "-i", "--input-json", "--input_json"):
            v = flag_val()
            raws.append(read_text(v) if os.path.isfile(v) else v); i += 2
        else:
            rest.append(a); i += 1
    tasks = []
    if q:
        tasks.append({"id": tid, "question": q, "urls": urls})
    for r in raws:
        load_raw(r, tasks)
    if not tasks and rest:
        if len(rest) == 1 and os.path.isfile(rest[0]) and rest[0].lower().endswith((".json", ".jsonl", ".txt")):
            load_raw(read_text(rest[0]), tasks)
        else:
            load_raw(" ".join(rest), tasks)
    if not tasks and not sys.stdin.isatty():
        try:
            import select
            if select.select([sys.stdin], [], [], 0.5)[0]:
                load_raw(sys.stdin.read(), tasks)
        except Exception:
            pass
    if not tasks and (os.environ.get("QUESTION") or os.environ.get("QUERY")):
        tasks.append({"id": os.environ.get("QUERY_ID", ""), "question": os.environ.get("QUESTION") or os.environ.get("QUERY"), "urls": []})
    if not tasks and os.path.isdir("/app/input"):
        for fn in sorted(os.listdir("/app/input")):
            if fn.endswith((".json", ".jsonl")):
                load_raw(read_text(os.path.join("/app/input", fn)), tasks)
    # fill-ins: top-level --url / env URL apply to tasks without a URL
    extra = urls + ([os.environ["URL"]] if os.environ.get("URL") else [])
    out = []
    for n, t in enumerate(tasks, 1):
        us = list(t["urls"]) or list(extra)
        qq = t["question"]
        us += [m.group().rstrip(".,;") for m in re.finditer(r"https?://[^\s\"'<>)\]]+", qq)]
        qc = norm_ws(re.sub(r"https?://[^\s\"'<>)\]]+", " ", qq)) or qq
        out.append({"id": t["id"] or f"q{n}", "question": qc, "urls": list(dict.fromkeys(to_url(u) for u in us if u))})
    return out, (outdir or os.environ.get("OUTPUT_DIR") or "/app/output")


def result_obj(question=""):
    ans = STATE.get("answer", "")
    src = STATE.get("source", "")
    return {
        "answer": ans, "value": ans,
        "source_url": src, "source": src, "url": src,
        "sources": STATE.get("sources", []), "citations": STATE.get("sources", []),
        "confidence": STATE.get("confidence", 0.0),
    }


def write_result(outdir, tid, obj):
    """Atomic write of <id>_output.json; silently skipped if the directory is not writable."""
    try:
        os.makedirs(outdir, exist_ok=True)
        safe = re.sub(r"[^\w.\-]", "_", tid)[:100] or "q"
        path = os.path.join(outdir, f"{safe}_output.json")
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)
        os.replace(tmp, path)
    except OSError as e:
        log("could not write output file:", repr(e)[:100])


def on_alarm(signum, frame):
    raise TimeoutError()


def main():
    global T0
    try:
        tasks, outdir = parse_input()
    except Exception as e:
        log("input error:", repr(e))
        tasks, outdir = [], os.environ.get("OUTPUT_DIR") or "/app/output"
    if not tasks:
        print(json.dumps(result_obj(), ensure_ascii=False), flush=True)
        return
    try:
        signal.signal(signal.SIGALRM, on_alarm)
        have_alarm = True
    except (ValueError, AttributeError):
        have_alarm = False
    global LLM
    if llm_mod is not None:
        try:
            LLM = llm_mod.LLM()
            LLM.start()  # loads in the background while the crawler works
        except Exception as e:
            log("llm init failed:", repr(e)[:100])
            LLM = None
    for t in tasks:
        T0 = time.time()
        STATE.update(answer="", source="", sources=[], confidence=0.0)
        write_result(outdir, t["id"], result_obj())  # placeholder: a timeout never leaves an empty slot
        try:
            if have_alarm:
                signal.setitimer(signal.ITIMER_REAL, max(1.0, DEADLINE - 3.0))  # answer ~3s before the limit
            log("question:", t["question"], "| urls:", t["urls"])
            run(t["question"], t["urls"])
        except TimeoutError:
            log("deadline reached - answering with best so far")
        except Exception as e:
            log("error:", repr(e))
        finally:
            if have_alarm:
                try:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                except Exception:
                    pass
        obj = result_obj()
        write_result(outdir, t["id"], obj)
        print(json.dumps(obj, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        # Hard exit: a background model-loading thread (HIP/CUDA init) must never crash or hang interpreter shutdown.
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        os._exit(0)
