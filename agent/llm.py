"""Local LLM (Qwen3-4B-Instruct) + resident Unix-socket client with verbatim grounding."""
import json, os, re, socket, struct, threading

MODEL_DIR = os.environ.get("MODEL_DIR") or ("/content/model" if os.path.isdir("/content/model") else "/models")
BACKEND = os.environ.get("AGENT_LLM_BACKEND", "hf")
SOCK_PATH = os.environ.get("AGENT_LLM_SOCK", "/tmp/agent_llm.sock")
SYSTEM = (
    "You extract ONE exact value from web page passages. Rules: the answer must be copied exactly, character "
    "for character, from one passage (just the value, no sentence, no explanation). If the passages do not "
    "contain the answer, return passage 0 and an empty answer. Reply with JSON only: "
    '{"passage": <number>, "answer": "<exact value>"}'
)

def _norm(s):
    return re.sub(r"\s+", " ", s.replace("\xa0", " ")).strip().lower()

def grounded(answer, text):
    a, t = _norm(answer).strip(" .,;:\"'"), _norm(text)
    if not a: return False
    if len(a) <= 2 and a.isalnum():
        return bool(re.search(rf"(?<!\w){re.escape(a)}(?!\w)", t))
    if a in t: return True
    a2, t2 = a.replace(",", ""), t.replace(",", "")
    if not a2: return False
    if len(a2) <= 2 and a2.isalnum():
        return bool(re.search(rf"(?<!\w){re.escape(a2)}(?!\w)", t2))
    return a2 in t2

def parse_reply(raw):
    raw = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S).strip()
    for pat in (r"\{.*\}", r"\{.*?\}"):
        m = re.search(pat, raw, re.S)
        if m:
            try:
                o = json.loads(m.group())
                return int(str(o.get("passage", 0)).strip("[] ") or 0), str(o.get("answer", "")).strip()
            except (ValueError, TypeError):
                pass
    m = re.search(r'"answer"\s*:\s*"([^"]*)"', raw)
    p = re.search(r'"passage"\s*:\s*"?\[?(\d+)', raw)
    return (int(p.group(1)) if p else 0), (m.group(1).strip() if m else "")

def _send_msg(sock, obj):
    d = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    sock.sendall(struct.pack("!I", len(d)) + d)

def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        c = sock.recv(n - len(buf))
        if not c: return None
        buf.extend(c)
    return bytes(buf)

def _recv_msg(sock):
    h = _recv_exact(sock, 4)
    if not h: return None
    (sz,) = struct.unpack("!I", h)
    if sz > 10_000_000: return None
    b = _recv_exact(sock, sz)
    return None if b is None else json.loads(b.decode("utf-8"))

class SocketClient:
    def __init__(self, sock_path=None):
        self.sock_path = sock_path or os.environ.get("AGENT_LLM_SOCK", SOCK_PATH)
        self.error, self.ready = "", False

    def is_available(self):
        return bool(self.sock_path) and os.path.exists(self.sock_path)

    def wait(self, timeout):
        if not self.is_available():
            self.error = "no socket"
            return False
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.settimeout(max(3.0, timeout + 2.0))
                s.connect(self.sock_path)
                _send_msg(s, {"cmd": "ping", "wait": max(0.0, timeout)})
                r = _recv_msg(s) or {}
                self.ready, self.error = bool(r.get("ready")), r.get("error", "")
                return self.ready
        except OSError as e:
            self.error = repr(e)[:120]
            return False

    def generate(self, system, user, max_new=96, timeout=30.0):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(max(1.0, timeout))
            s.connect(self.sock_path)
            _send_msg(s, {"cmd": "generate", "system": system, "user": user, "max_new": max_new})
            r = _recv_msg(s) or {}
            if not r.get("ok"):
                raise RuntimeError(r.get("error", "socket generate failed"))
            return r.get("reply", "")

class LLM:
    def __init__(self):
        self.ready, self.error, self._t = False, "", None
        self.tok = self.model = self.torch = None

    def start(self):
        if BACKEND != "off":
            self._t = threading.Thread(target=self._load, daemon=True)
            self._t.start()

    def _load(self):
        try:
            if BACKEND == "stub":
                delay = float(os.environ.get("AGENT_LLM_STUB_DELAY", "0"))
                if delay > 0:
                    import time; time.sleep(delay)
                self.ready = True; return
            mdir = os.environ.get("MODEL_DIR") or MODEL_DIR
            if not os.path.isdir(mdir):
                self.error = f"no model dir: {mdir}"; return
            import torch, transformers
            from transformers import AutoModelForCausalLM, AutoTokenizer
            cuda = torch.cuda.is_available()
            if not cuda and os.environ.get("AGENT_LLM_CPU") != "1":
                self.error = "no gpu"; return
            self.tok = AutoTokenizer.from_pretrained(mdir)
            dtype = torch.float32 if not cuda else torch.bfloat16
            if cuda and not getattr(torch.version, "hip", None):
                try:
                    if torch.cuda.get_device_capability()[0] < 8: dtype = torch.float16
                except Exception:
                    dtype = torch.float16
            mv = re.match(r"(\d+)\.(\d+)", getattr(transformers, "__version__", "0.0"))
            tv = (int(mv.group(1)), int(mv.group(2))) if mv else (0, 0)
            kw = {"device_map": "cuda" if cuda else "cpu"}
            kw["dtype" if tv >= (4, 56) else "torch_dtype"] = dtype
            self.model = AutoModelForCausalLM.from_pretrained(mdir, **kw)
            self.model.eval()
            if getattr(self.model, "generation_config", None) is not None:
                gc = self.model.generation_config
                gc.do_sample = False
                for k in ("temperature", "top_p", "top_k"):
                    if hasattr(gc, k): setattr(gc, k, None)
            self.torch, self.ready = torch, True
        except Exception as e:
            self.error = repr(e)[:200]

    def wait(self, timeout):
        if self._t is not None and timeout > 0:
            self._t.join(timeout)
        return self.ready

    def generate(self, system, user, max_new=96):
        if BACKEND == "stub":
            return os.environ.get("AGENT_LLM_STUB_REPLY", '{"passage": 0, "answer": ""}')
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.tok([text], return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new, do_sample=False, pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

def pick(llm, question, cands):
    if not cands: return None
    block = "\n\n".join(f"[{i}] ({u})\n{t[:1000]}" for i, (t, u) in enumerate(cands, 1))
    raw = llm.generate(SYSTEM, f"Question: {question}\n\nPassages:\n{block}\n\nJSON:")
    idx, ans = parse_reply(raw)
    if not ans: return None
    ql = question.lower()
    if ans.strip().lower().startswith(("http://", "https://")) and not any(w in ql for w in ("url", "link", "website", "source")):
        return None
    if 1 <= idx <= len(cands) and grounded(ans, cands[idx - 1][0]):
        return ans, cands[idx - 1][1], idx
    for i, (t, u) in enumerate(cands, 1):
        if grounded(ans, t): return ans, u, i
    return None
