"""Optional local LLM (Qwen3-4B-Instruct on ROCm PyTorch) used ONLY to re-check the rule-based answer.

Safety rules: the model must copy its answer verbatim from a retrieved passage; anything that is not found
in that passage is rejected and the rule-based answer is kept. If there is no model / no GPU / not loaded in
time, everything silently falls back to the rule-based path.
"""
import json
import os
import re
import threading

MODEL_DIR = os.environ.get("MODEL_DIR", "/app/model")
BACKEND = os.environ.get("AGENT_LLM_BACKEND", "hf")  # hf | stub | off

SYSTEM = (
    "You extract ONE exact value from web page passages. Rules: the answer must be copied exactly, character "
    "for character, from one passage (just the value, no sentence, no explanation). If the passages do not "
    "contain the answer, return passage 0 and an empty answer. Reply with JSON only: "
    '{"passage": <number>, "answer": "<exact value>"}'
)


def _norm(s):
    return re.sub(r"\s+", " ", s.replace("\xa0", " ")).strip().lower()


def grounded(answer, text):
    """True if `answer` appears verbatim (whitespace/case-insensitive) in `text`."""
    a, t = _norm(answer).strip(" .,;:\"'"), _norm(text)
    if not a:
        return False
    if a in t:
        return True
    a2, t2 = a.replace(",", ""), t.replace(",", "")
    return bool(a2) and a2 in t2


def parse_reply(raw):
    m = re.search(r"\{.*?\}", raw, re.S)
    if m:
        try:
            o = json.loads(m.group())
            return int(str(o.get("passage", 0)).strip("[] ") or 0), str(o.get("answer", "")).strip()
        except (ValueError, TypeError):
            pass
    m = re.search(r'"answer"\s*:\s*"([^"]*)"', raw)
    p = re.search(r'"passage"\s*:\s*"?\[?(\d+)', raw)
    return (int(p.group(1)) if p else 0), (m.group(1).strip() if m else "")


class LLM:
    def __init__(self):
        self.ready, self.error, self._t = False, "", None
        self.tok = self.model = self.torch = None

    def start(self):
        if BACKEND == "off":
            return
        self._t = threading.Thread(target=self._load, daemon=True)
        self._t.start()

    def _load(self):
        try:
            if BACKEND == "stub":
                self.ready = True
                return
            if not os.path.isdir(MODEL_DIR):
                self.error = "no model dir"
                return
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            cuda = torch.cuda.is_available()  # ROCm builds report True here as well
            if not cuda and os.environ.get("AGENT_LLM_CPU") != "1":
                self.error = "no gpu"
                return
            self.tok = AutoTokenizer.from_pretrained(MODEL_DIR)
            self.model = AutoModelForCausalLM.from_pretrained(
                MODEL_DIR, torch_dtype=torch.bfloat16, device_map="cuda" if cuda else "cpu")
            self.model.eval()
            self.torch = torch
            self.ready = True
        except Exception as e:  # never let a model problem break the agent
            self.error = repr(e)[:200]

    def wait(self, timeout):
        if self._t is not None and timeout > 0:
            self._t.join(timeout)
        return self.ready

    def generate(self, system, user, max_new=64):
        if BACKEND == "stub":
            return os.environ.get("AGENT_LLM_STUB_REPLY", '{"passage": 0, "answer": ""}')
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.tok([text], return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        return self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def pick(llm, question, cands):
    """cands: list of (text, url). Returns (answer, url, index) when the answer is grounded, else None."""
    block = "\n\n".join(f"[{i}] ({u})\n{t[:700]}" for i, (t, u) in enumerate(cands, 1))
    raw = llm.generate(SYSTEM, f"Question: {question}\n\nPassages:\n{block}\n\nJSON:")
    idx, ans = parse_reply(raw)
    if not ans or not (1 <= idx <= len(cands)):
        return None
    text, url = cands[idx - 1]
    if grounded(ans, text):
        return ans, url, idx
    for i, (t, u) in enumerate(cands, 1):  # model named the wrong passage number but value is real
        if grounded(ans, t):
            return ans, u, i
    return None
