#!/usr/bin/env python3
"""Resident Unix-socket LLM server for Match 4 (<0.5s per query)."""
import os, signal, socket, sys, threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm as llm_mod

def handle(conn, model, lock):
    try:
        req = llm_mod._recv_msg(conn)
        if not req: return
        cmd = req.get("cmd")
        if cmd == "ping":
            llm_mod._send_msg(conn, {"ok": True, "ready": model.wait(float(req.get("wait", 0.0))), "error": model.error})
        elif cmd == "generate":
            if not model.ready and not model.wait(10.0):
                llm_mod._send_msg(conn, {"ok": False, "error": model.error or "model not ready"}); return
            with lock:
                reply = model.generate(req["system"], req["user"], int(req.get("max_new", 96)))
            llm_mod._send_msg(conn, {"ok": True, "reply": reply})
        else:
            llm_mod._send_msg(conn, {"ok": False, "error": f"unknown cmd: {cmd}"})
    except Exception as e:
        try: llm_mod._send_msg(conn, {"ok": False, "error": repr(e)[:200]})
        except Exception: pass
    finally:
        conn.close()

def main():
    sp = os.environ.get("AGENT_LLM_SOCK", llm_mod.SOCK_PATH)
    if os.path.exists(sp): os.unlink(sp)
    model = llm_mod.LLM(); model.start()
    lock = threading.Lock()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); srv.bind(sp); srv.listen(16)
    print(f"[llm-server] listening on {sp}", file=sys.stderr, flush=True)
    def cleanup(*_):
        try:
            srv.close()
            if os.path.exists(sp): os.unlink(sp)
        finally: sys.exit(0)
    signal.signal(signal.SIGTERM, cleanup); signal.signal(signal.SIGINT, cleanup)
    while True:
        c, _ = srv.accept()
        threading.Thread(target=handle, args=(c, model, lock), daemon=True).start()

if __name__ == "__main__":
    main()
