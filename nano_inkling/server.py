"""Minimal OpenAI-compatible HTTP server (standard library only), one generation at a time.

CUDA work runs on one worker thread; request threads queue for it.
"""

import json
import queue
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from nano_inkling.session import Detok


class BadRequest(Exception):
    pass


class Worker:
    def __init__(self, session):
        self.session, self.jobs = session, queue.Queue()

    def submit(self, ids: list[int], **kw):
        out, cancel = queue.Queue(), threading.Event()
        self.jobs.put((ids, kw, out, cancel))
        return out, cancel

    def run(self):
        while (job := self.jobs.get()) is not None:
            ids, kw, out, cancel = job
            if cancel.is_set():
                continue
            try:
                for t in self.session.generate(ids, **kw):
                    out.put(t)
                    if cancel.is_set():
                        break
            except Exception as e:
                out.put(e)
            finally:
                out.put(None)

    def stop(self):
        self.jobs.put(None)


def sampling(body: dict, default_max):
    def num(key, default, lo, hi):
        v = body.get(key)
        if v is None:
            return default
        if not isinstance(v, (int, float)) or not lo <= v <= hi:
            raise BadRequest(f"'{key}' must be a number in [{lo}, {hi}]")
        return v

    for key in ("stop", "logprobs", "tools", "logit_bias", "suffix", "echo", "best_of"):
        if body.get(key) not in (None, False, [], {}, ""):
            raise BadRequest(f"'{key}' is not supported by this server")
    if body.get("n", 1) != 1:
        raise BadRequest("only n = 1 is supported")
    mx = body.get("max_completion_tokens", body.get("max_tokens"))
    if mx is not None and (not isinstance(mx, int) or mx < 1):
        raise BadRequest("'max_tokens' must be a positive integer")
    return {"max_new": mx if mx is not None else default_max, "temperature": float(num("temperature", 0.0, 0, 2)),
            "top_p": float(num("top_p", 1.0, 1e-6, 1)), "seed": body.get("seed")}


class Handler(BaseHTTPRequestHandler):
    server_version = "nano-inkling"

    def log_message(self, fmt, *args):
        sys.stderr.write(f"[{time.strftime('%H:%M:%S')}] {self.address_string()} {fmt % args}\n")

    def _json(self, code: int, obj: dict):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, code: int, msg: str, kind: str = "invalid_request_error"):
        self._json(code, {"error": {"message": msg, "type": kind, "param": None, "code": None}})

    def do_GET(self):
        s = self.server.session
        if self.path.rstrip("/") == "/v1/models":
            self._json(200, {"object": "list", "data": [{"id": s.model_id, "object": "model", "created": 0,
                                                         "owned_by": "nano-inkling", "max_model_len": s.max_seq_len}]})
        elif self.path == "/health":
            self._json(200, {"status": "ok"})
        else:
            self._error(404, f"no route {self.path}", "not_found")

    def do_POST(self):
        path = self.path.rstrip("/")
        if path not in ("/v1/chat/completions", "/v1/completions"):
            return self._error(404, f"no route {self.path}", "not_found")
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if not isinstance(body, dict):
                raise BadRequest("the request body must be a JSON object")
            chat = path == "/v1/chat/completions"
            ids, kw = self._prompt(body, chat)
        except (BadRequest, json.JSONDecodeError, ValueError, TypeError) as e:
            return self._error(400, str(e))
        except Exception as e:
            return self._error(400, f"{type(e).__name__}: {e}")
        self._generate(body, chat, ids, kw)

    def _prompt(self, body: dict, chat: bool):
        s = self.server.session
        if chat:
            msgs = body.get("messages")
            if not isinstance(msgs, list) or not msgs:
                raise BadRequest("'messages' must be a non-empty list")
            ids = s.encode_chat(msgs, body.get("reasoning_effort"))
        else:
            p = body.get("prompt")
            if isinstance(p, list) and len(p) == 1 and isinstance(p[0], str):
                p = p[0]
            if isinstance(p, str):
                ids = s.encode_text(p)
            elif isinstance(p, list) and p and all(isinstance(t, int) for t in p):
                ids = p
            else:
                raise BadRequest("'prompt' must be a string or a list of token ids (one prompt)")
        if s.room(len(ids)) < 1:
            raise BadRequest(f"the prompt has {len(ids)} tokens; the context is {s.max_seq_len}")
        return ids, sampling(body, None if chat else 16)

    def _generate(self, body: dict, chat: bool, ids: list[int], kw: dict):
        s = self.server.session
        out, cancel = self.server.worker.submit(ids, **kw)
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
        created, stream = int(time.time()), bool(body.get("stream"))
        obj = "chat.completion" if chat else "text_completion"
        detok = Detok(s.tok, chat=chat)
        parts = {"content": [], "reasoning": []}
        n, last = 0, None

        def chunk(delta=None, finish=None, usage=None):
            body = {"delta": delta or {}} if chat else {"text": (delta or {}).get("content", ""), "logprobs": None}
            c = {"id": rid, "object": obj + (".chunk" if chat else ""), "created": created, "model": s.model_id,
                 "choices": [] if usage else [{"index": 0, "finish_reason": finish, **body}]}
            if usage:
                c["usage"] = usage
            self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n")
            self.wfile.flush()

        def emit(pieces):
            for ch, text in pieces:
                parts[ch].append(text)
                if stream:
                    chunk({"reasoning_content" if ch == "reasoning" else "content": text})

        try:
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                if chat:
                    chunk({"role": "assistant", "content": ""})
            while (t := out.get()) is not None:
                if isinstance(t, Exception):
                    raise t
                n, last = n + 1, t
                emit(detok.push(t))
            emit(detok.flush())
            finish = "stop" if last in s.eos else "length"
            usage = {"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n}
            if stream:
                chunk(finish=finish)
                if (body.get("stream_options") or {}).get("include_usage"):
                    chunk(usage=usage)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            content = "".join(parts["content"])
            if chat:
                msg = {"role": "assistant", "content": content,
                       "reasoning_content": "".join(parts["reasoning"]) or None}
                choice = {"index": 0, "message": msg, "finish_reason": finish}
            else:
                choice = {"index": 0, "text": content, "logprobs": None, "finish_reason": finish}
            self._json(200, {"id": rid, "object": obj, "created": created, "model": s.model_id, "choices": [choice],
                             "usage": usage})
        except (BrokenPipeError, ConnectionResetError):  # the client went away: stop generating
            cancel.set()
        except Exception as e:
            cancel.set()
            if stream:  # headers already sent: report in the stream
                try:
                    self.wfile.write(b"data: " + json.dumps({"error": {"message": str(e)}}).encode() + b"\n\n")
                except OSError:
                    pass
            else:
                self._error(500, f"{type(e).__name__}: {e}", "server_error")


def make_server(session, host: str = "127.0.0.1", port: int = 8000):
    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.daemon_threads = True
    httpd.session, httpd.worker = session, Worker(session)
    return httpd, httpd.worker


def serve(session, host: str = "127.0.0.1", port: int = 8000):
    httpd, worker = make_server(session, host, port)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(f"serving {session.model_id} at http://{host}:{httpd.server_address[1]}/v1 (Ctrl-C "
          "stops)", file=sys.stderr, flush=True)
    try:
        worker.run()  # generation on the main thread, where the model was loaded
    except KeyboardInterrupt:
        pass
    finally:
        httpd.shutdown()
