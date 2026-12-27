"""The `nano-inkling` command: download, chat, generate, serve."""

import argparse
import sys
import time

EFFORTS = ["none", "minimal", "low", "medium", "high", "xhigh", "max"]


def parse_gb(s: str) -> float:
    t = s.strip().lower().replace(" ", "")
    for suffix in ("gib", "gb", "g"):
        if t.endswith(suffix):
            v = float(t[: -len(suffix)])
            return v * 1.073741824 if suffix == "gib" else v
    return float(t)


def parse_effort(s: str):
    if s in EFFORTS:
        return s
    try:
        return float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--effort: one of {', '.join(EFFORTS)} or a number in [0, 0.99]")


def add_load_args(p):
    p.add_argument("--gpu-mem", type=parse_gb, default=None, metavar="SIZE",
                   help="GPU memory this process may use, e.g. 8GB (default: all of it). Below ~30 GB the experts "
                        "that do not fit run on the CPU")
    p.add_argument("--spec", choices=["auto", "on", "off"], default="auto",
                   help="speculative decoding: auto = on with the full model on the GPU, off in CPU-expert mode "
                        "(faster end to end there); on = also in CPU-expert mode from 16 GB; greedy only")
    p.add_argument("--max-seq-len", type=int, default=None,
                   help="context length in tokens (default 16384 on full GPU, 4096 in CPU-expert mode)")
    p.add_argument("--kv-cache-dtype", choices=["bf16", "fp8"], default="bf16",
                   help="K/V cache of the full-attention layers: bf16 (exact), or fp8 (e4m3, one scale per token and "
                        "head): half the memory at long contexts, a small accuracy cost")
    p.add_argument("--model", default=None, help="model folder (default: the downloaded Inkling-2-Mini)")
    p.add_argument("--drafter", default=None, help="drafter folder with mtp.safetensors (default: the downloaded one)")
    p.add_argument("--host-weights", choices=["mmap", "copy"], default=None,
                   help="CPU-expert mode: read the experts in place from the mapped checkpoint (mmap, the default: "
                        "runs with less RAM than the model, the OS pages them in) or copy them into process memory")


def add_sampling_args(p):
    p.add_argument("--max-tokens", type=int, default=None, help="new tokens per answer (default: until the end)")
    p.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (default); > 0 samples (no speculation)")
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--effort", type=parse_effort, default=None,
                   help="thinking effort of the chat template: none, minimal, low, medium, high, xhigh, max, or "
                        "0..0.99 (default: the model's, 0.9)")
    p.add_argument("--hide-thinking", action="store_true", help="do not print the model's reasoning")


def load(args):
    from nano_inkling.session import load_session
    log = lambda m: print(m, file=sys.stderr, flush=True)
    if getattr(args, "host_weights", None):
        import os
        os.environ["NANO_INKLING_HOST_WEIGHTS"] = args.host_weights
    s = load_session(args.model, args.drafter, args.gpu_mem, args.spec, args.max_seq_len, log=log,
                     kv_dtype=args.kv_cache_dtype)
    print(s.status, file=sys.stderr, flush=True)
    return s


class Printer:
    def __init__(self, hide_thinking: bool, out=None):
        self.hide, self.out, self.last = hide_thinking, out or sys.stdout, None
        self.tty = self.out.isatty()

    def __call__(self, channel: str, text: str):
        if channel == "reasoning" and self.hide:
            return
        if channel != self.last:
            if self.last is not None:
                self.out.write("\n")
            if channel == "reasoning" and not self.tty:
                self.out.write("[thinking] ")
            self.last = channel
        if channel == "reasoning" and self.tty:
            text = f"\033[2m{text}\033[0m"
        self.out.write(text)
        self.out.flush()


def respond(s, messages, args, out=None) -> str:
    from nano_inkling.session import Detok
    out = out or sys.stdout
    ids = s.encode_chat(messages, args.effort)
    detok, show, answer, n = Detok(s.tok), Printer(args.hide_thinking, out), [], 0
    t0 = time.time()
    t1 = None
    for t in s.generate(ids, args.max_tokens, args.temperature, args.top_p, args.seed):
        t1 = t1 or time.time()
        n += 1
        for ch, text in detok.push(t):
            show(ch, text)
            if ch == "content":
                answer.append(text)
    for ch, text in detok.flush():
        show(ch, text)
        if ch == "content":
            answer.append(text)
    out.write("\n")
    t2, t1 = time.time(), t1 or t0
    print(f"[{len(ids)} prompt tokens, first token after {t1 - t0:.2f} s; {n} tokens, "
          f"{n / max(t2 - t1, 1e-9):.1f} tokens/s]", file=sys.stderr, flush=True)
    return "".join(answer)


def fit_history(s, messages, args) -> list[dict]:
    msgs = list(messages)
    head = msgs[:1] if msgs and msgs[0]["role"] == "system" else []
    keep = min(args.max_tokens or 1024, 1024)
    while len(msgs) > len(head) + 1 and s.room(len(s.encode_chat(msgs, args.effort))) < keep:
        msgs = head + msgs[len(head) + 2 :]
    return msgs


def cmd_chat(args):
    s = load(args)
    messages = [{"role": "system", "content": args.system}] if args.system else []
    print("Type a message; /reset clears the conversation, /exit (or Ctrl-D) quits.", file=sys.stderr)
    while True:
        try:
            line = input("> " if sys.stdin.isatty() else "")
        except (EOFError, KeyboardInterrupt):
            print(file=sys.stderr)
            return
        line = line.strip()
        if not line:
            continue
        if line in ("/exit", "/quit"):
            return
        if line == "/reset":
            messages = messages[:1] if messages and messages[0]["role"] == "system" else []
            continue
        if not sys.stdin.isatty():
            print(f"> {line}")
        messages = fit_history(s, messages + [{"role": "user", "content": line}], args)
        try:
            answer = respond(s, messages, args)
        except KeyboardInterrupt:  # stop this answer, keep the session
            print("\n[interrupted]", file=sys.stderr)
            messages.pop()
            continue
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            messages.pop()
            continue
        messages.append({"role": "assistant", "content": answer})


def cmd_generate(args):
    s = load(args)
    if args.raw:
        from nano_inkling.session import Detok
        ids = s.encode_text(args.prompt)
        d = Detok(s.tok, chat=False)
        for t in s.generate(ids, args.max_tokens or 256, args.temperature, args.top_p, args.seed):
            sys.stdout.write("".join(x for _, x in d.push(t)))
            sys.stdout.flush()
        sys.stdout.write("".join(x for _, x in d.flush()) + "\n")
        return
    system = [{"role": "system", "content": args.system}] if args.system else []
    msgs = system + [{"role": "user", "content": args.prompt}]
    respond(s, msgs, args)


def cmd_serve(args):
    from nano_inkling.server import serve
    serve(load(args), args.host, args.port)


def cmd_download(args):
    from nano_inkling.session import download
    m, d = download(args.dir)
    print(f"model:   {m}\ndrafter: {d}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nano-inkling", description="Chat with and serve Inkling 2 Mini.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("download", help="fetch the checkpoint and the DSpark drafter (~21 GB)")
    p.add_argument("--dir", default=None, help="download into this folder instead of the Hugging Face cache (then "
                   "pass --model DIR/Inkling-2-Mini --drafter DIR/Inkling-2-Mini-dspark)")
    p.set_defaults(fn=cmd_download)
    p = sub.add_parser("chat", help="interactive multi-turn chat in the terminal")
    add_load_args(p), add_sampling_args(p)
    p.add_argument("--system", default=None, help="system message")
    p.set_defaults(fn=cmd_chat)
    p = sub.add_parser("generate", help="answer one prompt and exit")
    add_load_args(p), add_sampling_args(p)
    p.add_argument("--prompt", required=True)
    p.add_argument("--system", default=None)
    p.add_argument("--raw", action="store_true", help="no chat template: continue the prompt as plain text")
    p.set_defaults(fn=cmd_generate)
    p = sub.add_parser("serve", help="OpenAI-compatible HTTP server (/v1/chat/completions, /v1/completions)")
    add_load_args(p)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(fn=cmd_serve)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
