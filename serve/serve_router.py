"""HTTP server for Totem Router (Qwen3-8B + LoRA): pick one agent for a task, or abstain.

  POST /v1/route             body {"kind", "task", "candidates"} -> {"agentId": id or null, "abstained": bool, "reason": str}
  POST /v1/chat/completions  OpenAI-style: messages = [system (ignored), user = JSON {"kind", "task", "candidates"}];
                             reply content is JSON {"agentId", "reason"}; "model" must equal --model-id
  GET  /health               200 "ok" once loaded and warm; 503 if the inference worker is wedged
  GET  /metrics              counters, latency p50/p95, queue depth, GPU memory

Requests are batched (up to --batch per forward pass, capped by --max-batch-tokens). The model loads and warms
up before the port starts listening. Run it on loopback or a private network; set ROUTER_API_KEY_FILE to require a
bearer token. Works under systemd (Type=notify, watchdog, graceful drain on SIGTERM): see totem-router.service.

Configuration comes from flags or environment variables:
  ROUTER_WEIGHTS       merged weights dir (see merge_adapter.py); with ROUTER_ADAPTER set, the base model (dir or repo id)
  ROUTER_ADAPTER       optional LoRA adapter (dir or repo id), merged into ROUTER_WEIGHTS at every boot
  ROUTER_WEIGHTS_REVISION / ROUTER_ADAPTER_REVISION  Hub revision for a repo id; Qwen/Qwen3-8B and
                       totemlayer/totem-router-8b default to the released revisions
  ROUTER_HOST / ROUTER_PORT         bind address (127.0.0.1) and port (8162)
  ROUTER_MODEL_ID      model name OpenAI-style callers must send (totem-router-8b)
  ROUTER_DTYPE         bfloat16 (default) or float16 (for GPUs without bf16, such as a T4)
  ROUTER_BATCH         max requests per forward pass (8)
  ROUTER_MAX_BATCH_TOKENS  max padded tokens per forward pass (32768)
  ROUTER_API_KEY_FILE  optional file holding a bearer token; when set, POSTs without it get 401
  ROUTER_BASE_MODEL / ROUTER_ADAPTER_ID  provenance labels echoed in the log and /metrics

usage: python serve/serve_router.py Qwen/Qwen3-8B totemlayer/totem-router-8b --port 8162
"""
import argparse, collections, hmac, json, os, signal, socket, sys, threading, time
T_START = time.time()
import torch
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from queue import Empty, Queue
from transformers import AutoTokenizer, AutoModelForCausalLM
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from totem_router.encoding import Encoder, forward, decide
from totem_router.router import validate

E = os.environ.get
ap = argparse.ArgumentParser()
ap.add_argument("weights", nargs="?", default=E("ROUTER_WEIGHTS"))
ap.add_argument("adapter", nargs="?", default=E("ROUTER_ADAPTER") or None)
ap.add_argument("--host", default=E("ROUTER_HOST", "127.0.0.1"))
ap.add_argument("--port", type=int, default=int(E("ROUTER_PORT", "8162")))
ap.add_argument("--model-id", default=E("ROUTER_MODEL_ID", "totem-router-8b"))
ap.add_argument("--batch", type=int, default=int(E("ROUTER_BATCH", "8")))
ap.add_argument("--max-batch-tokens", type=int, default=int(E("ROUTER_MAX_BATCH_TOKENS", "32768")))
ap.add_argument("--dtype", default=E("ROUTER_DTYPE", "bfloat16"))
ap.add_argument("--api-key-file", default=E("ROUTER_API_KEY_FILE") or None)
ap.add_argument("--weights-revision", default=E("ROUTER_WEIGHTS_REVISION") or None)
ap.add_argument("--adapter-revision", default=E("ROUTER_ADAPTER_REVISION") or None)
args = ap.parse_args()
if not args.weights: ap.error("weights directory required (argument or ROUTER_WEIGHTS)")
adapter = args.adapter if args.adapter and args.adapter != "-" else None
from totem_router.router import resolve_revision  # noqa: E402
weights_rev = resolve_revision(args.weights, args.weights_revision)
adapter_rev = resolve_revision(adapter, args.adapter_revision) if adapter else None
STALE_S = 30  # /health turns 503 when the inference worker has not checked in for this long
REQUEST_TIMEOUT_S = 30  # the caller gets 503 after waiting this long


def log(msg): print(msg, flush=True)


def sd_notify(msg):
    """Minimal sd_notify(3); a no-op outside systemd."""
    addr = E("NOTIFY_SOCKET")
    if not addr: return
    if addr[0] == "@": addr = "\0" + addr[1:]
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            s.connect(addr); s.sendall(msg.encode())
    except OSError: pass


API_KEY = None
if args.api_key_file:
    API_KEY = open(args.api_key_file).read().strip()
    if not API_KEY: sys.exit("ROUTER_API_KEY_FILE is empty")

class Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        # A caller that hung up (for example after a client-side timeout) is counted, not logged as a traceback.
        if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError, TimeoutError)):
            with stats_lock: stats["clientGone"] += 1
            return
        super().handle_error(request, client_address)


# Bind before the slow model load so a taken port fails fast; listen only after warm-up, so /health is
# unreachable (connection refused) until the model is loaded and warm.
server = Server((args.host, args.port), None, bind_and_activate=False)
server.server_bind()

def load_settings(src, revision=None):
    """routing.json (abstain margin) from the adapter, or from merged weights; local dir or Hugging Face repo id."""
    rp = os.path.join(src, "routing.json")
    if not os.path.isdir(src):
        try:
            from huggingface_hub import hf_hub_download
            rp = hf_hub_download(src, "routing.json", revision=revision)
        except Exception: return {}  # noqa: BLE001 - optional file
    return json.load(open(rp)) if os.path.exists(rp) else {}


settings = load_settings(adapter, adapter_rev) if adapter else load_settings(args.weights, weights_rev)
margin = settings.get("abstain_margin", 0.0)
tok = AutoTokenizer.from_pretrained(args.weights, revision=weights_rev); enc = Encoder(tok)
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(args.weights, revision=weights_rev, dtype=getattr(torch, args.dtype), device_map={"": 0},
                                             attn_implementation="sdpa")
if adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, adapter, revision=adapter_rev).merge_and_unload()
model = model.eval()
t_load = time.time() - t0

enc_lock = threading.Lock()  # fast tokenizers are not safe to call from many threads at once


def encode(task):
    with enc_lock: return enc.encode(task)


def reply_for(t, e, scores):
    pick = decide(scores.tolist(), margin)
    agent = t["candidates"][e[3][pick - 1]] if pick else None
    reason = (f"Selected {agent['name']} for the {t['kind']} role: its skills" + (" and shared evidence" if agent.get("sharedContext") else "") + " fit the task."
              if agent else "No candidate has the required role, skills or evidence for this task.")
    return {"choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps({"agentId": agent["id"] if agent else None, "reason": reason})}}]}


@torch.inference_mode()
def infer(items):
    """items: list of (task, encoded). Returns one completion per item."""
    scores = forward(model, [(e[0], e[1]) for _, e in items])
    return [reply_for(t, e, s) for (t, e), s in zip(items, scores)]


pending = Queue(maxsize=512)
state = {"healthy": True, "beat": time.monotonic(), "stopping": False, "inflight": 0}
stats = collections.Counter()
lat = collections.deque(maxlen=2048)
stats_lock = threading.Lock()
carry = []  # an item that did not fit the previous batch's token budget


def fatal(e):
    s = str(e)
    return isinstance(e, RuntimeError) and any(k in s for k in ("CUDA error", "CUBLAS_STATUS", "CUDNN_STATUS", "cudaError", "illegal memory access"))


def run(live):
    """Runs one batch; on CUDA OOM retries the items one at a time instead of failing them all."""
    try:
        return infer([item for item, _ in live]), None
    except torch.cuda.OutOfMemoryError as e:
        torch.cuda.empty_cache()
        if len(live) == 1: return None, e
        with stats_lock: stats["oomSplits"] += 1
        out = []
        for one in live:
            r, err = run([one])
            out.append(r[0] if r else err)
        return out, None


def loop():
    while True:
        state["beat"] = time.monotonic()
        if carry: batch = [carry.pop()]
        else:
            try: batch = [pending.get(timeout=5)]
            except Empty: continue
        longest = len(batch[0][0][1][0])
        while len(batch) < args.batch:
            try: nxt = pending.get_nowait()
            except Empty: break
            longest2 = max(longest, len(nxt[0][1][0]))
            if longest2 * (len(batch) + 1) > args.max_batch_tokens: carry.append(nxt); break
            batch.append(nxt); longest = longest2
        live = [(item, fut) for item, fut in batch if fut.set_running_or_notify_cancel()]
        if len(live) < len(batch):
            with stats_lock: stats["skippedCallerGone"] += len(batch) - len(live)
        if not live: continue
        state["beat"] = time.monotonic(); t = time.perf_counter()
        try:
            results, err = run(live)
        except Exception as e:  # noqa: BLE001 - anything else fails this batch only, unless the GPU is broken
            results, err = None, e
        if results is None:
            for _, fut in live: fut.set_exception(err)
            with stats_lock: stats["batchErrors"] += 1
            if fatal(err):
                state["healthy"] = False
                log(f"fatal GPU error, exiting so systemd restarts the service: {type(err).__name__}: {str(err)[:300]}")
                os._exit(70)
            log(f"batch failed: {type(err).__name__}: {str(err)[:300]}")
            continue
        for (_, fut), r in zip(live, results):
            if isinstance(r, BaseException): fut.set_exception(r)
            else: fut.set_result(r)
        with stats_lock:
            stats["batches"] += 1; stats["lastBatchMs"] = round((time.perf_counter() - t) * 1000); stats["lastBatchSize"] = len(live)


def healthy(): return state["healthy"] and not state["stopping"] and time.monotonic() - state["beat"] < STALE_S


def pct(xs, p):
    if not xs: return None
    s = sorted(xs); return round(s[min(len(s) - 1, int(p / 100 * len(s)))])


class H(BaseHTTPRequestHandler):
    timeout = 60  # socket timeout: a stalled client cannot hold a thread forever

    def log_message(self, *a): pass  # never log request bodies or paths: tasks can contain private text

    def do_GET(self):
        if self.path == "/health":
            ok = healthy()
            self.send_response(200 if ok else 503); self.end_headers(); self.wfile.write(b"ok" if ok else b"unhealthy")
        elif self.path == "/metrics":
            with stats_lock:
                snap = dict(stats); xs = list(lat)
            body = json.dumps({"ready": healthy(), "modelId": args.model_id, "baseModel": E("ROUTER_BASE_MODEL"), "adapterId": E("ROUTER_ADAPTER_ID"),
                               "weights": args.weights, "mergedAtBoot": bool(adapter), "dtype": args.dtype, "abstainMargin": margin,
                               "uptimeS": round(time.time() - T_START), "queueDepth": pending.qsize(), "inflight": state["inflight"],
                               "counts": snap, "latencyMs": {"n": len(xs), "p50": pct(xs, 50), "p95": pct(xs, 95), "max": round(max(xs)) if xs else None},
                               "gpuGB": {"allocated": round(torch.cuda.memory_allocated() / 1e9, 2), "peakAllocated": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                                         "reserved": round(torch.cuda.memory_reserved() / 1e9, 2)}}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body)))
            self.end_headers(); self.wfile.write(body)
        else: self.send_error(404)

    def do_POST(self):
        if self.path not in ("/v1/route", "/v1/chat/completions"): return self.send_error(404)
        plain = self.path == "/v1/route"
        if API_KEY is not None and not hmac.compare_digest(self.headers.get("Authorization", "").encode(), ("Bearer " + API_KEY).encode()):
            with stats_lock: stats["unauthorized"] += 1
            return self.send_error(401)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 200_000: return self.send_error(413)
            data = json.loads(self.rfile.read(n))
            if plain: task = data
            else:
                if data.get("model") != args.model_id or data.get("stream") or [m["role"] for m in data["messages"]] != ["system", "user"]: return self.bad()
                task = json.loads(data["messages"][1]["content"])
            validate(task)
            encoded = encode(task)
        except (KeyError, IndexError, TypeError, ValueError, AttributeError): return self.bad()
        if state["stopping"]: return self.send_error(503)
        fut = Future(); t = time.perf_counter()
        with stats_lock: state["inflight"] += 1
        try:
            try:
                pending.put(((task, encoded), fut), timeout=5); reply = fut.result(timeout=REQUEST_TIMEOUT_S)
            except Exception:  # queue full, timeout or a failed batch
                fut.cancel()
                with stats_lock: stats["unavailable503"] += 1
                return self.send_error(503)
            if plain:
                reply = json.loads(reply["choices"][0]["message"]["content"]); reply["abstained"] = reply["agentId"] is None
            body = json.dumps(reply).encode(); self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            with stats_lock: stats["ok"] += 1; lat.append((time.perf_counter() - t) * 1000)
        finally:
            with stats_lock: state["inflight"] -= 1

    def bad(self):
        with stats_lock: stats["badRequest"] += 1
        return self.send_error(400)


server.RequestHandlerClass = H
# Warm up kernels at several lengths, and one full batch, before accepting traffic.
t1 = time.time()
for n in (2, 12, 40, 64):
    w = {"kind": "specialist", "task": "warm up", "candidates": [{"id": f"w{i}", "name": f"W{i}", "capabilities": ["warm up"]} for i in range(n)]}
    infer([(w, encode(w))])
w = {"kind": "specialist", "task": "warm up", "candidates": [{"id": f"w{i}", "name": f"W{i}", "capabilities": ["warm up"]} for i in range(16)]}
infer([(w, encode(w))] * max(1, args.batch))
log(f"ready model={args.model_id} weights={args.weights}@{weights_rev or 'default'} adapter={adapter or '(merged)'}@{adapter_rev or 'default'} base={E('ROUTER_BASE_MODEL')} adapterId={E('ROUTER_ADAPTER_ID')} "
    f"dtype={args.dtype} margin={margin} bind={args.host}:{args.port} load={t_load:.1f}s warm-up={time.time() - t1:.1f}s "
    f"start-to-ready={time.time() - T_START:.1f}s peakGB={torch.cuda.max_memory_allocated() / 1e9:.2f}")
threading.Thread(target=loop, daemon=True).start()


def watchdog():
    usec = int(E("WATCHDOG_USEC", "0") or 0)
    if not usec: return
    while True:
        if healthy(): sd_notify("WATCHDOG=1")
        time.sleep(usec / 1e6 / 3)


def stop(signum, frame):
    """SIGTERM: stop accepting, let queued and in-flight requests finish (systemd TimeoutStopSec bounds it)."""
    if state["stopping"]: return
    state["stopping"] = True; sd_notify("STOPPING=1")
    threading.Thread(target=server.shutdown, daemon=True).start()


signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
server.request_queue_size = 128  # listen backlog; the stdlib default of 5 drops SYNs when many callers connect at once
server.server_activate()
sd_notify("READY=1\nSTATUS=serving")
threading.Thread(target=watchdog, daemon=True).start()
server.serve_forever()
server.socket.close()  # refuse new connections while queued and in-flight requests finish
deadline = time.time() + 20
while (state["inflight"] or not pending.empty()) and time.time() < deadline: time.sleep(0.1)
log(f"stopped after draining (inflight={state['inflight']}, queued={pending.qsize()})")
