"""Run a balanced local HTTP comparison on the Pocket. Read Studio auth from stdin."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from itertools import permutations
import json
import math
import os
from pathlib import Path
import random
from statistics import median
import sys
import threading
from time import perf_counter_ns
import wave

import numpy as np
from run_full import (register, Tensor, make_encoder, _spectral_inputs, spectral_params, load_nemo_meta,
                      open_decoder, detokenize, Device, unpack_loop)

MODEL = "nvidia/Parakeet-TDT-0.6B-V3"
API = "/v1/audio/transcriptions"
BOUNDARY = "parakeet-pocket-local-7f6dac"
PREFIX = (f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{MODEL}\r\n'
          f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="file"; filename="clip.wav"\r\n'
          'Content-Type: audio/wav\r\n\r\n').encode()
SUFFIX = f"\r\n--{BOUNDARY}--\r\n".encode()


def request(port, body, key=None):
    headers = {"Content-Type": f"multipart/form-data; boundary={BOUNDARY}", "Connection": "close"}
    if key is not None:
        headers["Authorization"] = "Bearer " + key
    start = perf_counter_ns()
    conn = HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        conn.request("POST", API, body, headers)
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Local transcription failed with status {response.status}")
        text = json.loads(response.read())["text"]
        ms = (perf_counter_ns() - start) / 1e6
        return text, ms
    finally:
        conn.close()


def handler(infer):
    class Transcription(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            if self.path != API or not 1 <= length <= 256000:
                return self.send_error(400)
            data = self.rfile.read(length)
            if not (data.startswith(PREFIX) and data.endswith(SUFFIX)):
                return self.send_error(400)
            with wave.open(BytesIO(data[len(PREFIX):-len(SUFFIX)])) as f:
                if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2):
                    return self.send_error(400)
                pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32) / 32768
            text, self.server.latest = infer(pcm)
            content = json.dumps({"text": text}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *args):
            pass
    return Transcription


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--xh2-only", action="store_true", help="Compare split, fused and device-loop decoders locally")
    args = parser.parse_args()
    if args.rounds < 6 or args.rounds % 6:
        parser.error("Use a positive multiple of six for balanced order")
    key = None if args.xh2_only else sys.stdin.readline().strip()
    if not args.xh2_only and not key:
        raise ValueError("Missing Studio auth")
    register()
    audio = Path("upstream/samples/hello.wav").read_bytes()
    body = PREFIX + audio + SUFFIX
    folder = Path("full").resolve()
    _, vocab = load_nemo_meta("parakeet-tdt-0.6b-v3.nemo")
    window, indices = spectral_params(folder)
    dev = Device["XH2"]
    encode = make_encoder(folder)
    names = ("split" if args.xh2_only else "studio", "fused", "loop")
    if not args.xh2_only and not (folder / "decoder-loop.hmm").is_file():
        names = ("studio", "split", "fused")
    encode_loop = make_encoder(folder, loop=True) if "loop" in names else None
    warmup, measurements = [], []
    expected = expected_tokens = None
    with ExitStack() as stack:
        decoders = {name: stack.enter_context(open_decoder(folder, projected=True, fused=name == "fused"))
                    for name in names if name in ("split", "fused")}
        decoders["loop"] = unpack_loop

        def infer(pcm):
            before = dev.dispatches, dev.uploads, dev.downloads, dev.loads
            t0 = perf_counter_ns()
            spectrum = _spectral_inputs(pcm, window, indices)
            t1 = perf_counter_ns()
            loop = backend == "loop"
            out = (encode_loop if loop else encode)(Tensor(spectrum, device="XH2").realize()).numpy()
            t2 = perf_counter_ns()
            stats = {}
            tokens = decoders[backend](out, 68, stats=stats)
            text = detokenize(tokens, vocab)
            t3 = perf_counter_ns()
            after = dev.dispatches, dev.uploads, dev.downloads, dev.loads
            delta = [a-b for a,b in zip(after, before)]
            if delta[:3] != [4 + loop, 1, 1] or (not loop and not np.isfinite(out).all()):
                raise RuntimeError("Bad encoder output or transfer count")
            timing = dict(spectral_ms=(t1-t0)/1e6, pcm_ms=(t3-t0)/1e6, loads=delta[3],
                          calls=stats["dispatches"], tokens=tokens)
            if loop:
                timing.update(encoder_decoder_ms=(t2-t1)/1e6, unpack_text_ms=(t3-t2)/1e6)
            else:
                timing.update(encoder_ms=(t2-t1)/1e6, decoder_ms=(t3-t2)/1e6)
            return text, timing

        server = stack.enter_context(HTTPServer(("127.0.0.1", 0), handler(infer)))
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        stack.callback(worker.join)
        stack.callback(server.shutdown)
        rng = random.Random(42)
        orders = list(permutations(names)) * (args.rounds // 6)
        rng.shuffle(orders)
        for i, order in enumerate([names, names] + orders):
            for backend in order:
                row = {"backend": backend, "round": i - 2}
                if backend == "studio":
                    text, latency = request(80, body, key)
                else:
                    text, latency = request(server.server_port, body)
                    row.update(server.latest)
                    tokens = row.pop("tokens")
                    if expected_tokens is None:
                        expected_tokens = tokens
                    if tokens != expected_tokens or (i >= 2 and row["loads"]):
                        raise RuntimeError(f"{backend} tokens changed or encoder reloaded")
                if expected is None:
                    expected = text
                if text != expected:
                    raise RuntimeError(f"{backend} transcript mismatch: {text!r}")
                row["http_ms"] = latency
                (warmup if i < 2 else measurements).append(row)
            if i < 2 or (i - 1) % 6 == 0:
                print(i - 1, [(r["backend"], round(r["http_ms"], 1))
                              for r in (warmup if i < 2 else measurements)[-3:]], file=sys.stderr)
    summary = {}
    for name in names:
        rows = [r for r in measurements if r["backend"] == name]
        times = sorted(r["http_ms"] for r in rows)
        summary[name] = dict(median_ms=median(times), p95_ms=times[math.ceil(0.95 * len(times))-1])
        if name != "studio":
            stages = ("encoder_decoder_ms", "unpack_text_ms") if name == "loop" else ("encoder_ms", "decoder_ms")
            summary[name].update({k: median(r[k] for r in rows) for k in ("spectral_ms", *stages, "pcm_ms", "calls")})
    print(json.dumps(dict(model=MODEL, wav_sha256=sha256(audio).hexdigest(), rounds=args.rounds,
                          cpu_affinity=sorted(os.sched_getaffinity(0)),
                          spectral_gather="xh2" if indices is None else "arm",
                          timing="Pocket loopback HTTP, new connection through JSON text, one request at a time",
                          transcript=expected, xh2_tokens=expected_tokens, summary=summary, warmup=warmup,
                          measurements=measurements), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
