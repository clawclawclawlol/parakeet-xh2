"""Time PCM-to-text on the Pocket with one tinygrad graph for the XH2 encoder."""
import argparse
import hashlib
import json
import os
from contextlib import nullcontext
from functools import partial
from pathlib import Path
import statistics
import sys
import time

import numpy as np
from tinygrad import Device, Tensor, TinyJit, dtypes
from xh2_backend.device import register, run_binary
from xh2_backend.decoder import LOOP_SHAPE, open_decoder, unpack_loop
from xh2_backend.features import _spectral_inputs, spectral_params
from xh2_backend.runtime import XH2Program

sys.path.insert(0, str(Path(__file__).resolve().parent / "upstream"))
from parakeet_tinygrad.model import detokenize
from parakeet_tinygrad.weights import load_nemo_meta
from scripts.transcribe import load_wav


def stages(folder):
    return [(folder / "features.hmm", (1, 600, 128)),
            (folder / "subsample.hmm", (1, 75, 1024)),
            (folder / "encoder/encoder_graph.strip.hmm", (1, 75, 1024)),
            (folder / "decoder-encode.hmm", (1, 75, 640))]


def make_encoder(folder, *, loop=False, loop_path=None):
    programs = [(p, shape, dtypes.half) for p, shape in stages(folder)]
    if loop:
        programs.append((loop_path or folder / "decoder-loop.hmm", LOOP_SHAPE, dtypes.int32))
    schedule = [(p, shape, dtype, hashlib.sha256(p.read_bytes()).hexdigest()) for p, shape, dtype in programs]

    @TinyJit
    def encode(x):
        for path, shape, dtype, digest in schedule:
            x = run_binary(path, (x,), shape, dtype, digest)
        return x.realize()

    # Start directly in capture to avoid installing a second copy of the model.
    encode.cnt = 1
    return encode


def make_replay(folder, *, loop=False, loop_path=None):
    """Reuse one fixed tinygrad input per serialized inference stream."""
    graph = make_encoder(folder, loop=loop, loop_path=loop_path)
    shape = tuple(json.loads((folder / "features.ports.json").read_text())["shape"])
    # Bind once so repeat calls avoid creating and scheduling two tinygrad copy graphs.
    tensor = Tensor.empty(*shape, device="XH2", dtype=dtypes.half).realize()
    buf = tensor._buffer()
    allocator = buf.allocator
    storage = buf.get_storage().buf
    output_shape, dtype = (LOOP_SHAPE, np.int32) if loop else ((1, 75, 640), np.float16)

    def replay(spectrum):
        if spectrum.shape != shape or spectrum.dtype != np.float16 or not spectrum.flags.c_contiguous:
            raise ValueError(f"Expected contiguous FP16 spectral input {shape}")
        allocator._copyin(storage, memoryview(spectrum).cast("B"))
        result = graph(tensor)
        if result.shape != output_shape or result.dtype != (dtypes.int32 if loop else dtypes.half):
            raise RuntimeError("Unexpected XH2 graph output")
        out = np.empty(output_shape, dtype)
        allocator._copyout(memoryview(out).cast("B"), result.uop.buffer.get_storage().buf)
        return out

    return replay


def inspect_stages(folder, spectrum, reference):
    with np.load(reference) as expected:
        value = spectrum
        for (path, shape), key in zip(stages(folder), ("mel", "hidden", "layer23")):
            with XH2Program(path) as program:
                value, = program.run(value)
            if value.shape != shape or not np.isfinite(value).all():
                raise RuntimeError(f"Bad output from {path}")
            target = expected[key].astype(np.float64)
            error = np.linalg.norm(value - target) / np.linalg.norm(target)
            print(key, "relative RMS", error, file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("full"))
    parser.add_argument("--audio", default="upstream/samples/hello.wav")
    parser.add_argument("--checkpoint", default="parakeet-tdt-0.6b-v3.nemo")
    parser.add_argument("--reference", type=Path, help="Compare intermediate tensors outside the benchmark")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--decoder", choices=["auto", "split", "fused", "loop"], default="auto")
    parser.add_argument("--check-alternate", action="store_true")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("Expected at least one measured run")
    register()
    dev = Device["XH2"]
    folder = args.folder.resolve()
    manifest = json.loads((folder / "encoder/ports/encoder.json").read_text())
    if manifest["steps"] != 24 or manifest["shape"] != [1, 75, 1024]:
        raise ValueError("This runner expects the complete 24-layer 75-frame XH2 program")
    audio = load_wav(args.audio)
    _, vocab = load_nemo_meta(args.checkpoint)
    window, indices = spectral_params(folder)
    if args.reference:
        inspect_stages(folder, _spectral_inputs(audio, window, indices), args.reference)
    start = time.perf_counter()
    mode = args.decoder
    if mode == "auto":
        mode = ("loop" if (folder / "decoder-loop.hmm").is_file() else
                "fused" if (folder / "decoder-step.hmm").is_file() else "split")
    loop = mode == "loop"
    replay = make_replay(folder, loop=loop)
    if loop:
        ports = json.loads((folder / "decoder-loop.ports.json").read_text())
        context = nullcontext(partial(unpack_loop, reuse_predictor=ports.get("reuse_predictor", False)))
    else:
        context = open_decoder(folder, projected=True, fused=mode == "fused")
    with context as decode:
        setup_ms = (time.perf_counter() - start) * 1000

        def run(pcm):
            before = dev.dispatches, dev.uploads, dev.downloads, dev.loads
            t0 = time.perf_counter()
            spectrum = _spectral_inputs(pcm, window, indices)
            t1 = time.perf_counter()
            out = replay(spectrum)
            t2 = time.perf_counter()
            decoder_stats = {}
            tokens = decode(out, 68, stats=decoder_stats)
            text = detokenize(tokens, vocab)
            t3 = time.perf_counter()
            if not loop and not np.isfinite(out).all():
                raise RuntimeError("Encoder produced non-finite projections")
            after = dev.dispatches, dev.uploads, dev.downloads, dev.loads
            dispatches, uploads, downloads, loads = (a-b for a, b in zip(after, before))
            if (dispatches, uploads, downloads) != (4 + loop, 1, 1):
                raise RuntimeError(f"Unexpected graph transfers {before} -> {after}")
            row = dict(total_ms=(t3-t0)*1000, spectral_ms=(t1-t0)*1000, transcript=text, tokens=tokens,
                       graph_loads=loads, graph_uploads=uploads, graph_downloads=downloads,
                       graph_dispatches=dispatches, decoder=decoder_stats)
            if loop:
                row.update(encoder_decoder_ms=(t2-t1)*1000, unpack_text_ms=(t3-t2)*1000)
            else:
                row.update(encoder_ms=(t2-t1)*1000, decode_ms=(t3-t2)*1000)
            print(round(row["total_ms"], 2), "ms", text, file=sys.stderr, flush=True)
            return row

        cold = run(audio)
        alternate = None
        if args.check_alternate:
            alternate = run(audio[::-1].copy())
            if alternate["tokens"] == cold["tokens"]:
                raise RuntimeError("Reversed audio yielded identical tokens")
        runs = [run(audio) for _ in range(args.runs)]
        if any(row["tokens"] != cold["tokens"] or row["graph_loads"] for row in runs):
            raise RuntimeError("Unstable token stream or model reload during replay")
    median = statistics.median(row["total_ms"] for row in runs)
    print(json.dumps(dict(model="parakeet-tdt-0.6b-v3", device="Tiiny Pocket XH2 + ARM",
                          audio=Path(args.audio).name, duration_s=len(audio)/16000,
                          valid_frames=68, padded_frames=75, layers=24, setup_ms=setup_ms,
                          decoder=mode, cpu_affinity=sorted(os.sched_getaffinity(0)),
                          spectral_gather="xh2" if indices is None else "arm",
                          cold=cold, reversed_audio=alternate, runs=runs, median_ms=median,
                          median_rtf=median*16/len(audio)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
