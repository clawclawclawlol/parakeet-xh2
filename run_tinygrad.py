#!/usr/bin/env python3
"""Run the upstream Parakeet demo on a named tinygrad backend."""

import argparse
from contextlib import nullcontext
import json
import os
import statistics
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "upstream"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="CPU:LLVM")
    parser.add_argument("--audio", type=Path, default=UPSTREAM / "samples/hello.wav")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / ".cache/model/parakeet-tdt-0.6b-v3.nemo")
    parser.add_argument("--model-id", default="nvidia/parakeet-tdt-0.6b-v3")
    offload = parser.add_mutually_exclusive_group()
    offload.add_argument("--xh2-regions", type=Path, help="Directory with tuned XH2 regions and region-results.json")
    offload.add_argument("--xh2-query", type=Path, help="Use an XH2 artifact for the first query projection")
    parser.add_argument("--precision", choices=("float32", "half", "bfloat16"), default="float32")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if args.warmup < 0 or args.runs < 1:
        parser.error("--warmup must be nonnegative and --runs must be positive")
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint does not exist: {args.checkpoint}")
    if args.xh2_query and not args.xh2_query.is_file():
        parser.error(f"XH2 artifact does not exist: {args.xh2_query}")

    os.environ.update(
        DEV=args.device,
        PARAKEET_DTYPE=args.precision,
        PARAKEET_DECODER_DTYPE=args.precision,
        PARAKEET_SYMBOLIC="0",
        PARAKEET_JIT_CACHE="",
    )
    if args.xh2_query:
        os.environ["JIT"] = "0"  # XH2 host calls must run on each transcription.
    os.environ.setdefault("CACHEDB", str(ROOT / ".cache/tinygrad.db"))
    sys.path.insert(0, str(UPSTREAM))
    from scripts.transcribe import load_wav
    from parakeet_tinygrad.model import CHUNK, ParakeetTDT
    from tinygrad import Device

    audio = load_wav(str(args.audio))
    device = Device[Device.DEFAULT]
    print(f"Loading {args.model_id} on {Device.DEFAULT} ({args.device})", file=sys.stderr, flush=True)
    start = time.perf_counter()
    model, vocabulary = ParakeetTDT.from_pretrained(path=args.checkpoint)
    device.synchronize()
    load_s = time.perf_counter() - start
    warmup_ms = []
    measured_ms = []
    transcripts = []
    query_context = nullcontext({})
    if args.xh2_query:
        from xh2_query import offload_query
        query_context = offload_query(model, args.xh2_query)
    elif args.xh2_regions:
        from xh2_backend.parakeet import offload_regions
        query_context = offload_regions(model, args.xh2_regions)
    with query_context as xh2_counts:
        for index in range(args.warmup + args.runs):
            device.synchronize()
            start = time.perf_counter()
            transcript = model.transcribe(audio, vocabulary)
            device.synchronize()
            elapsed_ms = 1000 * (time.perf_counter() - start)
            if index < args.warmup:
                warmup_ms.append(elapsed_ms)
                kind = "Warm-up"
            else:
                measured_ms.append(elapsed_ms)
                transcripts.append(transcript)
                kind = "Measured"
            print(f"{kind} run {index + 1}: {elapsed_ms:.1f} ms", file=sys.stderr, flush=True)

    if args.xh2_query and not xh2_counts["xh2_dispatches"]:
        raise RuntimeError("The transcription did not use the requested XH2 projection")
    if args.xh2_regions and xh2_counts["xh2_dispatches"] != 2 * (args.warmup + args.runs):
        raise RuntimeError(f"Unexpected XH2 dispatch count: {xh2_counts}")
    duration_s = len(audio) / 16000
    median_ms = statistics.median(measured_ms)
    backend = "tinygrad with XH2 query projection" if args.xh2_query else "tinygrad"
    if args.xh2_regions:
        backend = "tinygrad with XH2 feed-forward residual and QKV projections"
    print(json.dumps({
        "backend": backend,
        "requested_device": args.device,
        "actual_device": Device.DEFAULT,
        "model": args.model_id,
        "checkpoint": args.checkpoint.name,
        "precision": args.precision,
        "jitbeam": os.environ.get("JITBEAM", "0"),
        "decoder_chunk_steps": CHUNK,
        "audio_file": args.audio.name,
        "audio_duration_s": duration_s,
        "model_load_s": load_s,
        "warmup_ms": warmup_ms,
        "measured_ms": measured_ms,
        "median_ms": median_ms,
        "median_real_time_factor": median_ms / (1000 * duration_s),
        "transcripts": transcripts,
        **xh2_counts,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
