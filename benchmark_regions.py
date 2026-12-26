"""Measure resident XH2 kernels and validate tinygrad dispatch on the Pocket."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

import numpy as np
from tinygrad import Device, Tensor, TinyJit

from xh2_backend.device import register, run_region
from xh2_backend.runtime import XH2Program


def reference(data, name):
    if name in ("query", "ffn"):
        return data[name + "_input"].astype(np.float16), data[name + "_output"]
    if name == "qkv":
        return (data["hidden"] + 0.5 * data["ffn_output"]).astype(np.float16), data["qkv_output"]
    if name == "residual":
        return data["hidden"].astype(np.float16), data["hidden"] + 0.5 * data["ffn_output"]
    x = data["query_input"].astype(np.float16)
    if name == "double":
        return x, x + x
    if name == "square":
        return x, x * x
    if name == "sum":
        return x, x.astype(np.float32).sum(axis=-1, keepdims=True)
    raise ValueError(f"Unknown reference {name}")


def error(actual, expected):
    if actual.shape != expected.shape:
        raise ValueError(f"Expected shape {expected.shape}, got {actual.shape}")
    difference = actual.astype(np.float64) - expected
    return float(np.linalg.norm(difference) / max(np.linalg.norm(expected.astype(np.float64)), 1e-12))


def benchmark(path, data, runs):
    meta = json.loads(path.with_suffix(".json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["artifact_sha256"]:
        raise ValueError(f"Bad digest for {path}")
    name = meta["name"]
    x, expected = reference(data, name)
    with XH2Program(path) as program:
        program.set_inputs(x)
        timing = program.benchmark(warmup=5, runs=runs)
        actual, = program.outputs()
        timing["output_ms"] = program.output_ms
        host_ms, upload_ms, download_ms = [], [], []
        for _ in range(runs):
            start = time.perf_counter_ns()
            program.run(x)
            host_ms.append((time.perf_counter_ns() - start) / 1e6)
            upload_ms.append(program.input_ms)
            download_ms.append(program.output_ms)
        timing["input_median_ms"] = statistics.median(upload_ms)
        timing["output_median_ms"] = statistics.median(download_ms)
        timing["input_bytes"] = x.nbytes
        timing["output_bytes"] = actual.nbytes
        timing["host_round_trip_median_ms"] = statistics.median(host_ms)
    deviation = error(actual, expected)
    if not deviation < 0.01:
        raise ValueError(f"{path} relative RMS error {deviation} exceeds tolerance")
    dev = Device["XH2"]
    before = dev.dispatches

    @TinyJit
    def apply(tensor):
        return run_region(path, tensor).realize()

    # Each input must reach the NPU on both capture and replay.
    with XH2Program(path) as direct:
        for scale in (1, -1, 0.5, 1.5):
            values = (x * scale).astype(np.float16)
            target, = direct.run(values)
            result = apply(Tensor(values, device="XH2").realize())
            np.testing.assert_array_equal(result.numpy(), target)
    if dev.dispatches - before != 4:
        raise RuntimeError("The region did not execute on every invocation")
    matmul_flops = 0
    nodes = meta["graph"]["nodes"]
    for node in nodes:
        if node["op"] == "matmul":
            k = nodes[node["src"][0]]["shape"][-2 if node["transpose_a"] else -1]
            matmul_flops += 2 * int(np.prod(node["shape"])) * k
    return dict(name=name, ncore=meta["ncore"], artifact=path.name, digest=meta["artifact_sha256"],
                frames=meta["frames"], relative_rmse=deviation, tinyjit_dispatches=4,
                matmul_gflops=matmul_flops / (1e6 * timing["median_ms"]), **timing)


def verify_chain(folder, data):
    path = folder / "double-75x1.hmm"
    if not path.exists():
        return None
    dev = Device["XH2"]
    x, _ = reference(data, "double")
    initial = Tensor(x, device="XH2").realize()
    before = dev.dispatches, dev.uploads, dev.downloads
    intermediate = run_region(path, initial).realize()
    result = run_region(path, intermediate).realize()
    np.testing.assert_array_equal(result.numpy(), x * 4)
    delta = [a - b for a, b in zip((dev.dispatches, dev.uploads, dev.downloads), before)]
    if delta != [2, 1, 1]:
        raise RuntimeError(f"Unexpected dispatch/upload/download counts {delta}")
    np.testing.assert_array_equal(intermediate.numpy(), x * 2)
    return dict(dispatches=2, uploads=1, downloads=1, verified=True)


def verify_attention_input(folder, data, winners):
    """Check accumulated error and both live outputs of the selected chain."""
    if not {"residual", "qkv"}.issubset(winners):
        return None
    dev = Device["XH2"]
    x, expected_skip = reference(data, "residual")
    initial = Tensor(x, device="XH2").realize()
    before = dev.dispatches, dev.uploads, dev.downloads
    skip = run_region(folder / winners["residual"], initial)
    qkv = run_region(folder / winners["qkv"], skip)
    Tensor.realize(skip, qkv)
    skip_error = error(skip.numpy(), expected_skip)
    qkv_error = error(qkv.numpy(), data["qkv_output"])
    delta = [a - b for a, b in zip((dev.dispatches, dev.uploads, dev.downloads), before)]
    if delta != [2, 1, 2] or not (skip_error < 0.01 and qkv_error < 0.01):
        raise RuntimeError(f"Incorrect attention inputs: transfers={delta}, errors={skip_error}, {qkv_error}")
    return dict(dispatches=2, uploads=1, downloads=2, verified=True,
                residual_relative_rmse=skip_error, qkv_relative_rmse=qkv_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("regions"))
    parser.add_argument("--reference", type=Path, default=Path("reference.npz"))
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    register()
    with np.load(args.reference) as data:
        results = []
        paths = sorted(args.folder.glob("*.hmm"))
        random.Random(42).shuffle(paths)
        for path in paths:
            row = benchmark(path, data, args.runs)
            results.append(row)
            print(path.name, "median ms", row["median_ms"], "relative RMS", row["relative_rmse"], flush=True)
        if not results:
            parser.error("No XH2 artifacts found")
        winners = {}
        for row in sorted(results, key=lambda x: x["median_ms"]):
            winners.setdefault(row["name"], row["artifact"])
        report = dict(candidates=results, fastest_resident=winners, chain=verify_chain(args.folder, data))
        report["attention_inputs"] = verify_attention_input(args.folder, data, winners)
        output = args.output or args.folder / "region-results.json"
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
