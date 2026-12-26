"""Paired warm PCM benchmark for the original and optimized replay on the Pocket."""
import json
import math
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from run_full import (register, Device, Tensor, make_encoder, make_replay, load_wav, load_nemo_meta,
                      spectral_params, _spectral_inputs, unpack_loop, detokenize)


def main():
    register()
    dev = Device["XH2"]
    folder = Path("full").resolve()
    pcm = load_wav("upstream/samples/hello.wav")
    _, vocab = load_nemo_meta("parakeet-tdt-0.6b-v3.nemo")
    params = spectral_params(folder)
    graph = make_encoder(folder, loop=True)
    replay = make_replay(folder, loop=True)
    names = ("original", "reused_input")
    expected = None
    rows = []
    for i in range(-2, 48):
        for name in (names if i % 2 == 0 else names[::-1]):
            before = dev.loads
            start = perf_counter_ns()
            spectrum = _spectral_inputs(pcm, *params)
            ready = perf_counter_ns()
            out = replay(spectrum) if name == "reused_input" else graph(Tensor(spectrum, device="XH2").realize()).numpy()
            transcript = detokenize(unpack_loop(out), vocab)
            end = perf_counter_ns()
            if expected is None:
                expected = out.copy()
            if not np.array_equal(expected, out) or (i >= 0 and dev.loads != before):
                raise RuntimeError("Decoder trace changed or model reloaded")
            if i >= 0:
                rows.append(dict(round=i, path=name, spectral_ms=(ready-start)/1e6, total_ms=(end-start)/1e6))
    summary = {}
    for name in names:
        subset = [r for r in rows if r["path"] == name]
        times = sorted(r["total_ms"] for r in subset)
        summary[name] = dict(median_ms=median(times), p95_ms=times[math.ceil(0.95 * len(times))-1],
                             spectral_ms=median(r["spectral_ms"] for r in subset))
    print(json.dumps(dict(audio="hello.wav", duration_s=len(pcm)/16000, transcript=transcript,
                          cpu_affinity=sorted(os.sched_getaffinity(0)), summary=summary, runs=rows), indent=2))


if __name__ == "__main__":
    main()
