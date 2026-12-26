"""Pair a previous decoder-loop.hmm with the installed one on the same Pocket."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from check_loop import test_inputs
from run_full import (register, Device, make_replay, load_wav, load_nemo_meta,
                      spectral_params, _spectral_inputs, unpack_loop, detokenize)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path, help="Older decoder-loop.hmm with adjacent .ports.json")
    args = parser.parse_args()
    register()
    dev = Device["XH2"]
    folder = Path("full").resolve()
    pcm = load_wav("upstream/samples/hello.wav")
    _, vocab = load_nemo_meta("parakeet-tdt-0.6b-v3.nemo")
    params = spectral_params(folder)
    replay = {"previous": make_replay(folder, loop=True, loop_path=args.previous.resolve()),
              "current": make_replay(folder, loop=True)}
    report = {}
    for name, audio in test_inputs(pcm)[:4]:
        times = {key: [] for key in replay}
        expected = None
        for i in range(-2, 30):
            for key in (replay if i % 2 == 0 else reversed(replay)):
                before = dev.loads
                start = perf_counter_ns()
                result = replay[key](_spectral_inputs(audio, *params))
                stats = {}
                tokens = unpack_loop(result, stats=stats, reuse_predictor=True)
                text = detokenize(tokens, vocab)
                elapsed = (perf_counter_ns() - start) / 1e6
                if expected is None:
                    expected = result.copy()
                if not np.array_equal(expected, result) or (i >= 0 and dev.loads != before):
                    raise RuntimeError(f"Trace mismatch or reload for {key} on {name}")
                if i >= 0:
                    times[key].append(elapsed)
        summary = {k: dict(median_ms=median(v), p95_ms=sorted(v)[28]) for k, v in times.items()}
        report[name] = dict(summary=summary, transcript=text, decisions=stats["decisions"],
                            predictions=stats["predictions"], times_ms=times)
    print(json.dumps(dict(audio="hello.wav", duration_s=len(pcm)/16000,
                          cpu_affinity=sorted(os.sched_getaffinity(0)), results=report), indent=2))


if __name__ == "__main__":
    main()
