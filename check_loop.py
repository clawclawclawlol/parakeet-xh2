"""Cross-check every decision of the device loop against the fused host loop."""
from contextlib import ExitStack
import argparse
from pathlib import Path
import numpy as np
from run_full import register, make_replay, load_wav, _spectral_inputs, spectral_params, stages, XH2Program, open_decoder
from xh2_backend.decoder import unpack_loop


def test_inputs(audio, extended=False):
    clips = [("speech", audio), ("reverse", audio[::-1].copy()),
             ("silence", np.zeros_like(audio)), ("shift", np.roll(audio, 16000)),
             ("repeat", audio)]
    if extended:
        clips += [(f"offset-{n}", np.roll(audio, n)) for n in (1127, 7500, 28000, 40000, 51200, 66800, 81000)]
        clips += [(f"gain-{scale}", audio * scale) for scale in (0.2, 0.5, 0.9)]
        clips += [(f"shift-{n}", np.roll(audio, n)) for n in range(0, 86000, 3360)]
    return clips


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended", action="store_true", help="Also test different levels and frame offsets")
    args = parser.parse_args()
    register()
    folder = Path("full").resolve()
    audio = load_wav("upstream/samples/hello.wav")
    window, indices = spectral_params(folder)
    with ExitStack() as stack:
        encoder = [stack.enter_context(XH2Program(path)) for path, _ in stages(folder)]
        reference = stack.enter_context(open_decoder(folder, projected=True, fused=True))
        replay = make_replay(folder, loop=True)
        clips = test_inputs(audio, args.extended)
        count = 0
        for name, pcm in clips:
            x = _spectral_inputs(pcm, window, indices)
            raw = replay(x)
            for program in encoder:
                x, = program.run(x)
            expected, actual = [], []
            tokens = reference(x, trace=expected)
            result = unpack_loop(raw, trace=actual)
            if tokens != result or expected != actual:
                raise RuntimeError(f"{name}: decision mismatch {expected} vs {actual}")
            count += len(expected)
        print(f"Matched {count} decisions across {len(clips)} inputs", flush=True)


if __name__ == "__main__":
    main()
