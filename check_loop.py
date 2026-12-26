"""Cross-check every decision of the device loop against the fused host loop."""
from contextlib import ExitStack
from pathlib import Path
import numpy as np
from run_full import load_wav, _spectral_inputs, spectral_params, stages, XH2Program, open_decoder
from xh2_backend.decoder import unpack_loop


def main():
    folder = Path("full")
    audio = load_wav("upstream/samples/hello.wav")
    window, indices = spectral_params(folder)
    with ExitStack() as stack:
        encoder = [stack.enter_context(XH2Program(path)) for path, _ in stages(folder)]
        reference = stack.enter_context(open_decoder(folder, projected=True, fused=True))
        loop = stack.enter_context(XH2Program(folder / "decoder-loop.hmm"))
        for name, pcm in [("speech", audio), ("reverse", audio[::-1].copy()),
                          ("silence", np.zeros_like(audio)), ("shift", np.roll(audio, 16000)),
                          ("repeat", audio)]:
            x = _spectral_inputs(pcm, window, indices)
            for program in encoder:
                x, = program.run(x)
            expected, actual = [], []
            tokens = reference(x, trace=expected)
            raw, = loop.run(x)
            result = unpack_loop(raw, trace=actual)
            if tokens != result or expected != actual:
                raise RuntimeError(f"{name}: decision mismatch {expected} vs {actual}")
            print(f"{name}: matched {len(expected)} decisions, {len(tokens)} tokens, "
                  f"{loop.dispatch_ms:.2f} ms loop dispatch", flush=True)


if __name__ == "__main__":
    main()
