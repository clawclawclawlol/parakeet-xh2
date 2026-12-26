"""Parakeet features with host windowed FFT and XH2 sparse log-mel projection."""

from contextlib import contextmanager
import json
from pathlib import Path
import shutil

import numpy as np

from .runtime import XH2Program


FRAMES = 541
BUCKET = 600
MELS = 128
POWER_SCALE = 256
FILTER_SCALE = 32


def spectral_params(folder):
    """Support both the compact power spectrum and earlier host-expanded packages."""
    shape = json.loads((folder / "features.ports.json").read_text())["shape"]
    with np.load(folder / "features.npz") as params:
        if shape == [1, FRAMES, 256]:
            return params["window"], None
        if shape != [1, FRAMES, *params["indices"].shape]:
            raise ValueError(f"Unknown XH2 spectral input shape {shape}")
        return params["window"], params["indices"]


def _spectral_inputs(audio, window, indices):
    """Prepare sparse FFT bins without quantizing quiet frequencies against loud ones."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1 or len(audio) // 160 != FRAMES:
        raise ValueError(f"Expected {FRAMES} frames of 16 kHz mono PCM")
    signal = np.empty_like(audio)
    signal[0] = audio[0]
    signal[1:] = audio[1:] - np.float32(0.97) * audio[:-1]
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(signal, (256, 256)), 512)[::160][:FRAMES]
    spectrum = np.fft.rfft(frames * np.pad(window, (56, 56)), axis=-1)
    power = (spectrum.real ** 2 + spectrum.imag ** 2) * POWER_SCALE
    if not np.isfinite(power).all() or power.max() > np.finfo(np.float16).max:
        raise ValueError("Spectral power exceeds the compiled FP16 range")
    if indices is None:
        return np.ascontiguousarray(power[None, :, :256], dtype=np.float16)
    # Convert the 257 distinct bins once before expanding to 128 x 12 entries.
    return np.take(power.astype(np.float16)[None], indices, axis=2)


@contextmanager
def open_features(folder):
    """Keep the feature model loaded for multiple independent utterances."""
    folder = Path(folder)
    window, indices = spectral_params(folder)
    with XH2Program(folder / "features.hmm") as graph:
        def extract(audio):
            spectrum = _spectral_inputs(audio, window, indices)
            result, = graph.run(spectrum)
            return result

        yield extract


def features(audio, folder):
    """Run the compiled 541-frame feature extractor and return [1, 600, 128] FP16."""
    with open_features(folder) as extract:
        return extract(audio)


def _build(folder, window, filters):
    from .compiler import _constant, hmcc, hmir, ir, xh2
    from tiiny_ir import BuildOptions, block, build, sequence

    # Each mel filter has at most twelve active bins in this checkpoint.
    count = int(np.count_nonzero(filters, axis=1).max())
    indices = np.zeros((MELS, count), dtype=np.int32)
    coeff = np.zeros((MELS, count), dtype=np.float32)
    for i, row in enumerate(filters):
        bins = np.flatnonzero(row)
        indices[i, :len(bins)] = bins
        coeff[i, :len(bins)] = row[bins]

    @block
    def log_mel(spectrum):
        def fp16(*shape):
            return ir.RankedTensorType.get(shape, ir.F16Type.get())

        def binary(left, right, op):
            if np.isscalar(right):
                right = _constant(np.full((1,) * len(left.type.shape), right, dtype=np.float16))
            return hmir.BinaryOp(left.type, left, right, op).result

        def reduce_frames(value):
            return xh2.ReduceOp(fp16(1, 1, MELS), value, [1], hmcc.ReduceType.Sum, keep_dim=True).result

        add, mul, sub = hmir.BinaryType.Add, hmir.BinaryType.Mul, hmir.BinaryType.Sub
        coefficients = _constant((coeff * FILTER_SCALE).astype(np.float16)[None, None, :, :])
        spectrum = hmir.GatherOp(fp16(1, FRAMES, MELS, count), spectrum, _constant(indices), 2).result
        weighted = binary(spectrum, coefficients, mul)
        mel = xh2.ReduceOp(fp16(1, FRAMES, MELS), weighted, [3], hmcc.ReduceType.Sum, keep_dim=False).result
        # Both the signal and log guard are scaled. Centering cancels log(scale).
        guarded = binary(mel, (2 ** -24) * POWER_SCALE * FILTER_SCALE, add)
        log = hmir.UnaryOp(mel.type, guarded, hmir.UnaryFunc.Log).result
        mean = binary(reduce_frames(log), 1 / FRAMES, mul)
        centered = binary(log, mean, sub)
        variance = binary(reduce_frames(binary(centered, centered, mul)), 1 / (FRAMES - 1), mul)
        std = hmir.UnaryOp(variance.type, variance, hmir.UnaryFunc.Sqrt).result
        inv_std = hmir.UnaryOp(std.type, binary(std, 1e-5, add), hmir.UnaryFunc.Reciprocal).result
        normalized = binary(centered, inv_std, mul)
        return hmir.PadOp(fp16(1, BUCKET, MELS), normalized, [0, 0, 0], [0, BUCKET - FRAMES, 0], 0).result

    if indices.max() >= 256:
        raise ValueError("This bucket excludes the Nyquist bin")
    program = sequence(log_mel, shape=(1, FRAMES, 256))
    path = build(program, options=BuildOptions(ncore=2, jobs=2), cache_dir=folder / "features-cache").hmm
    shutil.copyfile(path, folder / "features.hmm")
    shutil.copyfile(path.with_name("ports.json"), folder / "features.ports.json")
    np.savez(folder / "features.npz", indices=indices, window=window)


if __name__ == "__main__":
    from parakeet_tinygrad.weights import load_nemo

    folder = Path(".cache/full")
    folder.mkdir(parents=True, exist_ok=True)
    _, state, _ = load_nemo(Path(".cache/model/parakeet-tdt-0.6b-v3.nemo"))
    _build(folder, state["preprocessor.featurizer.window"].numpy(), state["preprocessor.featurizer.fb"].numpy()[0])
