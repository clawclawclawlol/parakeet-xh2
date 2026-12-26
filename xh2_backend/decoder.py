"""Parakeet-TDT v3 greedy decoding with XH2 predictor and joint networks."""

from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

from .runtime import XH2Program


BLANK = 8192
MAX_SYMBOLS = 10
HIDDEN = 640


LOOP_SHAPE = (1, 1, 704)


def unpack_loop(result, num_frames=68, *, stats=None, trace=None, reuse_predictor=False):
    """Validate the bounded device trace, including the ten-symbol safety advance."""
    if num_frames != 68 or result.shape != LOOP_SHAPE or result.dtype != np.int32:
        raise ValueError("Expected the 68-frame XH2 decoder trace")
    words = result.ravel()
    count, end = int(words[0]), int(words[1])
    if not 1 <= count <= num_frames * MAX_SYMBOLS:
        raise RuntimeError(f"Bad decision count from XH2: {count}")
    tokens = []
    frame = symbols = 0
    for word in words[2:2 + count].tolist():
        token, duration = word & 65535, word >> 16
        if token > BLANK or not 0 <= duration <= 4 or frame >= num_frames:
            raise RuntimeError("Bad token or duration from XH2")
        if trace is not None:
            trace.append((token, duration))
        if token != BLANK:
            tokens.append(token)
        symbols += 1
        advance = duration + (symbols == MAX_SYMBOLS)
        frame += advance
        if advance:
            symbols = 0
    if frame != end or frame < num_frames:
        raise RuntimeError("Incomplete XH2 decision trace")
    if stats is not None:
        # Initial call plus every emitted token that has a following decision.
        predictions = 1 + len(tokens) - int(token != BLANK) if reuse_predictor else count
        stats.update(predictions=predictions, decisions=count, dispatches=1, uploads=0, downloads=1)
    return tokens


@contextmanager
def open_decoder(folder: Path, *, projected: bool = False, fused: bool = False):
    """Reuse the predictor and joint. With projected=True accept [1,75,640] joint inputs."""
    folder = Path(folder)
    embeddings = np.load(folder / "decoder-embedding.npy", mmap_mode="r")
    if embeddings.shape != (BLANK + 1, HIDDEN) or embeddings.dtype != np.float16:
        raise ValueError("Invalid v3 embedding table")
    with ExitStack() as stack:
        encode = None if projected else stack.enter_context(XH2Program(folder / "decoder-encode.hmm"))
        if fused:
            step = stack.enter_context(XH2Program(folder / "decoder-step.hmm"))
        else:
            predict = stack.enter_context(XH2Program(folder / "decoder-predict.hmm"))
            joint = stack.enter_context(XH2Program(folder / "decoder-joint.hmm"))

        def transcribe(encoded: np.ndarray, num_frames: int = 68, *, stats=None, trace=None) -> list[int]:
            if not 0 <= num_frames <= 75:
                raise ValueError(f"Expected 0 to 75 valid encoder frames, got {num_frames}")
            if not num_frames:
                return []
            if encode is None:
                if encoded.shape != (1, 75, HIDDEN) or encoded.dtype != np.float16:
                    raise ValueError("Expected FP16 joint encoder projection shaped [1, 75, 640]")
                frames = encoded
            else:
                frames, = encode.run(encoded)
            # Each predictor input holds [token embedding, h0, c0, h1, c1].
            # The output replaces the embedding with the joint predictor projection.
            # The fused graph appends one encoder frame to the predictor input.
            state = np.zeros((1, 1, (6 if fused else 5) * HIDDEN), np.float16)
            state[..., :HIDDEN] = embeddings[BLANK]
            predictions = decisions = 0
            upload_ms = dispatch_ms = download_ms = 0.0
            if not fused:
                state, = predict.run(state)
                predictions += 1
                pair = np.empty((1, 1, 2 * HIDDEN), np.float16)
            tokens = []
            frame = symbols = 0
            while frame < num_frames:
                if fused:
                    state[..., 5 * HIDDEN:] = frames[:, frame:frame + 1]
                    output, = step.run(state)
                    if stats is not None:
                        upload_ms += step.input_ms
                        dispatch_ms += step.dispatch_ms
                        download_ms += step.output_ms
                    predictions += 1
                    logits = output.ravel()[4 * HIDDEN:]
                else:
                    pair[..., :HIDDEN] = frames[:, frame:frame + 1]
                    pair[..., HIDDEN:] = state[..., :HIDDEN]
                    output, = joint.run(pair)
                    logits = output.ravel()
                decisions += 1
                if logits.size != BLANK + 6 or not np.isfinite(logits).all():
                    raise RuntimeError("Invalid XH2 joint token/duration logits")
                token = int(logits[:BLANK + 1].argmax())
                duration = int(logits[BLANK + 1:].argmax())
                if trace is not None:
                    trace.append((token, duration))
                symbols += 1
                if symbols == MAX_SYMBOLS:
                    duration += 1
                if duration:
                    symbols = 0
                frame += duration
                if token != BLANK:
                    tokens.append(token)
                    if frame < num_frames:
                        state[..., :HIDDEN] = embeddings[token]
                        if fused:
                            # Only commit recurrent state on a token. On blank
                            # the next step replays the same predictor inputs.
                            state[..., HIDDEN:5 * HIDDEN] = output[..., :4 * HIDDEN]
                        else:
                            state, = predict.run(state)
                            predictions += 1
            if stats is not None:
                # Each run() binds one host array and returns one host array.
                calls = (0 if fused else predictions) + decisions + int(encode is not None)
                if fused:
                    stats.update(upload_ms=upload_ms, dispatch_ms=dispatch_ms, download_ms=download_ms)
                stats.update(predictions=predictions, decisions=decisions, dispatches=calls,
                             uploads=calls, downloads=calls)
            return tokens

        yield transcribe


def decode(encoded: np.ndarray, folder: Path, num_frames: int = 68) -> list[int]:
    """Decode one 75-frame encoder bucket, skipping the padded suffix."""
    with open_decoder(folder) as transcribe:
        return transcribe(encoded, num_frames)
