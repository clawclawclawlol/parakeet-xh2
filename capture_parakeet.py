"""Capture reference activations for XH2 tuning from the pinned Parakeet model."""
import argparse
from pathlib import Path
import sys

import numpy as np
from tinygrad import Tensor, dtypes

sys.path.insert(0, str(Path(__file__).resolve().parent / "upstream"))
from parakeet_tinygrad.model import ParakeetTDT, bucket_frames
from scripts.transcribe import load_wav


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--audio", default="upstream/samples/hello.wav")
    parser.add_argument("--output", type=Path, default=Path("reference.npz"))
    args = parser.parse_args()
    model, _ = ParakeetTDT.from_pretrained(path=args.checkpoint, dtype=dtypes.float)
    audio = load_wav(args.audio)
    hop = model.cfg.hop_length
    padded = np.zeros(bucket_frames(len(audio) // hop) * hop + hop - 1, dtype=np.float32)
    padded[:len(audio)] = audio
    mel = model.preprocessor["featurizer"](Tensor(padded), len(audio))
    hidden = model.encoder.pre_encode(mel).realize()
    layer = model.encoder.layers[0]
    ffn_input = layer.norm_feed_forward1(hidden).realize()
    ffn_output = layer.feed_forward1(ffn_input).realize()
    query_input = layer.norm_self_att(hidden + 0.5 * ffn_output).realize()
    query_output = layer.self_attn.linear_q(query_input).realize()
    qkv_output = np.concatenate([query_output.numpy(), layer.self_attn.linear_k(query_input).numpy(),
                                 layer.self_attn.linear_v(query_input).numpy()], axis=-1)
    np.savez(args.output, qkv_output=qkv_output, query_input=query_input.numpy(), query_output=query_output.numpy(),
             ffn_input=ffn_input.numpy(), ffn_output=ffn_output.numpy(), hidden=hidden.numpy())
    print("Captured FP32 layer-0 references", tuple(hidden.shape))


if __name__ == "__main__":
    main()
