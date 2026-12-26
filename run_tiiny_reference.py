#!/usr/bin/env python3
"""Measure the Pocket's installed Parakeet runtime from this computer."""

import argparse
import json
from pathlib import Path
import statistics
import time
import urllib.error
import urllib.request
import uuid
import wave


ROOT = Path(__file__).resolve().parent
MODEL = "nvidia/Parakeet-TDT-0.6B-V3"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="tiinyhost.local")
    parser.add_argument("--audio", type=Path, default=ROOT / "upstream/samples/hello.wav")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if args.warmup < 0 or args.runs < 1:
        parser.error("--warmup must be nonnegative and --runs must be positive")
    config = json.loads((Path.home() / ".local/tiiny/config.json").read_text())
    key = config["account"]["authKey"]
    with wave.open(str(args.audio)) as clip:
        duration_s = clip.getnframes() / clip.getframerate()
    boundary = uuid.uuid4().hex
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{MODEL}\r\n'
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="clip.wav"\r\n'
        'Content-Type: audio/wav\r\n\r\n'
    ).encode() + args.audio.read_bytes() + f'\r\n--{boundary}--\r\n'.encode()
    request = urllib.request.Request(
        f"http://{args.host}/v1/audio/transcriptions",
        data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    elapsed_ms = []
    transcripts = []
    for _ in range(args.warmup + args.runs):
        start = time.perf_counter()
        try:
            with opener.open(request, timeout=30) as response:
                transcripts.append(json.load(response)["text"])
        except urllib.error.HTTPError as error:
            raise SystemExit(f"Tiiny transcription API returned HTTP {error.code}") from None
        elapsed_ms.append(1000 * (time.perf_counter() - start))
    measured = elapsed_ms[args.warmup:]
    median_ms = statistics.median(measured)
    print(json.dumps({
        "backend": "TiinyOS store runtime, HTTP round trip over Wi-Fi",
        "model": MODEL,
        "audio_file": args.audio.name,
        "audio_duration_s": duration_s,
        "warmup_ms": elapsed_ms[:args.warmup],
        "measured_ms": measured,
        "median_ms": median_ms,
        "median_real_time_factor": median_ms / (1000 * duration_s),
        "transcripts": transcripts[args.warmup:],
    }, indent=2))


if __name__ == "__main__":
    main()
