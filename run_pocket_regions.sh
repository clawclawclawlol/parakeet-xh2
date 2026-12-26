#!/usr/bin/env bash
# Build, benchmark and replay against a prepared Pocket working directory.
set -euo pipefail
cd -- "$(dirname -- "$0")"
target=${XH2_HOST:-tiiny@tiinyhost.local}
port=${XH2_PORT:-3588}
remote=${XH2_WORKDIR:-$(cat .cache/xh2-remote-path)}
if [[ ! $remote =~ ^/[a-zA-Z0-9._/-]+$ || $remote == / || $remote == *..* ]]; then
    echo "Expected a prepared absolute Pocket project path" >&2
    exit 1
fi
ssh_args=(-o BatchMode=yes -p "$port")
if [[ -n ${XH2_SOCKET:-} ]]; then
    ssh_args+=(-F /dev/null -S "$XH2_SOCKET")
fi
pocket() {
    ssh "${ssh_args[@]}" "$target" "cd '$remote' && $1"
}
pocket 'test -x venv/bin/python && test -f parakeet-tdt-0.6b-v3.nemo && test -f upstream/samples/hello.wav'
if [[ ${1:-} != --reuse-build ]]; then
    PYTHONPATH="$PWD/upstream:$PWD/upstream/.venv/lib/python3.12/site-packages" \
        DEV=CPU:LLVM CACHEDB="$PWD/.cache/tinygrad.db" .cache/xh2-compiler/bin/python build_regions.py
fi
tar -cf - capture_parakeet.py run_tinygrad.py benchmark_regions.py xh2_backend/*.py \
    -C .cache regions | pocket 'tar -xf -'
pocket 'sh -s' <<'POCKET'
set -eu
export PATH="$PWD/toolchain/usr/bin:$PATH"
export LD_LIBRARY_PATH="$PWD/toolchain/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CACHEDB="$PWD/tinygrad.db" JITBEAM=0
checkpoint=parakeet-tdt-0.6b-v3.nemo
DEV=CPU:CLANG PARAKEET_SYMBOLIC=0 PARAKEET_DECODER_DTYPE=float32 \
    venv/bin/python capture_parakeet.py "$checkpoint"
DEV=XH2 OPENBLAS_NUM_THREADS=1 venv/bin/python benchmark_regions.py
venv/bin/python run_tinygrad.py --device CPU:CLANG --checkpoint "$checkpoint" \
    --xh2-regions regions --warmup 2 --runs 3 > pocket-qkv-v3.json
POCKET
mkdir -p results
pocket 'cat regions/region-results.json' > .cache/new-region-results.json
pocket 'cat pocket-qkv-v3.json' > .cache/new-transcription.json
upstream/.venv/bin/python - <<'PY'
import json
from pathlib import Path
timings = json.loads(Path(".cache/new-region-results.json").read_text())
run = json.loads(Path(".cache/new-transcription.json").read_text())
baseline = json.loads(Path("results/pocket-cpu-v3.json").read_text())
if run["transcripts"] != baseline["transcripts"] or not timings["chain"]["verified"]:
    raise SystemExit("Failed transcript or device chain validation")
if not (timings.get("attention_inputs") or {}).get("verified"):
    raise SystemExit("Missing verification of the linked residual and QKV outputs")
selected = {name: timings["fastest_resident"][name] for name in ("residual", "qkv")}
if run["xh2_regions"] != selected:
    raise SystemExit("Transcription used different programs from the verified chain")
clips = len(run["warmup_ms"]) + len(run["measured_ms"])
counts = (run["xh2_dispatches"], run["xh2_uploads"], run["xh2_downloads"])
if counts != (2 * clips, clips, 2 * clips):
    raise SystemExit(f"Unexpected XH2 dispatch, upload and download counts {counts}")
print("Verified all transcripts and the device chain. Warm median ms", run["median_ms"])
PY
mv .cache/new-region-results.json results/xh2-regions.json
mv .cache/new-transcription.json results/pocket-qkv-v3.json
