#!/usr/bin/env bash
# Build the fixed speech bucket, deploy to the prepared Pocket, then run PCM to text.
set -euo pipefail
cd -- "$(dirname -- "$0")"
mode=${1:---reuse-device}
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
runner=venv/bin/python
if [[ -n ${XH2_CPU_LIST:-} ]]; then
    [[ "$XH2_CPU_LIST" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "Expected comma-separated CPU numbers" >&2; exit 1; }
    runner="taskset -c $XH2_CPU_LIST $runner"
fi
pocket 'test -x venv/bin/python && test -f parakeet-tdt-0.6b-v3.nemo && test -f upstream/samples/hello.wav'
if [[ $mode == --verify-replay ]]; then
    tar -cf - check_loop.py compare_replay.py run_full.py xh2_backend/{device,runtime,features,decoder}.py | pocket 'tar -xf -'
    pocket "PYTHONPATH=upstream:. OPENBLAS_NUM_THREADS=1 DEV=XH2 CACHEDB='$remote/tinygrad.db' $runner -u check_loop.py --extended"
    pocket "PYTHONPATH=upstream:. OPENBLAS_NUM_THREADS=1 DEV=XH2 CACHEDB='$remote/tinygrad.db' $runner -u compare_replay.py" > .cache/replay-paired.json
    upstream/.venv/bin/python - <<'CHECK'
import json
from pathlib import Path
path = Path(".cache/replay-paired.json")
data = json.loads(path.read_text())
baseline = json.loads(Path("results/pocket-cpu-v3.json").read_text())
if data["transcript"] != baseline["transcripts"][0]:
    raise SystemExit("Replay differs from CPU reference")
print(json.dumps(data["summary"], indent=2))
path.replace("results/pocket-replay-latest.json")
CHECK
    exit 0
fi
if [[ $mode == --compare || $mode == --compare-xh2 ]]; then
    rounds=${XH2_RUNS:-30}
    [[ "$rounds" =~ ^[1-9][0-9]*$ ]] && (( rounds % 6 == 0 )) || {
        echo "For --compare use a positive multiple of six runs" >&2
        exit 1
    }
    tar -cf - compare_local.py run_full.py xh2_backend/{device,runtime,features,decoder}.py | pocket 'tar -xf -'
    if [[ $mode == --compare-xh2 ]]; then
        pocket "PYTHONPATH=upstream:. OPENBLAS_NUM_THREADS=1 DEV=XH2 CACHEDB='$remote/tinygrad.db' $runner -u compare_local.py --xh2-only --rounds $rounds" > .cache/comparison.json
    else
        # Studio must have Parakeet loaded. Supply auth through SSH stdin only.
        upstream/.venv/bin/python -c 'from pathlib import Path; import json; print(json.loads((Path.home()/".local/tiiny/config.json").read_text())["account"]["authKey"])' |
            pocket "PYTHONPATH=upstream:. OPENBLAS_NUM_THREADS=1 DEV=XH2 CACHEDB='$remote/tinygrad.db' $runner -u compare_local.py --rounds $rounds" > .cache/comparison.json
    fi
    upstream/.venv/bin/python - <<'CHECK'
import json
from pathlib import Path
path = Path(".cache/comparison.json")
data = json.loads(path.read_text())
baseline = json.loads(Path("results/pocket-cpu-v3.json").read_text())
if data["transcript"] != baseline["transcripts"][0]:
    raise SystemExit("Local API transcript differs from CPU reference")
print(json.dumps(data["summary"], indent=2))
path.replace("results/pocket-local-latest.json")
CHECK
    exit 0
fi
if [[ $mode == --build ]]; then
    export PYTHONPATH="$PWD/upstream:$PWD/upstream/.venv/lib/python3.12/site-packages"
    export DEV=CPU:LLVM CACHEDB="$PWD/.cache/tinygrad.db" OPENBLAS_NUM_THREADS=1
    export XDG_CACHE_HOME="$PWD/.cache/xh2-toolchain-cache"
    compiler=.cache/xh2-compiler/bin/python
    "$compiler" -m xh2_backend.features
    "$compiler" build_subsample.py
    "$compiler" -m xh2_backend.build_decoder
    "$compiler" -m xh2_backend.build_loop
    new=$(mktemp -d .cache/encoder-export.XXXXXXXX)
    "$compiler" build_encoder.py --output "$new/encoder"
    if [[ -d .cache/full/encoder ]]; then
        mv .cache/full/encoder "$new/previous"
    fi
    mv "$new/encoder" .cache/full/
elif [[ $mode == --loop-only ]]; then
    tar -cf - check_loop.py run_full.py xh2_backend/{device,runtime,features,decoder}.py \
        -C .cache full/decoder-loop.{hmm,ports.json} full/features.{hmm,ports.json,npz} | pocket 'tar -xf -'
    pocket "PYTHONPATH=upstream:. OPENBLAS_NUM_THREADS=1 DEV=XH2 CACHEDB='$remote/tinygrad.db' $runner -u check_loop.py"
elif [[ $mode != --reuse-build && $mode != --reuse-device ]]; then
    echo "Choose --compare, --compare-xh2, --verify-replay, --loop-only, --build, --reuse-build or --reuse-device" >&2
    exit 1
fi
if [[ $mode != --loop-only ]]; then
    tar -cf - run_full.py xh2_backend/{device,runtime,features,decoder}.py | pocket 'tar -xf -'
fi
if [[ $mode == --build || $mode == --reuse-build ]]; then
    (
        cd .cache
        tar -cf - full/{features,subsample,decoder-encode,decoder-predict,decoder-joint,decoder-step,decoder-loop}.{hmm,ports.json} \
            full/features.npz full/decoder-embedding.npy full/encoder
    ) | pocket 'tar -xf -'
fi
runs=${XH2_RUNS:-5}
[[ "$runs" =~ ^[1-9][0-9]*$ ]]
pocket "PYTHONPATH=upstream:. OPENBLAS_NUM_THREADS=1 DEV=XH2 CACHEDB='$remote/tinygrad.db' $runner -u run_full.py --runs $runs --check-alternate" > .cache/full-result.json
upstream/.venv/bin/python - <<'PY'
import json
from pathlib import Path
result = json.loads(Path(".cache/full-result.json").read_text())
baseline = json.loads(Path("results/pocket-cpu-v3.json").read_text())
if any(row["transcript"] != baseline["transcripts"][0] for row in result["runs"]):
    raise SystemExit("Transcript differs from the CPU baseline. See .cache/full-result.json")
print(f"Verified the CPU transcript. Median {result['median_ms']:.2f} ms, RTF {result['median_rtf']:.3f}.")
PY
mv .cache/full-result.json results/pocket-full-latest.json
