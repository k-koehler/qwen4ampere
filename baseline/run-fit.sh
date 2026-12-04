#!/usr/bin/env bash
set -euo pipefail

if (( $# != 5 )); then
    printf 'Usage: %s SERVER MODEL ENGRAM PROJECTOR OUTPUT_DIR\n' "$0" >&2
    exit 2
fi

server=$1
model=$2
engram=$3
projector=$4
output=$5
port=${FIT_PORT:-18086}
batch=${FIT_BATCH:-512}
ubatch=${FIT_UBATCH:-512}
workload=${FIT_WORKLOAD:-prose}
prompt_tokens=${FIT_PROMPT_TOKENS:-200000}
output_tokens=${FIT_OUTPUT_TOKENS:-512}
mtp_depth=${FIT_MTP_DEPTH:-0}
lookup_draft=${FIT_LOOKUP_DRAFT:-}

case "$mtp_depth" in
    0) spec_args=(--spec-type none) ;;
    1|2)
        spec_args=(--spec-type draft-mtp --spec-draft-n-max "$mtp_depth"
            --spec-draft-type-k q8_0 --spec-draft-type-v q8_0)
        if [[ -n ${FIT_MTP_UBATCH:-} ]]; then
            spec_args+=(--spec-draft-n-ubatch "$FIT_MTP_UBATCH")
        fi
        if [[ ${FIT_MTP_FORCE_REJECT:-0} == 1 ]]; then
            spec_args+=(--spec-synth-len 1)
        fi
        ;;
    *)
        printf 'FIT_MTP_DEPTH must be 0, 1, or 2\n' >&2
        exit 2
        ;;
esac
if [[ -n $lookup_draft ]]; then
    if [[ $mtp_depth != 0 ]]; then
        printf 'FIT_LOOKUP_DRAFT and FIT_MTP_DEPTH cannot be combined\n' >&2
        exit 2
    fi
    spec_args=(--spec-type ngram-simple --spec-ngram-simple-size-n 3
        --spec-ngram-simple-size-m "$lookup_draft" --spec-ngram-simple-min-hits 1)
fi

test -x "$server"
for file in "$model" "$engram" "$projector"; do
    test -r "$file"
done
if [[ -n $(ss -H -ltn "sport = :$port") ]]; then
    printf 'Local port %s is already in use\n' "$port" >&2
    exit 1
fi

mkdir -p -- "$(dirname -- "$output")"
mkdir -- "$output"
args=(
    "$server" --host 127.0.0.1 --port "$port"
    -m "$model" --ple "$engram" --mmproj "$projector" --no-mmproj-offload
    -c 204800 -np 1 -b "$batch" -ub "$ubatch" -ngl all --fit off
    -fa on -ctk q8_0 -ctv q8_0 "${spec_args[@]}" --no-repack
    --load-mode mmap --lazy-mode on -ot '^per_layer_token_embd\.weight$=CPU'
    --no-context-shift --no-cache-prompt --no-warmup --verbose
)
if [[ -n ${FIT_PARITY_FIXTURE:-} ]]; then
    export LLAMA_MEDIA_MARKER='<__media__>'
    args+=(--slot-save-path "$output")
fi
{
    date -u --iso-8601=seconds
    if [[ -n ${FIT_PARITY_FIXTURE:-} ]]; then
        printf 'LLAMA_MEDIA_MARKER=%q\n' "$LLAMA_MEDIA_MARKER"
    fi
    printf '%q ' "${args[@]}"
    printf '\n'
    "$server" --version
    nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,memory.free --format=csv
    free -h
    cat /proc/swaps
    df -hT "$model" "$engram" "$projector"
} >"$output/environment.log" 2>&1

gpu_pid=
server_pid=
host_pid=
cleanup() {
    for pid in "$host_pid" "$server_pid" "$gpu_pid"; do
        if [[ -n $pid ]]; then
            kill "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

TZ=UTC nvidia-smi --query-gpu=timestamp,memory.used,memory.free,utilization.gpu \
    --format=csv,nounits -lms 200 >"$output/gpu.csv" 2>"$output/gpu.log" &
gpu_pid=$!
"${args[@]}" >"$output/server.log" 2>&1 &
server_pid=$!
(
    while [[ -r /proc/$server_pid/status ]]; do
        date -u --iso-8601=ns
        awk '/^(VmHWM|VmRSS|VmSwap):/' "/proc/$server_pid/status"
        awk '/^(MemAvailable|SwapFree):/' /proc/meminfo
        awk '/^(pswpin|pswpout) /' /proc/vmstat
        sleep 1
    done
) >"$output/host-memory.log" &
host_pid=$!

base_url="http://127.0.0.1:$port"
deadline=$((SECONDS + 600))
until curl -fsS --max-time 2 "$base_url/health" >/dev/null 2>&1; do
    if ! kill -0 "$server_pid" 2>/dev/null; then
        tail -n 30 "$output/server.log" >&2
        exit 1
    fi
    if (( SECONDS >= deadline )); then
        printf 'Server failed to become ready within 10 minutes\n' >&2
        exit 1
    fi
    sleep 1
done

python3 "$(dirname -- "${BASH_SOURCE[0]}")/completion.py" \
    --url "$base_url" --workload "$workload" --prompt-tokens "$prompt_tokens" \
    --output-tokens "$output_tokens" --batch "$batch" --output "$output/completion.json"
PYTHONDONTWRITEBYTECODE=1 python3 "$(dirname -- "${BASH_SOURCE[0]}")/vision.py" \
    --url "$base_url" --output "$output/vision.json"
if [[ -n ${FIT_PARITY_FIXTURE:-} ]]; then
    PYTHONDONTWRITEBYTECODE=1 python3 "$(dirname -- "${BASH_SOURCE[0]}")/parity.py" capture \
        --url "$base_url" --fixture "$FIT_PARITY_FIXTURE" --output "$output/parity.json" \
        --positions 64 512 199488 200000 --checkpoint --image
fi
if [[ -n ${FIT_DECODE_PARITY_FIXTURE:-} ]]; then
    PYTHONDONTWRITEBYTECODE=1 python3 "$(dirname -- "${BASH_SOURCE[0]}")/parity.py" capture-decode \
        --url "$base_url" --fixture "$FIT_DECODE_PARITY_FIXTURE" --output "$output/decode-parity.json" \
        --tokens "${FIT_DECODE_PARITY_TOKENS:-12}"
fi
