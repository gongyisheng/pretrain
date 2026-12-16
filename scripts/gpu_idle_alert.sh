#!/bin/bash
# Monitor each GPU independently and email once per idle period.
# A GPU is idle when every sample stays at or below the threshold (~10 min).
#
# Config via env vars (defaults in parens):
#   GPU_IDLE_INDEX           monitor only this GPU index (auto-detect all)
#   GPU_IDLE_UTIL_THRESHOLD  utilization % at/below which a GPU counts as idle (5)
#   GPU_IDLE_SAMPLES         number of samples that must all be idle (60)
#   GPU_IDLE_INTERVAL        seconds between samples (10)
#   GPU_IDLE_STATE_FILE      state file base, suffixed with .<index> (/tmp/gpu_idle_alert.state)
#   GPU_IDLE_NOTIFY_BUSY     if "1", also email when a GPU returns to busy (0)
#
# Cron example for all GPUs (set GPU_IDLE_INDEX=1 before the command for GPU 1 only):
#   */15 * * * * /home/yisheng/Documents/pretrain/scripts/gpu_idle_alert.sh >> /tmp/gpu_idle_alert.log 2>&1
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"

UTIL_THRESHOLD=${GPU_IDLE_UTIL_THRESHOLD:-5}
SAMPLES=${GPU_IDLE_SAMPLES:-60}
INTERVAL=${GPU_IDLE_INTERVAL:-10}
STATE_FILE=${GPU_IDLE_STATE_FILE:-/tmp/gpu_idle_alert.state}
NOTIFY_BUSY=${GPU_IDLE_NOTIFY_BUSY:-0}

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

if ! command -v nvidia-smi >/dev/null 2>&1; then
    log "nvidia-smi not found; aborting."
    exit 1
fi

send_email() {
    # Prefer the project's uv env; fall back to plain python3.
    if command -v uv >/dev/null 2>&1; then
        (cd "$REPO_DIR" && uv run python scripts/send_email.py --subject "$1" --body "$2")
    else
        (cd "$REPO_DIR" && python3 scripts/send_email.py --subject "$1" --body "$2")
    fi
}

monitor_gpu() {
    local gpu_index=$1
    local state_file="$STATE_FILE.$gpu_index"
    local sample utilization max_util=0 prev_state=busy host details body

    if [[ ! $gpu_index =~ ^(0|[1-9][0-9]*)$ ]]; then
        log "Invalid GPU index '$gpu_index'."
        return 1
    fi

    for ((sample = 0; sample < SAMPLES; sample++)); do
        if (( sample > 0 )); then sleep "$INTERVAL"; fi
        if ! utilization=$(nvidia-smi -i "$gpu_index" --query-gpu=utilization.gpu --format=csv,noheader,nounits) ||
            [[ ! $utilization =~ ^[0-9]+$ ]]; then
            log "Failed to read GPU $gpu_index utilization: $utilization"
            return 1
        fi
        if (( utilization > max_util )); then max_util=$utilization; fi
        if (( max_util > UTIL_THRESHOLD )); then break; fi
    done

    if [[ -f $state_file ]]; then prev_state=$(<"$state_file"); fi
    if (( max_util > UTIL_THRESHOLD )); then
        log "GPU $gpu_index busy (max util ${max_util}% > threshold ${UTIL_THRESHOLD}%)."
        echo "busy" > "$state_file"
        if [[ $prev_state == idle && $NOTIFY_BUSY == 1 ]]; then
            host=$(hostname)
            printf -v body 'Host: %s\nGPU: %s\nMax GPU utilization: %s%%\nTime: %s' \
                "$host" "$gpu_index" "$max_util" "$(date)"
            send_email "[$host] GPU $gpu_index is BUSY again" "$body"
            log "GPU $gpu_index busy alert sent."
        fi
        return
    fi

    log "GPU $gpu_index idle (max util ${max_util}% over ${SAMPLES} samples, threshold ${UTIL_THRESHOLD}%)."
    if [[ $prev_state == idle ]]; then
        log "GPU $gpu_index already alerted for this idle period; skipping email."
        return
    fi

    host=$(hostname)
    details=$(nvidia-smi -i "$gpu_index" --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader)
    printf -v body 'Host: %s\nMax GPU utilization: %s%%\nThreshold: %s%%\nSamples: %s @ %ss\nTime: %s\n\n%s' \
        "$host" "$max_util" "$UTIL_THRESHOLD" "$SAMPLES" "$INTERVAL" "$(date)" "$details"
    send_email "[$host] GPU $gpu_index is IDLE" "$body"
    echo "idle" > "$state_file"
    log "GPU $gpu_index idle alert sent."
}

if [[ -n ${GPU_IDLE_INDEX:-} ]]; then
    monitor_gpu "$GPU_IDLE_INDEX"
    exit
fi

# Sample all GPUs concurrently so the idle window stays the same length.
gpu_indices=$(nvidia-smi --query-gpu=index --format=csv,noheader,nounits)
pids=()
while read -r gpu_index; do
    monitor_gpu "$gpu_index" &
    pids+=("$!")
done <<< "$gpu_indices"

status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
exit "$status"
