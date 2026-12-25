#!/usr/bin/env bash
# Rule #0 Safety Wrapper: refuses ephemeral container disk, verifies persistent mount,
# and automatically stops the RunPod pod on exit so idle GPU burn / lost checkpoints cannot happen.
set -euo pipefail

MOUNT_DIR="${1:-/workspace}"
shift || true

FS_TYPE=$(df -T "$MOUNT_DIR" | awk 'NR==2 {print $2}')
if [[ "$FS_TYPE" == "overlay" || "$FS_TYPE" == "tmpfs" ]]; then
  echo "[FATAL][RULE-0] $MOUNT_DIR is on ephemeral '$FS_TYPE' container disk! Refusing to train without a persistent Network Volume." >&2
  exit 99
fi
echo "[RULE-0 OK] $MOUNT_DIR is backed by persistent filesystem '$FS_TYPE'."

stop_pod_on_exit() {
  local rc=$?
  echo "[RULE-0 EXIT] Training/eval exited with code $rc. Syncing filesystem..."
  sync
  if [[ -n "${RUNPOD_POD_ID:-}" && -n "${RUNPOD_API_KEY:-}" && "${AUTO_STOP_POD:-1}" == "1" ]]; then
    echo "[RULE-0 AUTO-STOP] Stopping pod $RUNPOD_POD_ID to prevent idle GPU billing..."
    curl -sS -X POST "https://api.runpod.io/v2/pods/${RUNPOD_POD_ID}/stop" \
      -H "Authorization: Bearer ${RUNPOD_API_KEY}" \
      -H "Content-Type: application/json" || true
  fi
  exit $rc
}
trap stop_pod_on_exit EXIT

"$@"
