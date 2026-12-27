#!/usr/bin/env bash
# Launch `r80 plan`, `r80 serve`, or `r80 bench` from a declarative profile `.conf`.
# Usage:
#   MODEL_DIR=/path/to/model ./profiles/run-profile.sh <plan|serve|bench> <profile.conf> [extra r80 args...]
set -euo pipefail

if [ $# -lt 2 ]; then
  echo "Usage: MODEL_DIR=/path/to/model $0 <plan|serve|bench> <profile.conf> [extra args...]" >&2
  exit 2
fi

ACTION="$1"
PROFILE="$2"
shift 2

case "$ACTION" in
  plan|serve|bench) ;;
  *) echo "Unsupported action '$ACTION' (expected: plan, serve, bench)" >&2; exit 2 ;;
esac

if [ ! -f "$PROFILE" ]; then
  echo "Profile not found: $PROFILE" >&2
  exit 2
fi

# Preserve caller overrides before sourcing defaults from the profile.
_OVR_MODEL_DIR="${MODEL_DIR:-}"
_OVR_PACK_DIR="${PACK_DIR:-}"
_OVR_DRAFTER_DIR="${DRAFTER_DIR:-}"
_OVR_DEVICES="${DEVICES:-}"
_OVR_HOST="${HOST:-}"
_OVR_PORT="${PORT:-}"
_OVR_PP_STAGE="${PP_STAGE:-}"
_OVR_PP_MASTER="${PP_MASTER:-}"
_OVR_HICACHE_GB="${HICACHE_GB:-}"
_OVR_MAX_CONTEXT="${MAX_CONTEXT:-}"
_OVR_R80_BIN="${R80_BIN:-}"
_OVR_R80_LIB_DIR="${R80_LIB_DIR:-}"

# shellcheck disable=SC1090
source "$PROFILE"

MODEL_DIR="${_OVR_MODEL_DIR:-${MODEL_DIR:-}}"
PACK_DIR="${_OVR_PACK_DIR:-${PACK_DIR:-}}"
DRAFTER_DIR="${_OVR_DRAFTER_DIR:-${DRAFTER_DIR:-}}"
DEVICES="${_OVR_DEVICES:-${DEVICES:-}}"
HOST="${_OVR_HOST:-${HOST:-127.0.0.1}}"
PORT="${_OVR_PORT:-${PORT:-18000}}"
PP_STAGE="${_OVR_PP_STAGE:-${PP_STAGE:-0}}"
PP_MASTER="${_OVR_PP_MASTER:-${PP_MASTER:-}}"
HICACHE_GB="${_OVR_HICACHE_GB:-${HICACHE_GB:-0}}"
MAX_CONTEXT="${_OVR_MAX_CONTEXT:-${MAX_CONTEXT:-}}"

if [ -z "$MODEL_DIR" ]; then
  echo "Error: set MODEL_DIR=/path/to/model (or edit MODEL_DIR in $PROFILE)" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BACKEND="${BACKEND:-sm80}"
R80_BIN="${_OVR_R80_BIN:-${R80_BIN:-$REPO_ROOT/crates/target/release/r80}}"
R80_LIB_DIR="${_OVR_R80_LIB_DIR:-${R80_LIB_DIR:-$REPO_ROOT/build/$BACKEND}}"

if [ ! -x "$R80_BIN" ]; then
  if command -v r80 >/dev/null 2>&1; then
    R80_BIN="$(command -v r80)"
  else
    echo "Error: r80 binary not found at $R80_BIN (build it first or set R80_BIN=...)" >&2
    exit 1
  fi
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
if [ -n "$DEVICES" ]; then
  export CUDA_VISIBLE_DEVICES="$DEVICES"
fi
if [ -d "$R80_LIB_DIR" ]; then
  export LD_LIBRARY_PATH="${R80_LIB_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
if [ -n "${CUDA_DEVICE_MAX_CONNECTIONS:-}" ]; then
  export CUDA_DEVICE_MAX_CONNECTIONS
fi
if [ -n "${ONECAT_PREFIX_SNAPSHOT_SLOTS:-}" ]; then
  export ONECAT_PREFIX_SNAPSHOT_SLOTS
fi
if [ -n "${DRAFTER_ENV_VAR:-}" ] && [ -n "$DRAFTER_DIR" ]; then
  export "${DRAFTER_ENV_VAR}=${DRAFTER_DIR}"
fi

# Per-stage overrides for heterogeneous PP=2 profiles
STAGE_TP="${TP:-}"
STAGE_UTIL="${GPU_MEMORY_UTIL:-0.90}"
STAGE_HICACHE="$HICACHE_GB"
if [ "${PP:-1}" -gt 1 ]; then
  if [ "$PP_STAGE" = "0" ]; then
    STAGE_TP="${STAGE0_TP:-$STAGE_TP}"
    STAGE_UTIL="${STAGE0_GPU_MEMORY_UTIL:-$STAGE_UTIL}"
    STAGE_HICACHE="${STAGE0_HICACHE_GB:-$STAGE_HICACHE}"
    if [ -n "${STAGE0_WORK_AHEAD:-}" ] && [ -z "${ONECAT_WORK_AHEAD:-}" ]; then
      export ONECAT_WORK_AHEAD="$STAGE0_WORK_AHEAD"
    fi
  elif [ "$PP_STAGE" = "1" ]; then
    STAGE_TP="${STAGE1_TP:-$STAGE_TP}"
    STAGE_UTIL="${STAGE1_GPU_MEMORY_UTIL:-$STAGE_UTIL}"
    STAGE_HICACHE="${STAGE1_HICACHE_GB:-$STAGE_HICACHE}"
  fi
fi

ARGS=(--model "$MODEL_DIR")
[ -n "$PACK_DIR" ] && ARGS+=(--pack-dir "$PACK_DIR")
[ -n "$STAGE_TP" ] && ARGS+=(--tp "$STAGE_TP")
[ "${PP:-1}" -gt 1 ] && ARGS+=(--pp "$PP" --pp-stage "$PP_STAGE")
[ -n "$PP_MASTER" ] && [ "$ACTION" != "plan" ] && ARGS+=(--pp-master "$PP_MASTER")
[ -n "${KV_CODEC:-}" ] && ARGS+=(--kv-codec "$KV_CODEC")
[ -n "$MAX_CONTEXT" ] && ARGS+=(--max-context "$MAX_CONTEXT")
[ -n "${MAX_CONCURRENCY:-}" ] && ARGS+=(--max-concurrency "$MAX_CONCURRENCY")
[ -n "${PREFILL_CHUNK:-}" ] && ARGS+=(--prefill-chunk "$PREFILL_CHUNK")
[ -n "$STAGE_UTIL" ] && ARGS+=(--gpu-memory-util "$STAGE_UTIL")
[ -n "$STAGE_HICACHE" ] && [ "$STAGE_HICACHE" != "0" ] && ARGS+=(--hicache-gb "$STAGE_HICACHE")
[ -n "${MTP_STEPS:-}" ] && ARGS+=(--mtp-steps "$MTP_STEPS")
if [ -n "$DRAFTER_DIR" ] && [ -z "${DRAFTER_ENV_VAR:-}" ]; then
  case "${DRAFTER_KIND:-dflash2}" in
    dflash2) ARGS+=(--dflash2-dir "$DRAFTER_DIR") ;;
    dspark)  ARGS+=(--dspark-dir "$DRAFTER_DIR") ;;
  esac
fi
[ "${NO_STRICT:-0}" = "1" ] && ARGS+=(--no-strict)

if [ "$ACTION" = "serve" ]; then
  [ -n "${SERVED_NAME:-}" ] && ARGS+=(--served-name "$SERVED_NAME")
  ARGS+=(--host "$HOST" --port "$PORT")
  [ -n "${REQUEST_TIMEOUT_S:-}" ] && ARGS+=(--request-timeout-s "$REQUEST_TIMEOUT_S")
fi

echo "+ $R80_BIN $ACTION ${ARGS[*]} $*" >&2
exec "$R80_BIN" "$ACTION" "${ARGS[@]}" "$@"
