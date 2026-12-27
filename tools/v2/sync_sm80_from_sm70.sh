#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# 1CatRT sm_80 sync helper: audits (default) or syncs (--apply) new/updated files
# from csrc/sm70/ into csrc/sm80/, checking C ABI lockstep and Volta m8n8k4 usage.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SM70="${ROOT}/csrc/sm70"
SM80="${ROOT}/csrc/sm80"
APPLY=0

if [[ "${1:-}" == "--apply" ]]; then
  APPLY=1
elif [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "Usage: $0 [--apply]"
  echo "  Default (no args): dry-run audit of sm70 -> sm80 drift, ABI header parity, and m8n8k4 usage."
  echo "  --apply:           copy missing non-sm80-native files from csrc/sm70/ into csrc/sm80/."
  exit 0
fi

echo "== 1. C ABI Header Lockstep Check (csrc/sm70/include/onecat vs csrc/sm80/include/onecat) =="
if diff -ruN "${SM70}/include/onecat" "${SM80}/include/onecat"; then
  echo "[OK] C ABI headers are 100% identical between sm70 and sm80."
else
  echo "[WARN] C ABI header drift detected above — reconcile before bumping ONECAT_ABI_VERSION."
fi

echo ""
echo "== 2. Missing Files in csrc/sm80/ Present in csrc/sm70/ =="
MISSING=0
while IFS= read -r rel; do
  # Skip sm70-only compat stubs and CMakeLists.txt
  case "${rel}" in
    CMakeLists.txt|kernels/moe/sm80_compat_stubs.cu) continue ;;
  esac
  if [[ ! -f "${SM80}/${rel}" ]]; then
    MISSING=$((MISSING + 1))
    HAS_MMA="no"
    if grep -q "m8n8k4" "${SM70}/${rel}" 2>/dev/null; then
      HAS_MMA="YES (needs sm80_mma_compat.cuh or native m16n8k16)"
    fi
    echo "  MISSING: ${rel}   [m8n8k4=${HAS_MMA}]"
    if [[ "${APPLY}" -eq 1 ]]; then
      mkdir -p "$(dirname "${SM80}/${rel}")"
      cp "${SM70}/${rel}" "${SM80}/${rel}"
      if [[ "${HAS_MMA}" != "no" ]]; then
        echo "    -> Copied ${rel}; add '#include \"sm80_mma_compat.cuh\"' (or port to native m16n8k16)."
      else
        echo "    -> Copied ${rel} (clean sm_80 compile)."
      fi
    fi
  fi
done < <(cd "${SM70}" && find include runtime comm kernels tests -type f \( -name '*.h' -o -name '*.cuh' -o -name '*.cu' -o -name '*.cpp' \) | sort)

if [[ "${MISSING}" -eq 0 ]]; then
  echo "[OK] Zero missing sm70 source files in csrc/sm80/."
fi

echo ""
echo "== 3. SM80-Only Native Files (preserved across upstream syncs) =="
(cd "${SM80}" && find include runtime comm kernels tests -type f \( -name '*.h' -o -name '*.cuh' -o -name '*.cu' -o -name '*.cpp' \) | sort) | while IFS= read -r rel; do
  if [[ ! -f "${SM70}/${rel}" ]]; then
    echo "  SM80-NATIVE: ${rel}"
  fi
done

echo ""
echo "== 4. Volta m8n8k4 Audit in csrc/sm80/ (files still on compat vs native) =="
COMPAT_CNT=$(grep -rl "sm80_mma_compat.cuh" "${SM80}/kernels" "${SM80}/comm" 2>/dev/null | wc -l || true)
RAW_MMA=$(grep -rl "mma\.sync\.aligned\.m8n8k4" "${SM80}/kernels" "${SM80}/comm" 2>/dev/null | grep -v "sm80_mma_compat.cuh" || true)
echo "  Files using sm80_mma_compat.cuh: ${COMPAT_CNT}"
if [[ -n "${RAW_MMA}" ]]; then
  echo "[WARN] Raw Volta m8n8k4 PTX found outside sm80_mma_compat.cuh:"
  echo "${RAW_MMA}"
else
  echo "[OK] Zero raw Volta m8n8k4 PTX outside sm80_mma_compat.cuh."
fi
