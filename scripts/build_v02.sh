#!/usr/bin/env bash
set -euo pipefail

# Centralized offline build & ELF/ISA verification helper for Photon v0.2 targets.
# Zero .git dependency (compatible with git archive exports). Writes only to --out-dir.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

OUT_DIR=""
TARGETS=""

usage() {
    cat <<'EOF'
Usage: ./scripts/build_v02.sh --out-dir <dir> --targets <csv>

Supported targets:
  synth     Compile synth_blocks.o (no -m flags), test_fp16_f16c_check.o (-mf16c),
            verify 0 .init_array and nm COMDAT isolation, and link test_synth_blocks.
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --out-dir)
            if [ "$#" -lt 2 ]; then
                echo "Error: --out-dir requires a directory argument" >&2
                exit 2
            fi
            OUT_DIR="$2"
            shift 2
            ;;
        --targets)
            if [ "$#" -lt 2 ]; then
                echo "Error: --targets requires a comma-separated list" >&2
                exit 2
            fi
            TARGETS="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [ -z "$OUT_DIR" ] || [ -z "$TARGETS" ]; then
    echo "Error: both --out-dir and --targets are required" >&2
    usage >&2
    exit 2
fi

mkdir -p "$OUT_DIR"

# Bounded parallel job count: min(4, nproc) unless PHOTON_BUILD_JOBS is set.
default_jobs=4
if command -v nproc >/dev/null 2>&1; then
    ncpu="$(nproc)"
    if [ "$ncpu" -lt "$default_jobs" ]; then
        default_jobs="$ncpu"
    fi
fi
BUILD_JOBS="${PHOTON_BUILD_JOBS:-$default_jobs}"
if ! printf '%s\n' "$BUILD_JOBS" | grep -Eq '^[1-9][0-9]*$'; then
    echo "Error: PHOTON_BUILD_JOBS must be a positive integer (got '$BUILD_JOBS')" >&2
    exit 2
fi

WANT_SYNTH=0
IFS=',' read -r -a TARGET_ARR <<< "$TARGETS"
for t in "${TARGET_ARR[@]}"; do
    case "$t" in
        synth) WANT_SYNTH=1 ;;
        *)
            echo "Error: unsupported target '$t'" >&2
            exit 2
            ;;
    esac
done

# Parallel job pool that captures every PID exit status and fails closed on any non-zero rc.
PIDS=()
run_job() {
    while [ "${#PIDS[@]}" -ge "$BUILD_JOBS" ]; do
        wait_all_jobs
    done
    "$@" &
    PIDS+=("$!")
}

wait_all_jobs() {
    local rc=0
    for pid in "${PIDS[@]}"; do
        if ! wait "$pid"; then
            rc=1
        fi
    done
    PIDS=()
    if [ "$rc" -ne 0 ]; then
        echo "FAIL: parallel build step failed" >&2
        exit 1
    fi
}

check_no_init_array() {
    local obj="$1"
    local label="$2"
    local sec_file="${obj}.sections"
    readelf -S -W "$obj" > "$sec_file"
    if grep -qi 'init_array' "$sec_file"; then
        echo "FAIL: unexpected .init_array section in ${label}" >&2
        exit 1
    fi
}

check_no_weak_code_symbols() {
    local obj="$1"
    local label="$2"
    local strict_all_weak="${3:-0}"
    python3 - "$obj" "$label" "$strict_all_weak" <<'PY'
import subprocess
import sys

obj, label, strict_flag = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
out = subprocess.check_output(["nm", "-C", "--defined-only", obj], text=True)
bad = []
for line in out.splitlines():
    parts = line.split(None, 2)
    if len(parts) < 3:
        continue
    _addr, sym_type, sym_name = parts
    if sym_type in ("W", "w", "u"):
        bad.append(f"{sym_type} {sym_name}")
    elif sym_type in ("V", "v"):
        if strict_flag or sym_name != "DW.ref.__gxx_personality_v0":
            bad.append(f"{sym_type} {sym_name}")
if bad:
    print(f"FAIL: unexpected weak/COMDAT symbol(s) in {label}: " + "; ".join(bad), file=sys.stderr)
    sys.exit(1)
PY
}

COMMON_CXX_FLAGS=(-std=c++20 -Wall -Wextra -Werror -ffp-contract=off)

if [ "$WANT_SYNTH" -eq 1 ]; then
    SYNTH_OBJ="$OUT_DIR/synth_blocks.o"
    F16C_OBJ="$OUT_DIR/test_fp16_f16c_check.o"
    SYNTH_TEST_OBJ="$OUT_DIR/test_synth_blocks.o"
    SYNTH_BIN="$OUT_DIR/test_synth_blocks"

    # Compile synth_blocks.cpp with NO -m ISA flags (deterministic across x86-64 hosts).
    run_job g++ "${COMMON_CXX_FLAGS[@]}" -O2 -I"$REPO_ROOT" \
        -c "$REPO_ROOT/src/quant/synth_blocks.cpp" -o "$SYNTH_OBJ"

    # Compile isolated -mf16c TU (AVX-enabled by -mf16c; checked for 0 .init_array & 0 weak symbols).
    run_job g++ "${COMMON_CXX_FLAGS[@]}" -O2 -mf16c -I"$REPO_ROOT" \
        -c "$REPO_ROOT/tests/test_fp16_f16c_check.cpp" -o "$F16C_OBJ"

    run_job g++ "${COMMON_CXX_FLAGS[@]}" -O2 -I"$REPO_ROOT" \
        -c "$REPO_ROOT/tests/test_synth_blocks.cpp" -o "$SYNTH_TEST_OBJ"

    wait_all_jobs

    check_no_init_array "$SYNTH_OBJ" "synth_blocks.o"
    check_no_init_array "$F16C_OBJ" "test_fp16_f16c_check.o"
    check_no_init_array "$SYNTH_TEST_OBJ" "test_synth_blocks.o"
    check_no_weak_code_symbols "$SYNTH_OBJ" "synth_blocks.o" 0
    check_no_weak_code_symbols "$F16C_OBJ" "test_fp16_f16c_check.o" 0

    g++ "${COMMON_CXX_FLAGS[@]}" -O2 "$SYNTH_TEST_OBJ" "$SYNTH_OBJ" "$F16C_OBJ" -o "$SYNTH_BIN"
    echo "PASS: build_v02.sh [synth] (-Werror, 0 .init_array, 0 weak code symbols)"
fi
