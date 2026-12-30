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
  zen5      Assemble zen5_glm_iq_asm.S, syntax-check zen5_glm_iq.hpp, and compile
            zen5_glm_iq.cpp via committed tests/shim/ (-Werror, 0 .init_array, ISA guards).
  isa       Compile COMDAT-isolated isa_dot_{scalar,avx2,avx512}.cpp, verify nm zero
            weak-code symbols and .o + linked-binary objdump ISA isolation, and link
            test_isa_parity against unmodified zen5_glm_iq.{cpp,S} (implies synth,zen5).
  roofline  Compile moe_roofline_bench.cpp (-Werror, 0 .init_array) and link against
            synth_blocks + isa_dot_{scalar,avx2,avx512} (-lpthread).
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
WANT_ZEN5=0
WANT_ISA=0
WANT_ROOFLINE=0
NEED_SYNTH_OBJ=0
NEED_ISA_OBJS=0
IFS=',' read -r -a TARGET_ARR <<< "$TARGETS"
for t in "${TARGET_ARR[@]}"; do
    case "$t" in
        synth)    WANT_SYNTH=1; NEED_SYNTH_OBJ=1 ;;
        zen5)     WANT_ZEN5=1 ;;
        isa)      WANT_ISA=1; WANT_SYNTH=1; WANT_ZEN5=1; NEED_SYNTH_OBJ=1; NEED_ISA_OBJS=1 ;;
        roofline) WANT_ROOFLINE=1; NEED_SYNTH_OBJ=1; NEED_ISA_OBJS=1 ;;
        *)
            echo "Error: unsupported target '$t'" >&2
            exit 2
            ;;
    esac
done

# Parallel job pool capturing every PID exit status and failing closed on any non-zero rc.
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

check_isa_objects_no_overlap() {
    python3 - "$@" <<'PY'
import subprocess
import sys

seen = {}
for obj in sys.argv[1:]:
    out = subprocess.check_output(["nm", "-C", "--defined-only", obj], text=True)
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        _addr, sym_type, sym_name = parts
        if sym_type.islower():
            continue  # internal/local linkage symbol
        if sym_name == "DW.ref.__gxx_personality_v0":
            continue
        if sym_name in seen:
            print(f"FAIL: overlapping global symbol '{sym_name}' across {seen[sym_name]} and {obj}", file=sys.stderr)
            sys.exit(1)
        seen[sym_name] = obj
PY
}

check_isa_disasm() {
    local scalar_obj="$1"
    local avx2_obj="$2"
    local avx512_obj="$3"
    local linked_bin="$4"
    python3 - "$scalar_obj" "$avx2_obj" "$avx512_obj" "$linked_bin" <<'PY'
import re
import subprocess
import sys

scalar_obj, avx2_obj, avx512_obj, linked_bin = sys.argv[1:5]

def parse_disasm(path: str) -> dict[str, list[str]]:
    out = subprocess.check_output(
        ["objdump", "-d", "-C", "-M", "intel", "--no-show-raw-insn", path],
        text=True,
    )
    funcs: dict[str, list[str]] = {}
    cur = None
    hdr_re = re.compile(r"^[0-9a-fA-F]+\s+<(.+)>:\s*$")
    for line in out.splitlines():
        m = hdr_re.match(line)
        if m:
            cur = m.group(1)
            funcs[cur] = []
            continue
        if cur is not None and "\t" in line:
            insn = line.split("\t", 1)[1].strip()
            if insn:
                funcs[cur].append(insn)
    return funcs

call_re = re.compile(r"^(?:call|jmp|j[a-z]+)\s+[0-9a-fA-F]+\s+<([^>]+)>")
ymm_zmm_re = re.compile(r"\b[yz]mm\d+\b", re.IGNORECASE)
zmm_re = re.compile(r"\bzmm\d+\b", re.IGNORECASE)
vex_evex_mnem_re = re.compile(r"^(?:v[a-z0-9]+|k[a-z0-9]+)\b", re.IGNORECASE)
evex_re = re.compile(r"\bzmm\d+\b|\{k[0-7]\}|\{z\}|\{1to|\bkmov|\bvpdpwssd\b|\bvpermi2b\b|\bvpermt2b\b|\bvpblendmb\b", re.IGNORECASE)
fma_re = re.compile(r"\bvfmadd(?:132|213|231)(?:ps|ss)\b", re.IGNORECASE)

def collect_reachable(funcs: dict[str, list[str]], roots: list[str]) -> dict[str, list[str]]:
    visited: dict[str, list[str]] = {}
    stack = list(roots)
    while stack:
        name = stack.pop()
        if name in visited or name not in funcs:
            continue
        insns = funcs[name]
        visited[name] = insns
        for insn in insns:
            m = call_re.match(insn)
            if m:
                target = m.group(1).split("+", 1)[0]
                if "@plt" in target:
                    continue
                if target in funcs and target not in visited:
                    stack.append(target)
    return visited

def verify_scalar(label: str, selected: dict[str, list[str]]) -> None:
    if not selected:
        print(f"FAIL: no scalar functions found in {label}", file=sys.stderr)
        sys.exit(1)
    for fn, insns in selected.items():
        for insn in insns:
            if ymm_zmm_re.search(insn) or vex_evex_mnem_re.match(insn):
                print(f"FAIL: vector/VEX/EVEX instruction in scalar {label}::{fn}: {insn}", file=sys.stderr)
                sys.exit(1)

def verify_avx2(label: str, selected: dict[str, list[str]]) -> None:
    if not selected:
        print(f"FAIL: no AVX2 functions found in {label}", file=sys.stderr)
        sys.exit(1)
    joined = "\n".join(i for insns in selected.values() for i in insns)
    for fn, insns in selected.items():
        for insn in insns:
            if zmm_re.search(insn) or evex_re.search(insn):
                print(f"FAIL: zmm/EVEX instruction in AVX2 {label}::{fn}: {insn}", file=sys.stderr)
                sys.exit(1)
    for req_name, pat in (
        ("vpmaddubsw", re.compile(r"\bvpmaddubsw\b", re.IGNORECASE)),
        ("vpmaddwd", re.compile(r"\bvpmaddwd\b", re.IGNORECASE)),
        ("vfmadd(132|213|231)(ps|ss)", fma_re),
    ):
        if not pat.search(joined):
            print(f"FAIL: missing expected AVX2/FMA instruction '{req_name}' in {label}", file=sys.stderr)
            sys.exit(1)

def verify_avx512(label: str, selected: dict[str, list[str]]) -> None:
    if not selected:
        print(f"FAIL: no AVX-512 functions found in {label}", file=sys.stderr)
        sys.exit(1)
    joined = "\n".join(i for insns in selected.values() for i in insns)
    if not re.search(r"\bvpdpwssd\b", joined, re.IGNORECASE):
        print(f"FAIL: missing expected AVX-512 VNNI instruction 'vpdpwssd' in {label}", file=sys.stderr)
        sys.exit(1)

# 1. Object-level disassembly checks
verify_scalar("isa_dot_scalar.o", parse_disasm(scalar_obj))
verify_avx2("isa_dot_avx2.o", parse_disasm(avx2_obj))
verify_avx512("isa_dot_avx512.o", parse_disasm(avx512_obj))

# 2. Linked-binary disassembly checks (catches COMDAT leaks after linking)
bin_funcs = parse_disasm(linked_bin)
scalar_roots = [k for k in bin_funcs if k.startswith("photon::kernels::") and "_scalar(" in k]
avx2_roots = [k for k in bin_funcs if k.startswith("photon::kernels::") and "_avx2(" in k]
avx512_roots = [k for k in bin_funcs if k.startswith("photon::kernels::") and "_avx512(" in k]

if len(scalar_roots) < 5 or len(avx2_roots) < 5 or len(avx512_roots) < 5:
    print(
        f"FAIL: expected >=5 exported symbols per ISA in {linked_bin} "
        f"(got scalar={len(scalar_roots)} avx2={len(avx2_roots)} avx512={len(avx512_roots)})",
        file=sys.stderr,
    )
    sys.exit(1)

verify_scalar("test_isa_parity(scalar)", collect_reachable(bin_funcs, scalar_roots))
verify_avx2("test_isa_parity(avx2)", collect_reachable(bin_funcs, avx2_roots))
verify_avx512("test_isa_parity(avx512)", collect_reachable(bin_funcs, avx512_roots))
PY
}

COMMON_CXX_FLAGS=(-std=c++20 -Wall -Wextra -Werror -ffp-contract=off)
SCALAR_ISA_FLAGS=(-O2 -mno-avx -mno-avx2 -mno-avx512f)
AVX2_ISA_FLAGS=(-O3 -mavx2 -mfma -mf16c -mno-avx512f)
AVX512_ISA_FLAGS=(-O3 -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mavx512vbmi -mbmi2 -mf16c -mfma)

ASM_OBJ="$OUT_DIR/zen5_glm_iq_asm.o"
CPP_OBJ="$OUT_DIR/zen5_glm_iq.cpp.o"
SYNTH_OBJ="$OUT_DIR/synth_blocks.o"
F16C_OBJ="$OUT_DIR/test_fp16_f16c_check.o"
SYNTH_TEST_OBJ="$OUT_DIR/test_synth_blocks.o"
SCALAR_OBJ="$OUT_DIR/isa_dot_scalar.o"
AVX2_OBJ="$OUT_DIR/isa_dot_avx2.o"
AVX512_OBJ="$OUT_DIR/isa_dot_avx512.o"
ISA_TEST_OBJ="$OUT_DIR/test_isa_parity.o"
ROOFLINE_OBJ="$OUT_DIR/moe_roofline_bench.o"

# Phase 1: Schedule all independent object compilations in parallel.
if [ "$WANT_ZEN5" -eq 1 ]; then
    run_job gcc -c -x assembler-with-cpp -Wall -Wextra -Werror \
        -o "$ASM_OBJ" "$REPO_ROOT/src/kernels/cpu/zen5_glm_iq_asm.S"
    run_job g++ "${COMMON_CXX_FLAGS[@]}" "${AVX512_ISA_FLAGS[@]}" \
        -I"$REPO_ROOT" -I"$REPO_ROOT/tests/shim" \
        -c "$REPO_ROOT/src/kernels/cpu/zen5_glm_iq.cpp" -o "$CPP_OBJ"
fi

if [ "$NEED_SYNTH_OBJ" -eq 1 ]; then
    # synth_blocks.cpp compiled once with NO -m ISA flags for cross-host determinism.
    run_job g++ "${COMMON_CXX_FLAGS[@]}" -O2 -I"$REPO_ROOT" \
        -c "$REPO_ROOT/src/quant/synth_blocks.cpp" -o "$SYNTH_OBJ"
fi

if [ "$WANT_SYNTH" -eq 1 ]; then
    run_job g++ "${COMMON_CXX_FLAGS[@]}" -O2 -mf16c -I"$REPO_ROOT" \
        -c "$REPO_ROOT/tests/test_fp16_f16c_check.cpp" -o "$F16C_OBJ"
    run_job g++ "${COMMON_CXX_FLAGS[@]}" -O2 -I"$REPO_ROOT" \
        -c "$REPO_ROOT/tests/test_synth_blocks.cpp" -o "$SYNTH_TEST_OBJ"
fi

if [ "$NEED_ISA_OBJS" -eq 1 ]; then
    run_job g++ "${COMMON_CXX_FLAGS[@]}" "${SCALAR_ISA_FLAGS[@]}" -I"$REPO_ROOT" \
        -c "$REPO_ROOT/src/kernels/cpu/isa_dot_scalar.cpp" -o "$SCALAR_OBJ"
    run_job g++ "${COMMON_CXX_FLAGS[@]}" "${AVX2_ISA_FLAGS[@]}" -I"$REPO_ROOT" \
        -c "$REPO_ROOT/src/kernels/cpu/isa_dot_avx2.cpp" -o "$AVX2_OBJ"
    run_job g++ "${COMMON_CXX_FLAGS[@]}" "${AVX512_ISA_FLAGS[@]}" -I"$REPO_ROOT" \
        -c "$REPO_ROOT/src/kernels/cpu/isa_dot_avx512.cpp" -o "$AVX512_OBJ"
fi

if [ "$WANT_ISA" -eq 1 ]; then
    run_job g++ "${COMMON_CXX_FLAGS[@]}" -O2 -I"$REPO_ROOT" -I"$REPO_ROOT/tests/shim" \
        -c "$REPO_ROOT/tests/test_isa_parity.cpp" -o "$ISA_TEST_OBJ"
fi

if [ "$WANT_ROOFLINE" -eq 1 ]; then
    run_job g++ "${COMMON_CXX_FLAGS[@]}" -O2 -I"$REPO_ROOT" \
        -c "$REPO_ROOT/src/bench/moe_roofline_bench.cpp" -o "$ROOFLINE_OBJ"
fi

wait_all_jobs

# Phase 2: ELF section, NX stack, COMDAT, and ISA verification + linking.
if [ "$WANT_ZEN5" -eq 1 ]; then
    check_no_init_array "$ASM_OBJ" "zen5_glm_iq_asm.o"
    if ! python3 -c '
import re, sys
txt = open(sys.argv[1], encoding="utf-8").read()
m = re.search(
    r"^\s*\[\s*\d+\]\s+\.note\.GNU-stack\s+PROGBITS\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+([A-Za-z]*)\s+\d+\s+\d+\s+\d+\s*$",
    txt,
    re.MULTILINE,
)
sys.exit(0 if (m and "X" not in m.group(1).upper()) else 1)
' "${ASM_OBJ}.sections"; then
        echo "FAIL: missing or executable .note.GNU-stack section in zen5_glm_iq_asm.o" >&2
        exit 1
    fi

    ASM_DISASM="$OUT_DIR/zen5_glm_iq_asm.disasm"
    objdump -d -M intel --no-show-raw-insn "$ASM_OBJ" > "$ASM_DISASM"
    for mnem in vpdpwssd vpmaddubsw vpblendmb vfmadd231ps; do
        if ! grep -Eiq "\\b${mnem}\\b" "$ASM_DISASM"; then
            echo "FAIL: expected mnemonic '${mnem}' missing from zen5_glm_iq_asm.o" >&2
            exit 1
        fi
    done
    if grep -Eiq '\b(vpermb|vpermi2b|vpermt2b|vpmultishiftqb)\b' "$ASM_DISASM"; then
        echo "FAIL: unexpected AVX-512 VBMI mnemonic found in zen5_glm_iq_asm.S" >&2
        exit 1
    fi
    echo "PASS: zen5_glm_iq_asm.S (-Werror, 0 .init_array, NX GNU-stack, VNNI present, 0 VBMI)"

    printf '#include "src/kernels/cpu/zen5_glm_iq.hpp"\n#include "src/kernels/cpu/zen5_glm_iq.hpp"\n' \
        | g++ -std=c++20 -fsyntax-only -Wall -Wextra -Werror -I"$REPO_ROOT" -x c++ -
    echo "PASS: zen5_glm_iq.hpp syntax-clean (-Wall -Wextra -Werror, #pragma once idempotent)"

    check_no_init_array "$CPP_OBJ" "zen5_glm_iq.cpp.o"
    check_no_weak_code_symbols "$CPP_OBJ" "zen5_glm_iq.cpp.o" 0
    CPP_DISASM="$OUT_DIR/zen5_glm_iq.cpp.disasm"
    objdump -d -M intel --no-show-raw-insn "$CPP_OBJ" > "$CPP_DISASM"
    if ! grep -Eiq '\b(vpermi2b|vpermt2b)\b' "$CPP_DISASM"; then
        echo "FAIL: expected AVX-512 VBMI (vpermi2b/vpermt2b) missing from zen5_glm_iq.cpp.o" >&2
        exit 1
    fi
    echo "PASS: zen5_glm_iq.cpp (-Werror, 0 .init_array, VBMI vpermi2b/vpermt2b present, committed tests/shim/)"
fi

if [ "$WANT_SYNTH" -eq 1 ]; then
    check_no_init_array "$SYNTH_OBJ" "synth_blocks.o"
    check_no_init_array "$F16C_OBJ" "test_fp16_f16c_check.o"
    check_no_init_array "$SYNTH_TEST_OBJ" "test_synth_blocks.o"
    check_no_weak_code_symbols "$SYNTH_OBJ" "synth_blocks.o" 0
    check_no_weak_code_symbols "$F16C_OBJ" "test_fp16_f16c_check.o" 0

    g++ "${COMMON_CXX_FLAGS[@]}" -O2 "$SYNTH_TEST_OBJ" "$SYNTH_OBJ" "$F16C_OBJ" -o "$OUT_DIR/test_synth_blocks"
    echo "PASS: build_v02.sh [synth] (-Werror, 0 .init_array, 0 weak code symbols)"
fi

if [ "$WANT_ISA" -eq 1 ]; then
    check_no_init_array "$SCALAR_OBJ" "isa_dot_scalar.o"
    check_no_init_array "$AVX2_OBJ" "isa_dot_avx2.o"
    check_no_init_array "$AVX512_OBJ" "isa_dot_avx512.o"
    check_no_init_array "$ISA_TEST_OBJ" "test_isa_parity.o"

    check_no_weak_code_symbols "$SCALAR_OBJ" "isa_dot_scalar.o" 0
    check_no_weak_code_symbols "$AVX2_OBJ" "isa_dot_avx2.o" 0
    check_no_weak_code_symbols "$AVX512_OBJ" "isa_dot_avx512.o" 0
    check_isa_objects_no_overlap "$SCALAR_OBJ" "$AVX2_OBJ" "$AVX512_OBJ"

    ISA_BIN="$OUT_DIR/test_isa_parity"
    g++ "${COMMON_CXX_FLAGS[@]}" -O2 \
        "$ISA_TEST_OBJ" "$SYNTH_OBJ" "$SCALAR_OBJ" "$AVX2_OBJ" "$AVX512_OBJ" "$CPP_OBJ" "$ASM_OBJ" \
        -o "$ISA_BIN"

    check_isa_disasm "$SCALAR_OBJ" "$AVX2_OBJ" "$AVX512_OBJ" "$ISA_BIN"
    echo "PASS: build_v02.sh [isa] (0 .init_array, 0 weak code symbols, .o + linked-binary ISA isolation verified)"
fi

if [ "$WANT_ROOFLINE" -eq 1 ]; then
    check_no_init_array "$SYNTH_OBJ" "synth_blocks.o"
    check_no_init_array "$SCALAR_OBJ" "isa_dot_scalar.o"
    check_no_init_array "$AVX2_OBJ" "isa_dot_avx2.o"
    check_no_init_array "$AVX512_OBJ" "isa_dot_avx512.o"
    check_no_init_array "$ROOFLINE_OBJ" "moe_roofline_bench.o"

    ROOFLINE_BIN="$OUT_DIR/moe_roofline_bench"
    g++ "${COMMON_CXX_FLAGS[@]}" -O2 \
        "$ROOFLINE_OBJ" "$SYNTH_OBJ" "$SCALAR_OBJ" "$AVX2_OBJ" "$AVX512_OBJ" \
        -lpthread -o "$ROOFLINE_BIN"
    echo "PASS: build_v02.sh [roofline] (-Werror, 0 .init_array, linked moe_roofline_bench)"
fi
