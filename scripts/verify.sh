#!/usr/bin/env bash
set -euo pipefail

# Offline local verification suite for Photon (zero network fetches).
# Usage:
#   ./scripts/verify.sh
#   ./scripts/verify.sh --maya-dir /path/to/local/project-maya [--cuda]

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

MAYA_DIR=""
ENABLE_CUDA=0

usage() {
    cat <<'EOF'
Usage: ./scripts/verify.sh [--maya-dir <path>] [--cuda] [-h|--help]

Runs offline verification gates for Photon without any network access:
  Gate 1: Repository hygiene, git identity/trailer guard (REQUIRE_GIT=1 to enforce), and content scan
  Gate 2: Shell, JSON, SVG XML/parity, and unified patch static checks
  Gate 3: Offline ASM & C++ compilation (-Werror, 0 .init_array, ISA guard)
  Gate 4: Standalone Zen 5 ASM 0.000-ULP parity test and Python hygiene suite
  Gate 5: Optional local upstream Project Maya integration (--maya-dir <path>)
  Gate 6: Optional local gitleaks secret scan (REQUIRE_GITLEAKS=1 to enforce)
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --maya-dir)
            if [ "$#" -lt 2 ]; then
                echo "Error: --maya-dir requires a path argument" >&2
                exit 2
            fi
            MAYA_DIR="$2"
            shift 2
            ;;
        --cuda)
            ENABLE_CUDA=1
            shift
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

if [ -n "$MAYA_DIR" ] && [ -d "$MAYA_DIR" ]; then
    MAYA_DIR="$(cd "$MAYA_DIR" && pwd -P)"
fi

TMPDIR_WORK="$(mktemp -d "${TMPDIR:-/tmp}/photon-verify.XXXXXX")"
cleanup() {
    rm -rf "$TMPDIR_WORK"
}
trap cleanup EXIT

cd "$REPO_ROOT"

echo "=== [Gate 1] Repo & Git Hygiene ==="
if [ -e ".github" ] || [ -e ".github/workflows/ci.yml" ]; then
    echo "FAIL: .github directory or workflow files must not exist" >&2
    exit 1
fi

IS_GIT_CHECKOUT=0
if command -v git >/dev/null 2>&1 && git -C "$REPO_ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    GIT_TOP="$(git -C "$REPO_ROOT" rev-parse --show-toplevel 2>/dev/null || true)"
    if [ -n "$GIT_TOP" ] && [ "$(cd "$GIT_TOP" && pwd -P)" = "$(cd "$REPO_ROOT" && pwd -P)" ]; then
        IS_GIT_CHECKOUT=1
    fi
fi

if [ "$IS_GIT_CHECKOUT" -eq 0 ]; then
    if [ "${REQUIRE_GIT:-0}" = "1" ]; then
        echo "FAIL: not a git checkout (REQUIRE_GIT=1 requires git history checks)" >&2
        exit 1
    fi
    echo "SKIP (not a git checkout): git commit identity and trailer checks require .git (set REQUIRE_GIT=1 to enforce)"
fi

python3 - "$IS_GIT_CHECKOUT" <<'PY'
import os
import re
import subprocess
import sys
from pathlib import Path

is_git_checkout = sys.argv[1] == "1"

if is_git_checkout:
    allowed_author = "288492227+pb-commits-it@users.noreply.github.com"
    allowed_committers = {allowed_author, "noreply@github.com"}
    trailer_prefixes = (
        ("co-" + "authored" + "-by:").lower(),
        ("generated-" + "by:").lower(),
    )

    out = subprocess.check_output(
        ["git", "log", "--format=%H%x09%ae%x09%ce"],
        text=True,
    )
    for row in out.splitlines():
        sha, ae, ce = row.split("\t")
        if ae != allowed_author or ce not in allowed_committers:
            print(f"FAIL: unexpected commit identity on {sha[:12]}: author={ae} committer={ce}", file=sys.stderr)
            sys.exit(1)

    bodies = subprocess.check_output(["git", "log", "--format=%H%x00%B%x1e"], text=True)
    for rec in bodies.split("\x1e"):
        rec = rec.strip()
        if not rec or "\x00" not in rec:
            continue
        sha, body = rec.split("\x00", 1)
        for ln in body.splitlines():
            low = ln.strip().lower()
            if any(low.startswith(p) for p in trailer_prefixes):
                print(f"FAIL: disallowed attribution trailer on {sha[:12]}", file=sys.stderr)
                sys.exit(1)

disallowed_tokens = [
    "".join(["abli", "terat"]),
    "".join(["uncen", "sor"]),
    "".join(["jail", "break"]),
    "".join(["refusal", "-remov"]),
    "".join(["refusal", "_remov"]),
    "".join(["safety", "-bypass"]),
    "".join(["safety", "_bypass"]),
    "".join(["at", "las"]),
]
token_re = re.compile("|".join(disallowed_tokens), re.IGNORECASE)

if is_git_checkout:
    files_out = subprocess.check_output(["git", "ls-files", "-z"], text=True)
    paths = [Path(rel) for rel in sorted(files_out.split("\x00")) if rel]
else:
    excluded_dirs = {".git", "__pycache__"}
    paths = []
    for dirpath, dirnames, filenames in os.walk("."):
        dirnames[:] = sorted(d for d in dirnames if d not in excluded_dirs)
        for name in sorted(filenames):
            if name.endswith(".pyc"):
                continue
            p = Path(dirpath) / name
            if p.is_file():
                paths.append(p)

for p in paths:
    if not p.is_file():
        continue
    text = p.read_text(encoding="utf-8", errors="ignore")
    m = token_re.search(text)
    if m:
        print(f"FAIL: prohibited content token in {p}: {m.group(0)}", file=sys.stderr)
        sys.exit(1)

if is_git_checkout:
    print("PASS: Gate 1 git identity, trailers, and content hygiene clean")
else:
    print("PASS: Gate 1 filesystem content hygiene clean (not a git checkout)")
PY

echo "=== [Gate 2] Shell, JSON, SVG & Patch Static Checks ==="
bash -n scripts/apply-patch.sh scripts/verify.sh scripts/build_v02.sh
sh -n configs/env.example.sh
python3 -m py_compile tests/test_v02_published_guard.py

if command -v shellcheck >/dev/null 2>&1; then
    shellcheck scripts/apply-patch.sh scripts/verify.sh scripts/build_v02.sh configs/env.example.sh
    echo "PASS: shellcheck clean"
elif [ "${REQUIRE_SHELLCHECK:-0}" = "1" ]; then
    echo "FAIL: shellcheck is required (REQUIRE_SHELLCHECK=1) but not installed" >&2
    exit 1
else
    echo "SKIP: shellcheck not installed (set REQUIRE_SHELLCHECK=1 to enforce)"
fi

if command -v jq >/dev/null 2>&1; then
    for jf in configs/*.json; do
        jq empty "$jf"
    done
    echo "PASS: JSON configs valid (jq)"
else
    for jf in configs/*.json; do
        python3 -m json.tool "$jf" >/dev/null
    done
    echo "PASS: JSON configs valid (python3 json.tool)"
fi

python3 - <<'PY'
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

svg_ns = "http://www.w3.org/2000/svg"
light_p = Path("assets/photon-architecture.svg")
dark_p = Path("assets/photon-architecture-dark.svg")
light_s = light_p.read_text(encoding="utf-8")
dark_s = dark_p.read_text(encoding="utf-8")

ET.fromstring(light_s)
ET.fromstring(dark_s)

if len(light_s.splitlines()) != len(dark_s.splitlines()):
    print("FAIL: SVG line counts diverge between light and dark themes", file=sys.stderr)
    sys.exit(1)

def norm(s: str) -> str:
    s = re.sub(r"#[0-9A-Fa-f]{6}\b", "#COLOR", s)
    s = re.sub(r'stroke-opacity="0\.(13|14|26|28)"', 'stroke-opacity="OP"', s)
    return s

if norm(light_s) != norm(dark_s):
    print("FAIL: light and dark SVGs diverge outside theme color/opacity tokens", file=sys.stderr)
    sys.exit(1)

forbidden = re.compile(r"@import|@font-face|xlink:href|data:font|\.(woff2?|ttf|otf)\b", re.IGNORECASE)
url_re = re.compile(r"https?://[^\s\"'<>]+", re.IGNORECASE)
for p, txt in ((light_p, light_s), (dark_p, dark_s)):
    if forbidden.search(txt):
        print(f"FAIL: forbidden font/external reference in {p}", file=sys.stderr)
        sys.exit(1)
    bad_urls = [u for u in url_re.findall(txt) if u != svg_ns]
    if bad_urls:
        print(f"FAIL: external URL(s) found in {p}: {bad_urls}", file=sys.stderr)
        sys.exit(1)

print("PASS: SVG XML, light/dark parity, and zero-external-URL checks clean")

patch_path = Path("patches/maya-v1.1.83-glm53-photon.patch")
patch_lines = patch_path.read_text(encoding="utf-8").splitlines()
expected_targets = [
    "CMakeLists.txt",
    "src/core/glm_fast_path.cu",
    "src/core/glm_fast_state.hpp",
    "src/core/glm_prefill.cu",
    "src/core/glm_window.cu",
    "src/kernels/cpu/native_expert.cpp",
    "src/kernels/cpu/pool.cpp",
    "src/kernels/cuda/glm_fast.cu",
]

found_targets = []
hunk_re = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
i = 0
n = len(patch_lines)
while i < n:
    line = patch_lines[i]
    if line.startswith("diff --git "):
        parts = line.split()
        if len(parts) != 4 or not parts[2].startswith("a/") or not parts[3].startswith("b/"):
            print(f"FAIL: malformed diff header at line {i + 1}: {line}", file=sys.stderr)
            sys.exit(1)
        a_path = parts[2][2:]
        b_path = parts[3][2:]
        if a_path != b_path:
            print(f"FAIL: mismatched diff paths at line {i + 1}: {a_path} != {b_path}", file=sys.stderr)
            sys.exit(1)
        found_targets.append(b_path)
        i += 1
        continue
    m = hunk_re.match(line)
    if m:
        old_cnt = int(m.group(2)) if m.group(2) is not None else 1
        new_cnt = int(m.group(4)) if m.group(4) is not None else 1
        seen_old = 0
        seen_new = 0
        i += 1
        while i < n and (seen_old < old_cnt or seen_new < new_cnt):
            hl = patch_lines[i]
            if hl.startswith(" "):
                seen_old += 1
                seen_new += 1
            elif hl.startswith("-"):
                seen_old += 1
            elif hl.startswith("+"):
                seen_new += 1
            elif hl.startswith("\\ No newline at end of file"):
                pass
            else:
                print(f"FAIL: unexpected hunk line at line {i + 1}: {hl!r}", file=sys.stderr)
                sys.exit(1)
            i += 1
        if seen_old != old_cnt or seen_new != new_cnt:
            print(f"FAIL: hunk line count mismatch near line {i}: got -{seen_old}/+{seen_new}, expected -{old_cnt}/+{new_cnt}", file=sys.stderr)
            sys.exit(1)
        continue
    i += 1

if found_targets != expected_targets:
    print(f"FAIL: patch targets mismatch: got {found_targets}, expected {expected_targets}", file=sys.stderr)
    sys.exit(1)

print(f"PASS: unified patch structurally valid across all {len(found_targets)} upstream targets")
PY

echo "=== [Gate 3] Offline ASM & C++ Compilation (-Werror, 0 .init_array, ISA Guard) ==="
ASM_OBJ="$TMPDIR_WORK/zen5_glm_iq_asm.o"
gcc -c -x assembler-with-cpp -Wall -Wextra -Werror \
    -o "$ASM_OBJ" src/kernels/cpu/zen5_glm_iq_asm.S

ASM_SEC="$TMPDIR_WORK/zen5_glm_iq_asm.sections"
readelf -S -W "$ASM_OBJ" > "$ASM_SEC"
if grep -qi 'init_array' "$ASM_SEC"; then
    echo "FAIL: unexpected .init_array section in zen5_glm_iq_asm.o" >&2
    exit 1
fi
if ! python3 -c '
import re, sys
txt = open(sys.argv[1], encoding="utf-8").read()
m = re.search(
    r"^\s*\[\s*\d+\]\s+\.note\.GNU-stack\s+PROGBITS\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+([A-Za-z]*)\s+\d+\s+\d+\s+\d+\s*$",
    txt,
    re.MULTILINE,
)
sys.exit(0 if (m and "X" not in m.group(1).upper()) else 1)
' "$ASM_SEC"; then
    echo "FAIL: missing or executable .note.GNU-stack section in zen5_glm_iq_asm.o" >&2
    exit 1
fi

ASM_DISASM="$TMPDIR_WORK/zen5_glm_iq_asm.disasm"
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

SYNTH_INC="$TMPDIR_WORK/include"
mkdir -p "$SYNTH_INC/maya/kernels/cpu"
cp src/kernels/cpu/zen5_glm_iq.hpp "$SYNTH_INC/maya/kernels/cpu/zen5_glm_iq.hpp"

cat > "$SYNTH_INC/maya/kernels/cpu/iq_avx512.hpp" <<'EOF'
#pragma once
#include <cstddef>
#include <cstdint>
namespace maya::kernels::cpu {
void iq512_rows(int type, const uint8_t* w, size_t row_bytes, int n,
                const void* const* act, int nt, float* const* out, int r0, int r1) noexcept;
}
EOF

cat > "$SYNTH_INC/maya/kernels/cpu/expert_layout.hpp" <<'EOF'
#pragma once
EOF

cat > "$SYNTH_INC/ggml-common.h" <<'EOF'
#pragma once
#include <stdint.h>
#define QK_K 256
typedef struct {
    float d;
    int8_t qs[QK_K];
    int16_t bsums[QK_K / 16];
} block_q8_K;
extern const uint8_t ksigns_iq2xs[128];
extern const uint64_t iq2xxs_grid[256];
extern const uint64_t iq2s_grid[1024];
extern const uint32_t iq3xxs_grid[256];
extern const uint32_t iq3s_grid[512];
EOF

CPP_OBJ="$TMPDIR_WORK/zen5_glm_iq.cpp.o"
g++ -std=c++20 -O3 -Wall -Wextra -Werror \
    -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mavx512vbmi \
    -mbmi2 -mf16c -mfma -ffp-contract=off \
    -I"$SYNTH_INC" -c src/kernels/cpu/zen5_glm_iq.cpp -o "$CPP_OBJ"

CPP_SEC="$TMPDIR_WORK/zen5_glm_iq.cpp.sections"
readelf -S -W "$CPP_OBJ" > "$CPP_SEC"
if grep -qi 'init_array' "$CPP_SEC"; then
    echo "FAIL: unexpected .init_array section in zen5_glm_iq.cpp.o" >&2
    exit 1
fi
CPP_DISASM="$TMPDIR_WORK/zen5_glm_iq.cpp.disasm"
objdump -d -M intel --no-show-raw-insn "$CPP_OBJ" > "$CPP_DISASM"
if ! grep -Eiq '\b(vpermi2b|vpermt2b)\b' "$CPP_DISASM"; then
    echo "FAIL: expected AVX-512 VBMI (vpermi2b/vpermt2b) missing from zen5_glm_iq.cpp.o" >&2
    exit 1
fi
echo "PASS: zen5_glm_iq.cpp (-Werror, 0 .init_array, VBMI vpermi2b/vpermt2b present)"

./scripts/build_v02.sh --out-dir "$TMPDIR_WORK" --targets synth

echo "=== [Gate 4] Offline Zen 5 Bit-Exactness Harness & Hygiene Unit Tests ==="
PARITY_BIN="$TMPDIR_WORK/zen5_asm_parity_test"
g++ -std=c++20 -O2 -Wall -Wextra -Werror -mfma \
    tests/zen5_asm_parity_test.cpp "$ASM_OBJ" -o "$PARITY_BIN"
"$PARITY_BIN"

"$TMPDIR_WORK/test_synth_blocks"
python3 -m unittest -v tests/test_v02_published_guard.py 2>&1

python3 -m unittest -v tests/test_remediation_hygiene.py 2>&1

echo "=== [Gate 5] Optional Upstream Project Maya Integration ==="
if [ -n "$MAYA_DIR" ]; then
    if ! command -v git >/dev/null 2>&1; then
        echo "FAIL: --maya-dir requires 'git' on PATH" >&2
        exit 1
    fi
    if [ ! -d "$MAYA_DIR" ] || ! git -C "$MAYA_DIR" rev-parse --git-dir >/dev/null 2>&1; then
        echo "FAIL: --maya-dir ($MAYA_DIR) is not a git repository" >&2
        exit 1
    fi
    MAYA_PIN="810e54edb20b0e547173b6cfbc40ad0c04fb59e0"
    MAYA_WORK="$TMPDIR_WORK/project-maya"
    git clone --local --no-hardlinks "$MAYA_DIR" "$MAYA_WORK"
    if ! git -C "$MAYA_WORK" rev-parse --verify "${MAYA_PIN}^{commit}" >/dev/null 2>&1; then
        echo "FAIL: --maya-dir ($MAYA_DIR) is missing required upstream commit ${MAYA_PIN}" >&2
        exit 1
    fi
    if ! git -C "$MAYA_WORK" checkout --detach "$MAYA_PIN"; then
        echo "FAIL: failed to checkout pinned upstream commit ${MAYA_PIN} in ${MAYA_WORK}" >&2
        exit 1
    fi
    for tool in cmake ninja; do
        if ! command -v "$tool" >/dev/null 2>&1; then
            echo "FAIL: --maya-dir requires '$tool' on PATH" >&2
            exit 1
        fi
    done
    ./scripts/apply-patch.sh "$MAYA_WORK"
    cmake -S "$MAYA_WORK" -B "$MAYA_WORK/build-cpu" -G Ninja \
        -DMAYA_ENABLE_CUDA=OFF \
        -DMAYA_BUILD_TESTS=ON \
        -DMAYA_NATIVE_EXPERTS=ON \
        -DCMAKE_BUILD_TYPE=Release
    ninja -C "$MAYA_WORK/build-cpu" zen5_glm_iq_bench native_rows_exact_test glm_lane_row4_test
    REAL_CPP_OBJ="$MAYA_WORK/build-cpu/CMakeFiles/maya_kernels_cpu.dir/src/kernels/cpu/zen5_glm_iq.cpp.o"
    REAL_CPP_SEC="$TMPDIR_WORK/real_zen5_glm_iq.cpp.sections"
    readelf -S -W "$REAL_CPP_OBJ" > "$REAL_CPP_SEC"
    if grep -qi 'init_array' "$REAL_CPP_SEC"; then
        echo "FAIL: unexpected .init_array in upstream-built zen5_glm_iq.cpp.o" >&2
        exit 1
    fi
    "$MAYA_WORK/build-cpu/native_rows_exact_test"
    "$MAYA_WORK/build-cpu/glm_lane_row4_test"
    "$MAYA_WORK/build-cpu/zen5_glm_iq_bench"
    if [ "$ENABLE_CUDA" -eq 1 ]; then
        if ! command -v nvcc >/dev/null 2>&1; then
            echo "FAIL: --cuda requested but nvcc not found on PATH" >&2
            exit 1
        fi
        cmake -S "$MAYA_WORK" -B "$MAYA_WORK/build-cuda" -G Ninja \
            -DMAYA_ENABLE_CUDA=ON \
            -DCMAKE_CUDA_ARCHITECTURES=89 \
            -DCMAKE_BUILD_TYPE=Release
        ninja -C "$MAYA_WORK/build-cuda" maya_engine maya
    fi
    echo "PASS: Gate 5 upstream Project Maya integration"
else
    echo "SKIP (offline mode): pass --maya-dir <local-project-maya-checkout> for upstream integration"
fi

echo "=== [Gate 6] Optional Local gitleaks Secret Scan ==="
if command -v gitleaks >/dev/null 2>&1; then
    if [ "$IS_GIT_CHECKOUT" -eq 1 ]; then
        gitleaks git --redact --exit-code 1 --no-banner .
        echo "PASS: Gate 6 gitleaks git scan clean"
    elif gitleaks dir --help >/dev/null 2>&1; then
        gitleaks dir --redact --exit-code 1 --no-banner .
        echo "PASS: Gate 6 gitleaks dir scan clean (not a git checkout)"
    elif [ "${REQUIRE_GITLEAKS:-0}" = "1" ]; then
        echo "FAIL: gitleaks requires a git checkout or 'gitleaks dir' support" >&2
        exit 1
    else
        echo "SKIP (not a git checkout): gitleaks git scan requires .git"
    fi
elif [ "${REQUIRE_GITLEAKS:-0}" = "1" ]; then
    echo "FAIL: gitleaks is required (REQUIRE_GITLEAKS=1) but not installed" >&2
    exit 1
else
    echo "SKIP: gitleaks not installed (set REQUIRE_GITLEAKS=1 to enforce)"
fi

echo "=== ALL OFFLINE VERIFICATION GATES PASSED ==="
