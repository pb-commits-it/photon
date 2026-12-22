#!/usr/bin/env bash
set -euo pipefail

if [ $# -ne 1 ]; then
    echo "Usage: $0 /path/to/project-maya" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TARGET="$1"

if [ ! -d "$TARGET/.git" ] || [ ! -f "$TARGET/CMakeLists.txt" ]; then
    echo "Error: $TARGET does not look like a Project Maya git checkout" >&2
    exit 1
fi

echo "Copying Zen 5 AVX-512 MoE kernels and benchmark harness into $TARGET..."
cp "$REPO_ROOT/src/kernels/cpu/zen5_glm_iq.hpp" "$TARGET/include/maya/kernels/cpu/"
cp "$REPO_ROOT/src/kernels/cpu/zen5_glm_iq.cpp" "$TARGET/src/kernels/cpu/"
cp "$REPO_ROOT/src/kernels/cpu/zen5_glm_iq_asm.S" "$TARGET/src/kernels/cpu/"
cp "$REPO_ROOT/tests/zen5_glm_iq_bench.cpp" "$TARGET/tests/"

echo "Applying unified patch patches/maya-v1.1.83-glm53-photon.patch..."
git -C "$TARGET" apply --check "$REPO_ROOT/patches/maya-v1.1.83-glm53-photon.patch"
git -C "$TARGET" apply "$REPO_ROOT/patches/maya-v1.1.83-glm53-photon.patch"

echo "Done! Next: cmake -B build -G Ninja -DMAYA_ENABLE_CUDA=ON -DMAYA_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release && ninja -C build maya zen5_glm_iq_bench"
