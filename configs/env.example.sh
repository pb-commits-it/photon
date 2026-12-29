#!/bin/sh
# Example environment settings for GLM-5.3-Flash Maya-S24 Photon on 12 GB VRAM + 64 GB DDR5.
# MODE: fast (0 disk reads/tok, approx kept-weight renorm) | hybrid (skip cold from L4+) | lossless (exact 8/8)

MODE="${MAYA_GLM53_MODE:-fast}"

export PYTHONDONTWRITEBYTECODE=1
export MAYA_SAVINGS_PATH="${XDG_RUNTIME_DIR:-/tmp}/maya-glm53/token-savings.json"

# 12 GB VRAM + 64 GB DDR5 tier sizing & exclusive-prefill slot loan
export MAYA_GLM_RAM_HEADROOM_GB=6.0
export MAYA_GLM_PREFILL_KEEP=11
export MAYA_GLM_LATE_MB=192

# Closed-loop C++ NVMe thermal pacing
export MAYA_GLM_WARM_SEQ=1
export MAYA_NVME_WARM_MAX_C=71.5
export MAYA_NVME_RUN_MAX_C=72.5
export MAYA_SOFT_PACE_NVME_C=72.0

if [ "$MODE" = "fast" ]; then
    export MAYA_GLM_DISK_SKIP_FROM=0
elif [ "$MODE" = "hybrid" ]; then
    export MAYA_GLM_DISK_SKIP_FROM=4
elif [ "$MODE" = "lossless" ]; then
    unset MAYA_GLM_DISK_SKIP_FROM
else
    echo "Unknown MAYA_GLM53_MODE: $MODE" >&2
    exit 2
fi
