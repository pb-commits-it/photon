#!/usr/bin/env python3
"""Grounded static auditor for Photon launch profiles, runtime env knobs, and env.example.sh parity.

Audits exclusively real JSON keys, CLI flags, per-mode configs/env.example.sh exports, and
patch/kernel environment variables grounded in Photon v0.1 (zero invented keys or silent defaults).
Parses --env-sh strictly as static text (never executes or sources shell files).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

MIB_PER_GIB = 1024.0
BYTES_PER_MIB = float(1024**2)
BYTES_PER_GIB = float(1024**3)
BYTES_PER_MB = 1_000_000.0
BYTES_PER_GB = 1_000_000_000.0

DEFAULT_USABLE_VRAM_GIB = 11.47  # 11,745.28 MiB (corroborated by RESULTS.md:45 + README.md:26)
DEFAULT_RAM_GIB = 64.0           # 65,536.00 MiB

SHARED_PARITY_KEYS = (
    "MAYA_GLM_RAM_HEADROOM_GB",
    "MAYA_GLM_PREFILL_KEEP",
    "MAYA_GLM_LATE_MB",
    "MAYA_GLM_WARM_SEQ",
    "MAYA_NVME_WARM_MAX_C",
    "MAYA_NVME_RUN_MAX_C",
    "MAYA_SOFT_PACE_NVME_C",
)

VALUE_FLAGS = {
    "--glm-pack",
    "--max-context",
    "--expert-cache",
    "--prefill",
    "--kv-streaming",
    "--kv-resident",
    "--vram-reserve-mib",
    "--expert-profile",
}

EXPORT_RE = re.compile(r"^\s*export\s+([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
UNSET_RE = re.compile(r"^\s*unset\s+([A-Za-z_][A-Za-z0-9_]*)\s*$")
IF_MODE_RE = re.compile(r'^\s*(if|elif)\s+\[\s*"\$MODE"\s*=\s*"([A-Za-z0-9_-]+)"\s*\];\s*then\s*$')
ELSE_RE = re.compile(r"^\s*else\s*$")
FI_RE = re.compile(r"^\s*fi\s*$")


def _strip_shell_val(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        return s[1:-1]
    # Strip unquoted inline comment.
    if " #" in s:
        s = s.split(" #", 1)[0].strip()
    return s


def parse_env_sh_static(path: Path, mode: str) -> tuple[dict[str, str], set[str]]:
    """Statically parse unconditional exports and the matching $MODE if/elif branch from env.example.sh.

    Never executes or sources the file.
    """
    text = path.read_text(encoding="utf-8")
    exports: dict[str, str] = {}
    unsets: set[str] = set()

    in_mode_if = False
    matched_any_branch = False
    branch_active = True

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        m_if = IF_MODE_RE.match(line)
        if m_if:
            kw, target_mode = m_if.group(1), m_if.group(2)
            if kw == "if":
                in_mode_if = True
                matched_any_branch = False
            if in_mode_if:
                if not matched_any_branch and target_mode == mode:
                    branch_active = True
                    matched_any_branch = True
                else:
                    branch_active = False
            continue

        if in_mode_if and ELSE_RE.match(line):
            branch_active = not matched_any_branch
            continue

        if in_mode_if and FI_RE.match(line):
            in_mode_if = False
            matched_any_branch = False
            branch_active = True
            continue

        if not branch_active:
            continue

        m_exp = EXPORT_RE.match(line)
        if m_exp:
            key = m_exp.group(1)
            val = _strip_shell_val(m_exp.group(2))
            exports[key] = val
            unsets.discard(key)
            continue

        m_unset = UNSET_RE.match(line)
        if m_unset:
            key = m_unset.group(1)
            exports.pop(key, None)
            unsets.add(key)

    return exports, unsets


def make_unit_bundle_from_bytes(n_bytes: float) -> dict[str, float]:
    return {
        "mib": round(n_bytes / BYTES_PER_MIB, 4),
        "gib": round(n_bytes / BYTES_PER_GIB, 6),
        "mb": round(n_bytes / BYTES_PER_MB, 4),
        "gb": round(n_bytes / BYTES_PER_GB, 6),
    }


def _parse_int(val: Any) -> int | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip()
        if re.fullmatch(r"[+-]?[0-9]+", s):
            return int(s)
    return None


def _parse_float(val: Any) -> float | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, str):
        try:
            f = float(val.strip())
        except ValueError:
            return None
        return f if math.isfinite(f) else None
    return None


def audit_profile(
    profile_path: Path,
    *,
    usable_vram_bytes: float,
    ram_bytes: float,
    env_sh_path: Path | None,
    require_thermal_pacing: bool,
    budget_inputs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []

    def add_err(rule: str, msg: str, citation: str = "") -> None:
        item = {"rule": rule, "severity": "ERROR", "message": msg}
        if citation:
            item["citation"] = citation
        errors.append(item)

    def add_warn(rule: str, msg: str, citation: str = "") -> None:
        item = {"rule": rule, "severity": "WARNING", "message": msg}
        if citation:
            item["citation"] = citation
        warnings.append(item)

    usable_vram_mib = usable_vram_bytes / BYTES_PER_MIB
    usable_vram_mb = usable_vram_bytes / BYTES_PER_MB
    ram_mib = ram_bytes / BYTES_PER_MIB
    ram_gb = ram_bytes / BYTES_PER_GB

    try:
        raw_text = profile_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"cannot read profile {profile_path}: {exc}") from exc

    try:
        cfg = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        add_err("CFG-SCHEMA", f"malformed JSON: {exc}", "configs/maya-glm53-s24-{fast,lossless}.example.json")
        return {
            "path": str(profile_path),
            "errors": errors,
            "warnings": warnings,
            "budget": {"enabled": False, "inputs": {}},
        }

    if not isinstance(cfg, dict):
        add_err("CFG-SCHEMA", "top-level JSON must be an object", "configs/maya-glm53-s24-{fast,lossless}.example.json")
        return {
            "path": str(profile_path),
            "errors": errors,
            "warnings": warnings,
            "budget": {"enabled": False, "inputs": {}},
        }

    # ---- Rule 1: CFG-SCHEMA ----
    required_str_keys = ("exe", "cwd", "tokenizer", "model_name", "log", "host")
    for k in required_str_keys:
        if k not in cfg:
            add_err("CFG-SCHEMA", f"missing required key '{k}'", "configs/maya-glm53-s24-fast.example.json:1-46")
        elif not isinstance(cfg[k], str) or not cfg[k].strip():
            add_err("CFG-SCHEMA", f"key '{k}' must be a non-empty string", "configs/maya-glm53-s24-fast.example.json:1-46")

    if "reasoning_effort" in cfg and not isinstance(cfg["reasoning_effort"], str):
        add_err("CFG-SCHEMA", "optional key 'reasoning_effort' must be a string", "configs/maya-glm53-s24-fast.example.json:45")

    if "port" not in cfg:
        add_err("CFG-SCHEMA", "missing required key 'port'", "configs/maya-glm53-s24-fast.example.json:37")
    else:
        port = _parse_int(cfg["port"])
        if port is None or not isinstance(cfg["port"], int) or isinstance(cfg["port"], bool) or not (1 <= port <= 65535):
            add_err("CFG-SCHEMA", f"port must be integer in [1, 65535], got {cfg['port']!r}", "configs/maya-glm53-s24-fast.example.json:37")

    if "gpu" not in cfg:
        add_err("CFG-SCHEMA", "missing required key 'gpu'", "configs/maya-glm53-s24-fast.example.json:38-40")
    else:
        gpus = cfg["gpu"]
        if not isinstance(gpus, list) or not gpus:
            add_err("CFG-SCHEMA", "gpu must be a non-empty list of non-negative integers", "configs/maya-glm53-s24-fast.example.json:38-40")
        else:
            seen_gpus: set[int] = set()
            for g in gpus:
                if not isinstance(g, int) or isinstance(g, bool) or g < 0:
                    add_err("CFG-SCHEMA", f"invalid gpu entry {g!r} (expected int >= 0)", "configs/maya-glm53-s24-fast.example.json:38-40")
                elif g in seen_gpus:
                    add_err("CFG-SCHEMA", f"duplicate gpu index {g}", "configs/maya-glm53-s24-fast.example.json:38-40")
                else:
                    seen_gpus.add(g)

    if "sampling" not in cfg or not isinstance(cfg["sampling"], dict):
        add_err("CFG-SCHEMA", "missing or non-object 'sampling'", "configs/maya-glm53-s24-fast.example.json:41-44")
    else:
        samp = cfg["sampling"]
        temp = _parse_float(samp.get("temperature")) if "temperature" in samp else None
        top_p = _parse_float(samp.get("top_p")) if "top_p" in samp else None
        if temp is None or isinstance(samp.get("temperature"), str) or temp < 0.0:
            add_err("CFG-SCHEMA", f"sampling.temperature must be number >= 0.0, got {samp.get('temperature')!r}", "configs/maya-glm53-s24-fast.example.json:42")
        if top_p is None or isinstance(samp.get("top_p"), str) or not (0.0 < top_p <= 1.0):
            add_err("CFG-SCHEMA", f"sampling.top_p must be number in (0.0, 1.0], got {samp.get('top_p')!r}", "configs/maya-glm53-s24-fast.example.json:43")

    args_list: list[str] = []
    if "args" not in cfg or not isinstance(cfg["args"], list) or not all(isinstance(x, str) for x in cfg["args"]):
        add_err("CFG-SCHEMA", "key 'args' must be a list of strings", "configs/maya-glm53-s24-fast.example.json:3-20")
    else:
        args_list = cfg["args"]

    env_map: dict[str, str] = {}
    if "env" not in cfg or not isinstance(cfg["env"], dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in cfg["env"].items()
    ):
        add_err("CFG-SCHEMA", "key 'env' must be an object mapping string keys to string values", "configs/maya-glm53-s24-fast.example.json:25-35")
    else:
        env_map = cfg["env"]

    # ---- Rule 2: CFG-ARGS ----
    parsed_flags: dict[str, str] = {}
    i = 0
    while i < len(args_list):
        tok = args_list[i]
        if tok in VALUE_FLAGS:
            if i + 1 >= len(args_list) or args_list[i + 1].startswith("--"):
                add_err("CFG-ARGS", f"flag '{tok}' requires a value", "configs/maya-glm53-s24-fast.example.json:3-20")
                i += 1
            else:
                parsed_flags[tok] = args_list[i + 1]
                i += 2
        else:
            i += 1

    max_context = _parse_int(parsed_flags["--max-context"]) if "--max-context" in parsed_flags else None
    prefill = _parse_int(parsed_flags["--prefill"]) if "--prefill" in parsed_flags else None
    kv_streaming = parsed_flags.get("--kv-streaming")
    kv_resident = _parse_int(parsed_flags["--kv-resident"]) if "--kv-resident" in parsed_flags else None
    vram_reserve_mib = _parse_float(parsed_flags["--vram-reserve-mib"]) if "--vram-reserve-mib" in parsed_flags else None

    if "--max-context" in parsed_flags:
        if max_context is None or max_context <= 0:
            add_err("CFG-ARGS", f"--max-context must be integer > 0, got {parsed_flags['--max-context']!r}", "configs/maya-glm53-s24-fast.example.json:6-7")
    if "--prefill" in parsed_flags:
        if prefill is None or prefill <= 0:
            add_err("CFG-ARGS", f"--prefill must be integer > 0, got {parsed_flags['--prefill']!r}", "configs/maya-glm53-s24-fast.example.json:10-11")
        elif max_context is not None and max_context > 0 and prefill > max_context:
            add_err("CFG-ARGS", f"--prefill ({prefill}) exceeds --max-context ({max_context})", "configs/maya-glm53-s24-fast.example.json:6-11")

    if kv_streaming is not None:
        if kv_streaming not in ("on", "off"):
            add_err("CFG-ARGS", f"--kv-streaming must be 'on' or 'off', got {kv_streaming!r}", "configs/maya-glm53-s24-fast.example.json:12-13")
        elif kv_streaming == "on":
            if "--kv-resident" not in parsed_flags or kv_resident is None or kv_resident <= 0:
                add_err("CFG-ARGS", "--kv-streaming on requires --kv-resident integer > 0", "configs/maya-glm53-s24-fast.example.json:12-15")
            elif max_context is not None and max_context > 0 and kv_resident > max_context:
                add_err("CFG-ARGS", f"--kv-resident ({kv_resident}) exceeds --max-context ({max_context})", "configs/maya-glm53-s24-fast.example.json:6-15")
    elif "--kv-resident" in parsed_flags:
        if kv_resident is None or kv_resident <= 0:
            add_err("CFG-ARGS", f"--kv-resident must be integer > 0, got {parsed_flags['--kv-resident']!r}", "configs/maya-glm53-s24-fast.example.json:14-15")
        elif max_context is not None and max_context > 0 and kv_resident > max_context:
            add_err("CFG-ARGS", f"--kv-resident ({kv_resident}) exceeds --max-context ({max_context})", "configs/maya-glm53-s24-fast.example.json:6-15")

    if "--vram-reserve-mib" in parsed_flags and (vram_reserve_mib is None or vram_reserve_mib < 0.0):
        add_err("CFG-ARGS", f"--vram-reserve-mib must be number >= 0, got {parsed_flags['--vram-reserve-mib']!r}", "configs/maya-glm53-s24-fast.example.json:16-17")

    # ---- Rule 3: CFG-MODE ----
    mode = env_map.get("MAYA_GLM53_MODE")
    disk_skip_raw = env_map.get("MAYA_GLM_DISK_SKIP_FROM")
    if mode not in ("fast", "hybrid", "lossless"):
        add_err("CFG-MODE", f"MAYA_GLM53_MODE must be one of fast|hybrid|lossless, got {mode!r}", "configs/env.example.sh:5,21-29")
    else:
        if mode == "fast":
            if disk_skip_raw != "0":
                add_err("CFG-MODE", f"fast mode requires MAYA_GLM_DISK_SKIP_FROM='0', got {disk_skip_raw!r}", "configs/env.example.sh:21-22")
        elif mode == "hybrid":
            ds = _parse_int(disk_skip_raw) if disk_skip_raw is not None else None
            if ds is None or ds < 1:
                add_err("CFG-MODE", f"hybrid mode requires integer MAYA_GLM_DISK_SKIP_FROM >= 1, got {disk_skip_raw!r}", "configs/env.example.sh:23-24")
        elif mode == "lossless":
            if "MAYA_GLM_DISK_SKIP_FROM" in env_map:
                add_err("CFG-MODE", "lossless mode forbids MAYA_GLM_DISK_SKIP_FROM in env", "configs/env.example.sh:25-26")

    # ---- Rule 4: CFG-ENV-PARITY ----
    if env_sh_path is not None and mode in ("fast", "hybrid", "lossless"):
        sh_exports, sh_unsets = parse_env_sh_static(env_sh_path, mode)
        for key in SHARED_PARITY_KEYS:
            if key in sh_exports and env_map.get(key) != sh_exports[key]:
                add_err(
                    "CFG-ENV-PARITY",
                    f"{key} mismatch vs {env_sh_path.name}: profile={env_map.get(key)!r}, env.sh={sh_exports[key]!r}",
                    "configs/env.example.sh:11-19",
                )
        if "MAYA_GLM_DISK_SKIP_FROM" in sh_exports:
            if env_map.get("MAYA_GLM_DISK_SKIP_FROM") != sh_exports["MAYA_GLM_DISK_SKIP_FROM"]:
                add_err(
                    "CFG-ENV-PARITY",
                    f"MAYA_GLM_DISK_SKIP_FROM mismatch for mode={mode} vs {env_sh_path.name}: "
                    f"profile={env_map.get('MAYA_GLM_DISK_SKIP_FROM')!r}, env.sh={sh_exports['MAYA_GLM_DISK_SKIP_FROM']!r}",
                    "configs/env.example.sh:21-26",
                )
        elif "MAYA_GLM_DISK_SKIP_FROM" in sh_unsets:
            if "MAYA_GLM_DISK_SKIP_FROM" in env_map:
                add_err(
                    "CFG-ENV-PARITY",
                    f"MAYA_GLM_DISK_SKIP_FROM must be unset for mode={mode} per {env_sh_path.name}",
                    "configs/env.example.sh:25-26",
                )

    # ---- Rule 5: CFG-MEMORY ----
    if vram_reserve_mib is not None and vram_reserve_mib >= 0.0 and vram_reserve_mib >= usable_vram_mib:
        add_err(
            "CFG-MEMORY",
            f"--vram-reserve-mib ({vram_reserve_mib:.2f} MiB) must be < usable VRAM ({usable_vram_mib:.2f} MiB)",
            "configs/maya-glm53-s24-fast.example.json:16-17",
        )

    ram_headroom_gb: float | None = None
    if "MAYA_GLM_RAM_HEADROOM_GB" in env_map:
        ram_headroom_gb = _parse_float(env_map["MAYA_GLM_RAM_HEADROOM_GB"])
        if ram_headroom_gb is None or not (0.0 < ram_headroom_gb < ram_gb):
            add_err(
                "CFG-MEMORY",
                f"MAYA_GLM_RAM_HEADROOM_GB ({env_map['MAYA_GLM_RAM_HEADROOM_GB']!r}) must be in (0, {ram_gb:.2f} GB)",
                "configs/env.example.sh:11",
            )

    if "MAYA_GLM_PREFILL_KEEP" in env_map:
        pk = _parse_int(env_map["MAYA_GLM_PREFILL_KEEP"])
        if pk is None or pk < 0:
            add_err("CFG-MEMORY", f"MAYA_GLM_PREFILL_KEEP must be integer >= 0, got {env_map['MAYA_GLM_PREFILL_KEEP']!r}", "configs/env.example.sh:12")

    if "MAYA_GLM_LATE_MB" in env_map:
        late_mb = _parse_float(env_map["MAYA_GLM_LATE_MB"])
        if late_mb is None or late_mb < 0.0 or late_mb >= usable_vram_mb:
            add_err(
                "CFG-MEMORY",
                f"MAYA_GLM_LATE_MB ({env_map['MAYA_GLM_LATE_MB']!r}) must be in [0, {usable_vram_mb:.2f} MB)",
                "configs/env.example.sh:13",
            )

    if "MAYA_GLM_WARM_SEQ" in env_map and env_map["MAYA_GLM_WARM_SEQ"] not in ("0", "1"):
        add_err("CFG-MEMORY", f"MAYA_GLM_WARM_SEQ must be '0' or '1', got {env_map['MAYA_GLM_WARM_SEQ']!r}", "configs/env.example.sh:16")

    # ---- Rule 6: CFG-BUDGET (opt-in ONLY; zero silent defaults) ----
    budget_report: dict[str, Any] = {"enabled": bool(budget_inputs), "inputs": budget_inputs}
    if budget_inputs:
        kv_bpt = budget_inputs["kv_bytes_per_token"]["value"] if "kv_bytes_per_token" in budget_inputs else 0.0
        kv_vram_mib = 0.0
        kv_ram_mib = 0.0
        if "kv_bytes_per_token" in budget_inputs and max_context is not None and max_context > 0:
            if kv_streaming == "on" and kv_resident is not None and kv_resident > 0:
                kv_vram_mib = (kv_resident * kv_bpt) / BYTES_PER_MIB
                kv_ram_mib = (max(0, max_context - kv_resident) * kv_bpt) / BYTES_PER_MIB
            else:
                kv_vram_mib = (max_context * kv_bpt) / BYTES_PER_MIB

        if any(k in budget_inputs for k in ("dense_trunk_mib", "kv_bytes_per_token", "prefill_loan_mib")):
            dense_mib = budget_inputs["dense_trunk_mib"]["value"] if "dense_trunk_mib" in budget_inputs else 0.0
            loan_mib = budget_inputs["prefill_loan_mib"]["value"] if "prefill_loan_mib" in budget_inputs else 0.0
            res_mib = vram_reserve_mib if (vram_reserve_mib is not None and vram_reserve_mib >= 0.0) else 0.0
            total_vram_mib = dense_mib + kv_vram_mib + res_mib + loan_mib
            budget_report["vram_check"] = {
                "dense_trunk_mib": round(dense_mib, 3),
                "kv_vram_mib": round(kv_vram_mib, 3),
                "vram_reserve_mib": round(res_mib, 3),
                "prefill_loan_mib": round(loan_mib, 3),
                "total_vram_mib": round(total_vram_mib, 3),
                "usable_vram_mib": round(usable_vram_mib, 3),
                "pass": total_vram_mib <= usable_vram_mib,
            }
            if total_vram_mib > usable_vram_mib:
                add_err(
                    "CFG-BUDGET",
                    f"explicit VRAM budget {total_vram_mib:.2f} MiB exceeds usable VRAM {usable_vram_mib:.2f} MiB",
                    "explicit opt-in budget inputs",
                )

        if any(k in budget_inputs for k in ("ddr5_expert_tier_gb", "kv_bytes_per_token")):
            headroom_mib = ((ram_headroom_gb or 0.0) * BYTES_PER_GB) / BYTES_PER_MIB
            tier_gb = budget_inputs["ddr5_expert_tier_gb"]["value"] if "ddr5_expert_tier_gb" in budget_inputs else 0.0
            tier_mib = (tier_gb * BYTES_PER_GB) / BYTES_PER_MIB
            total_ram_mib = headroom_mib + kv_ram_mib + tier_mib
            budget_report["ram_check"] = {
                "ram_headroom_mib": round(headroom_mib, 3),
                "kv_ram_mib": round(kv_ram_mib, 3),
                "ddr5_expert_tier_mib": round(tier_mib, 3),
                "total_ram_mib": round(total_ram_mib, 3),
                "ram_mib": round(ram_mib, 3),
                "pass": total_ram_mib <= ram_mib,
            }
            if total_ram_mib > ram_mib:
                add_err(
                    "CFG-BUDGET",
                    f"explicit RAM budget {total_ram_mib:.2f} MiB exceeds host RAM {ram_mib:.2f} MiB",
                    "explicit opt-in budget inputs",
                )

    # ---- Rule 7: CFG-THERMAL ----
    warm_raw = env_map.get("MAYA_NVME_WARM_MAX_C")
    run_raw = env_map.get("MAYA_NVME_RUN_MAX_C")
    soft_raw = env_map.get("MAYA_SOFT_PACE_NVME_C")

    warm_c = _parse_float(warm_raw) if warm_raw is not None else None
    run_c = _parse_float(run_raw) if run_raw is not None else None
    soft_c = _parse_float(soft_raw) if soft_raw is not None else None

    if warm_raw is not None and warm_c is None:
        add_err("CFG-THERMAL", f"MAYA_NVME_WARM_MAX_C must be numeric, got {warm_raw!r}", "patches/maya-v1.1.83-glm53-photon.patch:155-156")
    if run_raw is not None and run_c is None:
        add_err("CFG-THERMAL", f"MAYA_NVME_RUN_MAX_C must be numeric, got {run_raw!r}", "patches/maya-v1.1.83-glm53-photon.patch:122-125")
    if soft_raw is not None and soft_c is None:
        add_err("CFG-THERMAL", f"MAYA_SOFT_PACE_NVME_C must be numeric, got {soft_raw!r}", "configs/env.example.sh:19")

    thermal_disabled = False
    if warm_c is not None and warm_c <= 0.0:
        thermal_disabled = True
        msg = f"MAYA_NVME_WARM_MAX_C={warm_c} <= 0 disables warm NVMe thermal pacing"
        if require_thermal_pacing:
            add_err("CFG-THERMAL-DISABLED", msg, "patches/maya-v1.1.83-glm53-photon.patch:167")
        else:
            add_warn("CFG-THERMAL-DISABLED", msg, "patches/maya-v1.1.83-glm53-photon.patch:167")
    if run_c is not None and run_c <= 0.0:
        thermal_disabled = True
        msg = f"MAYA_NVME_RUN_MAX_C={run_c} <= 0 disables runtime NVMe thermal pacing"
        if require_thermal_pacing:
            add_err("CFG-THERMAL-DISABLED", msg, "patches/maya-v1.1.83-glm53-photon.patch:125")
        else:
            add_warn("CFG-THERMAL-DISABLED", msg, "patches/maya-v1.1.83-glm53-photon.patch:125")

    for name, val in (("MAYA_NVME_WARM_MAX_C", warm_c), ("MAYA_SOFT_PACE_NVME_C", soft_c), ("MAYA_NVME_RUN_MAX_C", run_c)):
        if val is not None and val > 0.0 and not (30.0 <= val <= 80.0):
            add_err("CFG-THERMAL", f"{name}={val} outside safe active range [30.0, 80.0] C", "configs/env.example.sh:17-19")

    if not thermal_disabled and warm_c is not None and run_c is not None and warm_c > 0.0 and run_c > 0.0:
        if soft_c is not None and soft_c > 0.0:
            if not (warm_c <= soft_c <= run_c):
                add_err(
                    "CFG-THERMAL",
                    f"thermal cap ordering violated: expected warm ({warm_c}) <= soft ({soft_c}) <= run ({run_c})",
                    "configs/env.example.sh:17-19",
                )
        elif warm_c > run_c:
            add_err(
                "CFG-THERMAL",
                f"thermal cap inversion: MAYA_NVME_WARM_MAX_C ({warm_c}) > MAYA_NVME_RUN_MAX_C ({run_c})",
                "configs/env.example.sh:17-18",
            )

    # ---- Rule 8: CFG-KERNEL ----
    if "MAYA_POOL_MWAITX" in env_map:
        mw = _parse_int(env_map["MAYA_POOL_MWAITX"])
        if mw is None:
            add_err("CFG-KERNEL", f"MAYA_POOL_MWAITX must be an integer, got {env_map['MAYA_POOL_MWAITX']!r}", "patches/maya-v1.1.83-glm53-photon.patch:201-210,500-508")
        elif mw > 200000:
            add_warn("CFG-KERNEL", f"MAYA_POOL_MWAITX={mw} exceeds 200000; runtime clamps to 200000 cycles", "patches/maya-v1.1.83-glm53-photon.patch:209,508")
        elif mw <= 0:
            add_warn("CFG-KERNEL", f"MAYA_POOL_MWAITX={mw} <= 0 disables MONITORX/MWAITX hardware parking", "patches/maya-v1.1.83-glm53-photon.patch:203,502")

    for toggle, cite in (
        ("MAYA_GLM_CPU_MT", "patches/maya-v1.1.83-glm53-photon.patch:433,455,474"),
        ("MAYA_GLM_CPU_1T", "patches/maya-v1.1.83-glm53-photon.patch:459,478"),
        ("MAYA_NO_ZEN5_ASM", "src/kernels/cpu/zen5_glm_iq.cpp:153-154"),
        ("MAYA_NO_IQ512", "patches/maya-v1.1.83-glm53-photon.patch:441,447; src/kernels/cpu/zen5_glm_iq.cpp:155-156"),
    ):
        if toggle in env_map:
            val = env_map[toggle]
            if val not in ("0", "1"):
                add_err("CFG-KERNEL", f"{toggle} must be '0' or '1', got {val!r}", cite)
            elif toggle == "MAYA_NO_ZEN5_ASM" and val == "1":
                add_warn("CFG-KERNEL", "MAYA_NO_ZEN5_ASM=1 disables Zen 5 AVX-512 kernel path", cite)
            elif toggle == "MAYA_NO_IQ512" and val == "1":
                add_warn("CFG-KERNEL", "MAYA_NO_IQ512=1 disables Zen 5 and iq512_rows AVX-512 paths", cite)
            elif toggle == "MAYA_NO_IQ512" and val == "0":
                add_warn(
                    "CFG-KERNEL",
                    "MAYA_NO_IQ512='0' footgun: native_expert.cpp checks getenv('MAYA_NO_IQ512') == nullptr, "
                    "so setting '0' still disables iq512_rows fallback (unset instead)",
                    cite,
                )

    if "MAYA_IQ_PREFETCH" in env_map:
        pf = _parse_int(env_map["MAYA_IQ_PREFETCH"])
        if pf is None or pf < 0:
            add_err("CFG-KERNEL", f"MAYA_IQ_PREFETCH must be integer >= 0, got {env_map['MAYA_IQ_PREFETCH']!r}", "src/kernels/cpu/zen5_glm_iq.cpp:164-165")
        elif pf > 65536:
            add_warn("CFG-KERNEL", f"MAYA_IQ_PREFETCH={pf} > 65536 bytes is unusually large", "src/kernels/cpu/zen5_glm_iq.cpp:164-165")

    return {
        "path": str(profile_path),
        "mode": mode,
        "errors": errors,
        "warnings": warnings,
        "budget": budget_report,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Grounded static auditor for Photon launch profiles and runtime knobs")
    p.add_argument("--env-sh", type=Path, default=None, help="Optional env.example.sh path for static per-mode parity check")

    vram_group = p.add_mutually_exclusive_group()
    vram_group.add_argument("--usable-vram-mib", type=float, default=None)
    vram_group.add_argument("--usable-vram-gib", type=float, default=None)
    vram_group.add_argument("--usable-vram-gb", type=float, default=None)

    ram_group = p.add_mutually_exclusive_group()
    ram_group.add_argument("--ram-gib", type=float, default=None)
    ram_group.add_argument("--ram-gb", type=float, default=None)

    p.add_argument("--require-thermal-pacing", action="store_true", help="Promote disabled thermal caps (<= 0) from WARNING to ERROR")
    p.add_argument("--warnings-as-errors", action="store_true", help="Exit 1 if any warning is emitted")

    p.add_argument("--budget-spec", type=Path, default=None, help="Optional JSON file supplying explicit opt-in model-memory budget inputs")
    p.add_argument("--dense-trunk-mib", type=float, default=None)
    p.add_argument("--kv-bytes-per-token", type=float, default=None)
    p.add_argument("--prefill-loan-mib", type=float, default=None)
    p.add_argument("--ddr5-expert-tier-gb", type=float, default=None)

    p.add_argument("--json", action="store_true", help="Emit structured JSON audit report")
    p.add_argument("profiles", nargs="+", type=Path, help="One or more launch-profile JSON files")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.usable_vram_mib is not None:
        usable_vram_bytes = args.usable_vram_mib * BYTES_PER_MIB
    elif args.usable_vram_gib is not None:
        usable_vram_bytes = args.usable_vram_gib * BYTES_PER_GIB
    elif args.usable_vram_gb is not None:
        usable_vram_bytes = args.usable_vram_gb * BYTES_PER_GB
    else:
        usable_vram_bytes = DEFAULT_USABLE_VRAM_GIB * BYTES_PER_GIB

    if args.ram_gib is not None:
        ram_bytes = args.ram_gib * BYTES_PER_GIB
    elif args.ram_gb is not None:
        ram_bytes = args.ram_gb * BYTES_PER_GB
    else:
        ram_bytes = DEFAULT_RAM_GIB * BYTES_PER_GIB

    if usable_vram_bytes <= 0 or ram_bytes <= 0:
        print("Error: host VRAM and RAM limits must be positive", file=sys.stderr)
        return 2

    if args.env_sh is not None and not args.env_sh.is_file():
        print(f"Error: --env-sh file not readable: {args.env_sh}", file=sys.stderr)
        return 2

    budget_inputs: dict[str, dict[str, Any]] = {}
    allowed_budget_keys = ("dense_trunk_mib", "kv_bytes_per_token", "prefill_loan_mib", "ddr5_expert_tier_gb")
    if args.budget_spec is not None:
        if not args.budget_spec.is_file():
            print(f"Error: --budget-spec file not readable: {args.budget_spec}", file=sys.stderr)
            return 2
        try:
            spec_data = json.loads(args.budget_spec.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Error: invalid --budget-spec JSON: {exc}", file=sys.stderr)
            return 2
        if not isinstance(spec_data, dict):
            print("Error: --budget-spec must be a JSON object", file=sys.stderr)
            return 2
        for k, v in spec_data.items():
            if k not in allowed_budget_keys:
                print(f"Error: unknown key '{k}' in --budget-spec", file=sys.stderr)
                return 2
            fv = _parse_float(v)
            if fv is None or fv < 0.0:
                print(f"Error: invalid numeric value for '{k}' in --budget-spec", file=sys.stderr)
                return 2
            budget_inputs[k] = {"value": fv, "source": "user_budget_spec"}

    for k in allowed_budget_keys:
        cli_val = getattr(args, k)
        if cli_val is not None:
            if not math.isfinite(cli_val) or cli_val < 0.0:
                print(f"Error: --{k.replace('_', '-')} must be >= 0", file=sys.stderr)
                return 2
            budget_inputs[k] = {"value": float(cli_val), "source": "explicit_cli"}

    for prof in args.profiles:
        if not prof.is_file():
            print(f"Error: profile file not readable: {prof}", file=sys.stderr)
            return 2

    results: list[dict[str, Any]] = []
    total_errors = 0
    total_warnings = 0
    for prof in args.profiles:
        try:
            rec = audit_profile(
                prof,
                usable_vram_bytes=usable_vram_bytes,
                ram_bytes=ram_bytes,
                env_sh_path=args.env_sh,
                require_thermal_pacing=args.require_thermal_pacing,
                budget_inputs=budget_inputs,
            )
        except RuntimeError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        results.append(rec)
        total_errors += len(rec["errors"])
        total_warnings += len(rec["warnings"])

    report = {
        "schema_version": "photon.config_audit.v1",
        "host_limits": {
            "usable_vram": make_unit_bundle_from_bytes(usable_vram_bytes),
            "ram": make_unit_bundle_from_bytes(ram_bytes),
        },
        "env_sh": str(args.env_sh) if args.env_sh is not None else None,
        "profiles": results,
        "summary": {
            "profiles_audited": len(results),
            "total_errors": total_errors,
            "total_warnings": total_warnings,
            "warnings_as_errors": bool(args.warnings_as_errors),
            "require_thermal_pacing": bool(args.require_thermal_pacing),
        },
    }

    if args.json:
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
    else:
        for rec in results:
            status = "PASS" if not rec["errors"] else "FAIL"
            print(f"{status}: {rec['path']} (errors={len(rec['errors'])}, warnings={len(rec['warnings'])})")
            for e in rec["errors"]:
                print(f"  ERROR [{e['rule']}]: {e['message']}")
            for w in rec["warnings"]:
                print(f"  WARN  [{w['rule']}]: {w['message']}")

    if total_errors > 0:
        return 1
    if args.warnings_as_errors and total_warnings > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
