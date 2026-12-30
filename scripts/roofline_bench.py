#!/usr/bin/env python3
"""Offline wrapper, schema validator, and ratio-normalized knee analyzer for moe_roofline_bench."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
HEX64_RE = re.compile(r"^0x[0-9a-f]{16}$")


def slab_cache_lines(addr: int, length: int, line_size: int = 64) -> int:
    """Exact contiguous-slab cache-line touch count for a buffer at byte address addr."""
    if length <= 0:
        return 0
    return ((addr % line_size) + length + line_size - 1) // line_size


def detect_scaling_knee(points: list[tuple[int, float]], threshold: float = 0.15) -> int:
    """Ratio-normalized elasticity knee detector invariant to uneven thread sweeps."""
    if not points:
        return 0
    ordered = sorted(points, key=lambda item: item[0])
    if len(ordered) == 1:
        return ordered[0][0]

    for idx in range(len(ordered) - 1):
        t0, g0 = ordered[idx]
        t1, g1 = ordered[idx + 1]
        if t1 <= t0:
            continue
        if g1 <= g0:
            return t0
        rel_gain = (g1 - g0) / max(g0, 1e-9)
        rel_threads = (t1 - t0) / float(t0)
        elasticity = rel_gain / rel_threads
        if elasticity < threshold:
            return t0

    peak_t, _ = max(ordered, key=lambda item: item[1])
    return peak_t


def validate_roofline_doc(doc: dict[str, Any], *, metadata_only: bool = False) -> None:
    """Validate photon.roofline.v1 JSON schema, honesty flags, and knee cross-check."""
    if doc.get("schema_version") != "photon.roofline.v1":
        raise ValueError(f"unexpected schema_version: {doc.get('schema_version')!r}")
    if doc.get("synthetic_offline_telemetry") is not True:
        raise ValueError("synthetic_offline_telemetry must be true")
    if doc.get("kernel_suite") != "reference_isa_dot":
        raise ValueError(f"unexpected kernel_suite: {doc.get('kernel_suite')!r}")

    meta = doc.get("metadata")
    if not isinstance(meta, dict):
        raise ValueError("metadata must be an object")
    if "roofline_regime" in doc or "roofline_regime" in meta:
        raise ValueError("roofline_regime must not be emitted")
    if not HEX64_RE.match(str(meta.get("seed_hex", ""))):
        raise ValueError(f"invalid seed_hex: {meta.get('seed_hex')!r}")
    for key in (
        "profile",
        "profile_purpose",
        "host_arch",
        "isa_selected",
        "logical_cpus",
        "pinned",
        "llc_bytes",
        "llc_source",
        "working_set_bytes",
        "working_set_to_llc_ratio",
        "cache_resident",
        "dram_representative",
        "expert_shape",
        "warmup",
        "iters",
    ):
        if key not in meta:
            raise ValueError(f"missing metadata key: {key}")

    ws = int(meta["working_set_bytes"])
    llc = int(meta["llc_bytes"])
    if ws <= 0 or llc <= 0:
        raise ValueError("working_set_bytes and llc_bytes must be positive")
    if bool(meta["cache_resident"]) != (ws <= llc):
        raise ValueError("cache_resident inconsistent with working_set_bytes <= llc_bytes")
    if bool(meta["dram_representative"]) != (ws >= 4 * llc):
        raise ValueError("dram_representative inconsistent with working_set_bytes >= 4 * llc_bytes")

    points = doc.get("points")
    if not isinstance(points, list) or not points:
        raise ValueError("points must be a non-empty list")

    by_nt: dict[int, list[dict[str, Any]]] = {}
    for pt in points:
        if "roofline_regime" in pt:
            raise ValueError("roofline_regime must not appear on point")
        for key in (
            "threads",
            "nt",
            "min_us",
            "median_us",
            "p95_us",
            "bytes_read_per_expert",
            "effective_gbps",
            "flops_per_expert",
            "effective_gflops",
            "arithmetic_intensity_flops_per_byte",
            "cache_lines_touched",
            "useful_bytes_per_cache_line",
            "cache_line_utilization",
            "scaling_efficiency_vs_1t",
            "checksum_u64",
        ):
            if key not in pt:
                raise ValueError(f"missing point key: {key}")
        if not HEX64_RE.match(str(pt["checksum_u64"])):
            raise ValueError(f"invalid checksum_u64: {pt['checksum_u64']!r}")
        if not metadata_only:
            if pt["median_us"] <= 0.0 or pt["effective_gbps"] <= 0.0:
                raise ValueError("timed point must have positive median_us and effective_gbps")
        by_nt.setdefault(int(pt["nt"]), []).append(pt)

    summary = doc.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("summary must be an object")
    for key in ("peak_gbps", "peak_threads", "scaling_knee_threads", "deterministic_checksum_match"):
        if key not in summary:
            raise ValueError(f"missing summary key: {key}")

    primary_nt = int(points[0]["nt"])
    primary_curve = [(int(p["threads"]), float(p["effective_gbps"])) for p in by_nt[primary_nt]]
    expected_knee = detect_scaling_knee(primary_curve)
    if int(summary["scaling_knee_threads"]) != expected_knee:
        raise ValueError(
            f"scaling_knee_threads mismatch: binary reported {summary['scaling_knee_threads']}, "
            f"analyzer computed {expected_knee}"
        )


def format_markdown(doc: dict[str, Any]) -> str:
    meta = doc["metadata"]
    shape = meta["expert_shape"]
    summary = doc["summary"]
    lines = [
        f"## Photon CPU MoE Roofline Telemetry (`{doc['schema_version']}`)",
        "",
        f"- **Profile:** `{meta['profile']}` (`{meta['profile_purpose']}`)",
        f"- **Kernel suite:** `{doc['kernel_suite']}` (`{meta['isa_selected']}` on `{meta['host_arch']}`, seed `{meta['seed_hex']}`)",
        f"- **Working set:** `{meta['working_set_bytes']:,} B` (`{meta['working_set_bytes'] / (1024 * 1024):.2f} MiB`) vs "
        f"LLC `{meta['llc_bytes']:,} B` (`{meta['working_set_to_llc_ratio']:.3f}x` LLC, "
        f"`cache_resident={meta['cache_resident']}`, `dram_representative={meta['dram_representative']}`)",
        f"- **Expert shape:** `{shape['n_embd']} x {shape['n_ff']}`, `{shape['n_experts']}` experts "
        f"(`active={shape['active_experts']}`), GU `{shape['gu_fmt']}` / Down `{shape['down_fmt']}` "
        f"(`{shape['expert_bytes']:,} B/expert`)",
        f"- **Summary:** peak `{summary['peak_gbps']:.2f} GB/s` at `{summary['peak_threads']}t`, "
        f"scaling knee `{summary['scaling_knee_threads']}t`, "
        f"deterministic checksum match `{summary['deterministic_checksum_match']}`",
        "",
        "> *Disclaimer: Synthetic offline telemetry over standalone reference `isa_dot` kernels on in-memory slabs "
        "(not the production Project Maya `zen5_glm_iq` fused SwiGLU / `MONITORX`+`MWAITX` path); output is **not comparable** "
        "to `benchmarks/RESULTS.md`.*",
        "",
        "| Threads | `nt` | Median (`us`) | Eff BW (`GB/s`) | Eff (`GFLOP/s`) | AI (`FLOP/B`) | CL Util | Scaling vs 1t | Checksum |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for pt in doc["points"]:
        lines.append(
            f"| {pt['threads']} | {pt['nt']} | {pt['median_us']:.2f} | {pt['effective_gbps']:.2f} | "
            f"{pt['effective_gflops']:.2f} | {pt['arithmetic_intensity_flops_per_byte']:.5f} | "
            f"{pt['cache_line_utilization']:.6f} | {pt['scaling_efficiency_vs_1t']:.3f} | `{pt['checksum_u64']}` |"
        )
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Photon v0.2 offline CPU MoE roofline benchmark wrapper & analyzer")
    p.add_argument("--bin", dest="bin_path", default=os.environ.get("PHOTON_ROOFLINE_BIN", ""), help="Prebuilt moe_roofline_bench binary path")
    p.add_argument("--profile", default="maya-s24", choices=["maya-s24", "quick"])
    p.add_argument("--gu-fmt", default="iq2_xxs")
    p.add_argument("--down-fmt", default="iq2_s")
    p.add_argument("--threads", default="1,2,4,6,8")
    p.add_argument("--nt", default="1")
    p.add_argument("--isa", default="auto")
    p.add_argument("--seed", default="0x0050484f544f4e02")
    p.add_argument("--llc-bytes", default="")
    p.add_argument("--warmup", default="")
    p.add_argument("--iters", default="")
    p.add_argument("--pin", action="store_true")
    p.add_argument("--metadata-only", action="store_true")
    p.add_argument("--out", default="")
    fmt_group = p.add_mutually_exclusive_group()
    fmt_group.add_argument("--json", action="store_true", help="Emit validated JSON (default)")
    fmt_group.add_argument("--markdown", action="store_true", help="Emit formatted Markdown summary")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    try:
        if args.bin_path:
            bin_path = Path(args.bin_path)
            if not bin_path.is_file():
                print(f"Error: --bin path does not exist: {bin_path}", file=sys.stderr)
                return 2
        else:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="photon-roofline-build-")
            out_dir = Path(tmp_ctx.name)
            build_res = subprocess.run(
                [str(REPO_ROOT / "scripts" / "build_v02.sh"), "--out-dir", str(out_dir), "--targets", "roofline"],
                capture_output=True,
                text=True,
                check=False,
            )
            if build_res.returncode != 0:
                sys.stderr.write(build_res.stdout)
                sys.stderr.write(build_res.stderr)
                return build_res.returncode
            bin_path = out_dir / "moe_roofline_bench"

        cmd = [
            str(bin_path),
            "--profile",
            args.profile,
            "--gu-fmt",
            args.gu_fmt,
            "--down-fmt",
            args.down_fmt,
            "--threads",
            args.threads,
            "--nt",
            args.nt,
            "--isa",
            args.isa,
            "--seed",
            args.seed,
        ]
        if args.llc_bytes:
            cmd.extend(["--llc-bytes", args.llc_bytes])
        if args.warmup:
            cmd.extend(["--warmup", args.warmup])
        if args.iters:
            cmd.extend(["--iters", args.iters])
        if args.pin:
            cmd.append("--pin")
        if args.metadata_only:
            cmd.append("--metadata-only")

        run_res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if run_res.returncode != 0:
            if run_res.stderr:
                sys.stderr.write(run_res.stderr)
            return run_res.returncode

        doc = json.loads(run_res.stdout)
        validate_roofline_doc(doc, metadata_only=args.metadata_only)

        rendered = format_markdown(doc) if args.markdown else (json.dumps(doc, indent=2) + "\n")
        if args.out:
            Path(args.out).write_text(rendered, encoding="utf-8")
        else:
            sys.stdout.write(rendered)
        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
