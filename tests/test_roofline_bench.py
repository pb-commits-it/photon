#!/usr/bin/env python3
"""Offline unit & integration tests for the Photon v0.2 CPU MoE roofline CLI and analyzer."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import roofline_bench as rb  # noqa: E402


class RooflineBenchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = None
        env_bin = os.environ.get("PHOTON_ROOFLINE_BIN")
        if env_bin and Path(env_bin).is_file():
            cls.bench_bin = Path(env_bin)
        else:
            cls._tmpdir = tempfile.TemporaryDirectory(prefix="photon-roofline-test-")
            out_dir = Path(cls._tmpdir.name)
            subprocess.run(
                [str(REPO_ROOT / "scripts" / "build_v02.sh"), "--out-dir", str(out_dir), "--targets", "roofline"],
                check=True,
                capture_output=True,
                text=True,
            )
            cls.bench_bin = out_dir / "moe_roofline_bench"

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmpdir is not None:
            cls._tmpdir.cleanup()

    def _run_wrapper(self, extra_args: list[str], expect_rc: int = 0) -> subprocess.CompletedProcess[str]:
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "roofline_bench.py"),
            "--bin",
            str(self.bench_bin),
            *extra_args,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if expect_rc == 0:
            self.assertEqual(
                res.returncode,
                0,
                f"Expected rc=0 for {cmd}, got rc={res.returncode}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
            )
        else:
            self.assertNotEqual(
                res.returncode,
                0,
                f"Expected non-zero rc for {cmd}, got rc=0\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
            )
        return res

    def test_quick_profile_schema_math_and_thread_invariant_checksum(self) -> None:
        res1 = self._run_wrapper(["--profile", "quick", "--threads", "1,2,4", "--nt", "1,2", "--json"])
        res2 = self._run_wrapper(["--profile", "quick", "--threads", "1,2,4", "--nt", "1,2", "--json"])
        doc1 = json.loads(res1.stdout)
        doc2 = json.loads(res2.stdout)

        rb.validate_roofline_doc(doc1)
        rb.validate_roofline_doc(doc2)

        self.assertEqual(doc1["schema_version"], "photon.roofline.v1")
        self.assertTrue(doc1["synthetic_offline_telemetry"])
        self.assertEqual(doc1["kernel_suite"], "reference_isa_dot")
        self.assertNotIn("roofline_regime", json.dumps(doc1))

        meta = doc1["metadata"]
        self.assertEqual(meta["profile"], "quick")
        self.assertEqual(meta["profile_purpose"], "cache_resident_smoke")
        self.assertEqual(meta["seed_hex"], "0x0050484f544f4e02")
        self.assertEqual(meta["working_set_bytes"], 3506176)
        self.assertTrue(meta["cache_resident"])
        self.assertFalse(meta["dram_representative"])
        self.assertGreater(meta["llc_bytes"], 0)
        self.assertEqual(meta["expert_shape"]["expert_bytes"], 438272)

        # Group points by nt and confirm identical checksum across threads=1,2,4 and across runs.
        by_nt_1: dict[int, list[dict]] = {}
        by_nt_2: dict[int, list[dict]] = {}
        for p in doc1["points"]:
            by_nt_1.setdefault(p["nt"], []).append(p)
        for p in doc2["points"]:
            by_nt_2.setdefault(p["nt"], []).append(p)

        self.assertEqual(sorted(by_nt_1.keys()), [1, 2])
        for nt in (1, 2):
            pts1 = by_nt_1[nt]
            pts2 = by_nt_2[nt]
            self.assertEqual([p["threads"] for p in pts1], [1, 2, 4])
            checksums1 = {p["checksum_u64"] for p in pts1}
            checksums2 = {p["checksum_u64"] for p in pts2}
            self.assertEqual(len(checksums1), 1, f"checksum diverged across threads for nt={nt}: {checksums1}")
            self.assertEqual(checksums1, checksums2, f"checksum diverged across runs for nt={nt}")

            # Verify exact byte, FLOP, cache-line, and arithmetic-intensity formulas.
            x_q8k = (1024 // 256) * 292  # 1168 B
            h_q8k = (512 // 256) * 292   # 584 B
            expected_bytes = 438272 + nt * (x_q8k + h_q8k)
            expected_flops = 6 * 1024 * 512 * nt
            expected_lines = (
                rb.slab_cache_lines(0, 512 * 4 * 66)
                + rb.slab_cache_lines(0, 512 * 4 * 66)
                + rb.slab_cache_lines(0, 1024 * 2 * 82)
                + nt * (rb.slab_cache_lines(0, x_q8k) + rb.slab_cache_lines(0, h_q8k))
            )
            for p in pts1:
                self.assertEqual(p["bytes_read_per_expert"], expected_bytes)
                self.assertEqual(p["flops_per_expert"], expected_flops)
                self.assertEqual(p["cache_lines_touched"], expected_lines)
                self.assertAlmostEqual(
                    p["arithmetic_intensity_flops_per_byte"],
                    expected_flops / expected_bytes,
                    places=5,
                )
                self.assertAlmostEqual(
                    p["cache_line_utilization"],
                    expected_bytes / (64.0 * expected_lines),
                    places=5,
                )
                self.assertGreater(p["median_us"], 0.0)
                self.assertGreater(p["effective_gbps"], 0.0)

        self.assertTrue(doc1["summary"]["deterministic_checksum_match"])

    def test_maya_s24_metadata_only_honesty_and_exact_formulas(self) -> None:
        # F6: verify maya-s24 428 MiB DRAM profile metadata without allocating 428 MiB during verify.sh.
        res = self._run_wrapper(
            [
                "--profile",
                "maya-s24",
                "--threads",
                "1,4,8",
                "--nt",
                "1,2,4",
                "--llc-bytes",
                "33554432",
                "--metadata-only",
                "--json",
            ]
        )
        doc = json.loads(res.stdout)
        rb.validate_roofline_doc(doc, metadata_only=True)
        meta = doc["metadata"]
        self.assertEqual(meta["profile"], "maya-s24")
        self.assertEqual(meta["profile_purpose"], "dram_bandwidth_sweep")
        self.assertEqual(meta["llc_bytes"], 33554432)
        self.assertEqual(meta["llc_source"], "cli_override")
        self.assertEqual(meta["working_set_bytes"], 448790528)
        self.assertAlmostEqual(meta["working_set_to_llc_ratio"], 13.375, places=6)
        self.assertFalse(meta["cache_resident"])
        self.assertTrue(meta["dram_representative"])
        self.assertEqual(meta["expert_shape"]["expert_bytes"], 7012352)

        by_nt = {p["nt"]: p for p in doc["points"] if p["threads"] == 1}
        self.assertEqual(by_nt[1]["bytes_read_per_expert"], 7019360)
        self.assertEqual(by_nt[2]["bytes_read_per_expert"], 7026368)
        self.assertEqual(by_nt[4]["bytes_read_per_expert"], 7040384)
        self.assertEqual(by_nt[1]["cache_lines_touched"], 109678)
        self.assertAlmostEqual(by_nt[1]["useful_bytes_per_cache_line"], 63.9997, places=4)
        self.assertAlmostEqual(by_nt[1]["cache_line_utilization"], 0.999995, places=6)
        self.assertAlmostEqual(by_nt[1]["arithmetic_intensity_flops_per_byte"], 7.17040, places=5)
        self.assertAlmostEqual(by_nt[2]["arithmetic_intensity_flops_per_byte"], 14.32650, places=5)
        self.assertAlmostEqual(by_nt[4]["arithmetic_intensity_flops_per_byte"], 28.59597, places=5)

    def test_markdown_output_and_disclaimer(self) -> None:
        res = self._run_wrapper(["--profile", "quick", "--threads", "1,2", "--nt", "1", "--markdown"])
        self.assertIn("photon.roofline.v1", res.stdout)
        self.assertIn("cache_resident_smoke", res.stdout)
        self.assertIn("not comparable", res.stdout.lower())

    def test_slab_cache_line_accounting_unaligned_and_narrow(self) -> None:
        self.assertEqual(rb.slab_cache_lines(0, 0), 0)
        self.assertEqual(rb.slab_cache_lines(0, 64), 1)
        self.assertEqual(rb.slab_cache_lines(0, 65), 2)
        # Narrow unaligned slab crossing a 64B boundary: addr=60, len=10 -> bytes 60..69 -> 2 lines.
        self.assertEqual(rb.slab_cache_lines(60, 10), 2)
        self.assertAlmostEqual(10 / (64.0 * rb.slab_cache_lines(60, 10)), 10 / 128.0, places=9)
        # Single byte at offset 63 -> 1 line.
        self.assertEqual(rb.slab_cache_lines(63, 1), 1)
        # Two bytes at offset 63 -> 2 lines.
        self.assertEqual(rb.slab_cache_lines(63, 2), 2)

    def test_detect_scaling_knee_synthetic_curves(self) -> None:
        # 1. Pure linear scaling -> falls back to peak_threads (8).
        linear = [(1, 10.0), (2, 20.0), (4, 40.0), (8, 80.0)]
        self.assertEqual(rb.detect_scaling_knee(linear), 8)

        # 2. Zen 5 6t/8t saturation plateau: 1->2->4->6 strong, 6->8 tiny gain (< 0.15 elasticity).
        plateau = [(1, 11.0), (2, 21.5), (4, 40.0), (6, 52.0), (8, 53.5)]
        self.assertEqual(rb.detect_scaling_knee(plateau), 6)

        # 3. Post-8t SMT drop-off: gbps decreases from 8 -> 12 -> knee at 8.
        smt_drop = [(1, 10.0), (4, 38.0), (8, 54.0), (12, 49.0)]
        self.assertEqual(rb.detect_scaling_knee(smt_drop), 8)

        # 4. Uneven-step invariance: 1->2 (+80%, e=0.80), 2->6 (+160% over 200% threads, e=0.80), 6->8 (+3% over 33%, e=0.09).
        uneven = [(1, 10.0), (2, 18.0), (6, 46.8), (8, 48.2)]
        self.assertEqual(rb.detect_scaling_knee(uneven), 6)

        # 5. Single-point curve -> returns that thread count.
        self.assertEqual(rb.detect_scaling_knee([(4, 25.0)]), 4)

    def test_negative_cli_flags_fail_closed(self) -> None:
        for bad_args in (
            ["--profile", "quick", "--threads", "0", "--json"],
            ["--profile", "quick", "--nt", "0", "--json"],
            ["--profile", "quick", "--gu-fmt", "bogus", "--json"],
            ["--profile", "quick", "--down-fmt", "bogus", "--json"],
            ["--profile", "quick", "--iters", "0", "--json"],
            ["--profile", "quick", "--llc-bytes", "0", "--json"],
        ):
            self._run_wrapper(bad_args, expect_rc=1)


if __name__ == "__main__":
    unittest.main()
