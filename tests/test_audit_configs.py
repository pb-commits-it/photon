#!/usr/bin/env python3
"""Offline unit tests for scripts/audit_configs.py (5 positive + 9 negative classes + static-parse safety)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
AUDIT_SCRIPT = REPO_ROOT / "scripts" / "audit_configs.py"
FAST_CONFIG = REPO_ROOT / "configs" / "maya-glm53-s24-fast.example.json"
LOSSLESS_CONFIG = REPO_ROOT / "configs" / "maya-glm53-s24-lossless.example.json"
ENV_EXAMPLE = REPO_ROOT / "configs" / "env.example.sh"


def load_fast_base() -> dict:
    return json.loads(FAST_CONFIG.read_text(encoding="utf-8"))


class AuditConfigsTests(unittest.TestCase):
    def _run_audit(self, args: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(AUDIT_SCRIPT), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    def _write_profile(self, tmpdir: Path, name: str, data: dict | str) -> Path:
        p = tmpdir / name
        if isinstance(data, str):
            p.write_text(data, encoding="utf-8")
        else:
            p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return p

    # ---- Positive Test 1: Real repo configs + per-mode env.example.sh parity ----
    def test_pos1_real_repo_configs_and_env_parity(self) -> None:
        res = self._run_audit(
            ["--env-sh", str(ENV_EXAMPLE), "--json", str(FAST_CONFIG), str(LOSSLESS_CONFIG)]
        )
        self.assertEqual(res.returncode, 0, f"STDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}")
        doc = json.loads(res.stdout)
        self.assertEqual(doc["summary"]["total_errors"], 0)
        self.assertEqual(doc["summary"]["total_warnings"], 0)
        self.assertEqual(len(doc["profiles"]), 2)

    # ---- Positive Test 2: Valid hybrid profile with MAYA_GLM_DISK_SKIP_FROM=4 ----
    def test_pos2_valid_hybrid_profile(self) -> None:
        with tempfile.TemporaryDirectory(prefix="photon-cfg-pos2-") as tmp:
            cfg = load_fast_base()
            cfg["env"]["MAYA_GLM53_MODE"] = "hybrid"
            cfg["env"]["MAYA_GLM_DISK_SKIP_FROM"] = "4"
            p = self._write_profile(Path(tmp), "hybrid.json", cfg)
            res = self._run_audit(["--env-sh", str(ENV_EXAMPLE), "--json", str(p)])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            doc = json.loads(res.stdout)
            self.assertEqual(doc["summary"]["total_errors"], 0)
            self.assertEqual(doc["summary"]["total_warnings"], 0)

    # ---- Positive Test 3: Valid profile with explicit opt-in budget inputs passing ----
    def test_pos3_explicit_opt_in_budget_passes(self) -> None:
        res = self._run_audit(
            [
                "--dense-trunk-mib",
                "4800",
                "--kv-bytes-per-token",
                "16384",
                "--prefill-loan-mib",
                "492",
                "--ddr5-expert-tier-gb",
                "48.5",
                "--json",
                str(FAST_CONFIG),
            ]
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        doc = json.loads(res.stdout)
        self.assertEqual(doc["summary"]["total_errors"], 0)
        budget = doc["profiles"][0]["budget"]
        self.assertTrue(budget["enabled"])
        self.assertEqual(budget["inputs"]["dense_trunk_mib"]["source"], "explicit_cli")
        self.assertEqual(budget["inputs"]["ddr5_expert_tier_gb"]["source"], "explicit_cli")

    # ---- Positive Test 4: JSON output schema & explicit dual-unit (GB/GiB/MiB/MB) ----
    def test_pos4_json_schema_and_dual_units(self) -> None:
        res = self._run_audit(["--usable-vram-gib", "11.47", "--ram-gib", "64.0", "--json", str(FAST_CONFIG)])
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        doc = json.loads(res.stdout)
        self.assertEqual(doc["schema_version"], "photon.config_audit.v1")
        host = doc["host_limits"]
        self.assertAlmostEqual(host["usable_vram"]["gib"], 11.47, places=4)
        self.assertAlmostEqual(host["usable_vram"]["mib"], 11.47 * 1024.0, places=2)
        self.assertAlmostEqual(host["usable_vram"]["gb"], (11.47 * (1024**3)) / (1000**3), places=3)
        self.assertAlmostEqual(host["usable_vram"]["mb"], (11.47 * (1024**3)) / (1000**2), places=2)
        self.assertAlmostEqual(host["ram"]["gib"], 64.0, places=4)
        self.assertAlmostEqual(host["ram"]["mib"], 65536.0, places=2)
        self.assertAlmostEqual(host["ram"]["gb"], (64.0 * (1024**3)) / (1000**3), places=3)

    # ---- Positive Test 5: Runtime-aligned warning cases + escalation flags ----
    def test_pos5_runtime_warnings_and_escalation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="photon-cfg-pos5-") as tmp:
            cfg = load_fast_base()
            cfg["env"]["MAYA_POOL_MWAITX"] = "300000"
            cfg["env"]["MAYA_NVME_RUN_MAX_C"] = "0"
            cfg["env"]["MAYA_NO_IQ512"] = "0"
            p = self._write_profile(Path(tmp), "warn.json", cfg)

            # Default: rc=0, zero errors, 3 warnings.
            res_ok = self._run_audit(["--json", str(p)])
            self.assertEqual(res_ok.returncode, 0, res_ok.stdout + res_ok.stderr)
            doc = json.loads(res_ok.stdout)
            self.assertEqual(doc["summary"]["total_errors"], 0)
            warn_rules = [f["rule"] for f in doc["profiles"][0]["warnings"]]
            self.assertIn("CFG-THERMAL-DISABLED", warn_rules)
            self.assertEqual(warn_rules.count("CFG-KERNEL"), 2)

            # --warnings-as-errors -> rc=1
            res_werr = self._run_audit(["--warnings-as-errors", "--json", str(p)])
            self.assertEqual(res_werr.returncode, 1)

            # --require-thermal-pacing -> rc=1 with CFG-THERMAL-DISABLED promoted to error
            res_th = self._run_audit(["--require-thermal-pacing", "--json", str(p)])
            self.assertEqual(res_th.returncode, 1)
            doc_th = json.loads(res_th.stdout)
            err_rules = [f["rule"] for f in doc_th["profiles"][0]["errors"]]
            self.assertIn("CFG-THERMAL-DISABLED", err_rules)

    # ---- Static-parse safety (F7): --env-sh must NEVER be executed ----
    def test_static_env_parser_never_executes_shell(self) -> None:
        with tempfile.TemporaryDirectory(prefix="photon-cfg-f7-") as tmp:
            td = Path(tmp)
            canary = td / "should_not_exist"
            env_file = td / "untrusted_env.sh"
            env_file.write_text(
                f"#!/bin/sh\n"
                f"touch {canary}\n"
                f"export MAYA_GLM_RAM_HEADROOM_GB=6.0\n"
                f"export MAYA_GLM_PREFILL_KEEP=11\n"
                f"export MAYA_GLM_LATE_MB=192\n"
                f"export MAYA_GLM_WARM_SEQ=1\n"
                f"export MAYA_NVME_WARM_MAX_C=71.5\n"
                f"export MAYA_NVME_RUN_MAX_C=72.5\n"
                f"export MAYA_SOFT_PACE_NVME_C=72.0\n"
                f'if [ "$MODE" = "fast" ]; then\n'
                f"    export MAYA_GLM_DISK_SKIP_FROM=0\n"
                f"fi\n",
                encoding="utf-8",
            )
            res = self._run_audit(["--env-sh", str(env_file), "--json", str(FAST_CONFIG)])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertFalse(canary.exists(), "Static auditor MUST NOT execute --env-sh!")

    # ---- Negative Class 1: CFG-SCHEMA ----
    def test_neg1_schema_errors(self) -> None:
        with tempfile.TemporaryDirectory(prefix="photon-cfg-neg1-") as tmp:
            td = Path(tmp)
            bad_json = self._write_profile(td, "malformed.json", "{not valid json")
            res = self._run_audit(["--json", str(bad_json)])
            self.assertEqual(res.returncode, 1)
            self.assertIn("CFG-SCHEMA", [e["rule"] for e in json.loads(res.stdout)["profiles"][0]["errors"]])

            cfg_miss = load_fast_base()
            del cfg_miss["exe"]
            cfg_miss["port"] = 70000
            cfg_miss["sampling"]["top_p"] = 1.5
            cfg_miss["gpu"] = [0, 0]
            p = self._write_profile(td, "bad_schema.json", cfg_miss)
            res2 = self._run_audit(["--json", str(p)])
            self.assertEqual(res2.returncode, 1)
            errs = [e["rule"] for e in json.loads(res2.stdout)["profiles"][0]["errors"]]
            self.assertGreaterEqual(errs.count("CFG-SCHEMA"), 4)

    # ---- Negative Class 2: CFG-ARGS ----
    def test_neg2_args_kv_errors(self) -> None:
        with tempfile.TemporaryDirectory(prefix="photon-cfg-neg2-") as tmp:
            cfg = load_fast_base()
            cfg["args"] = [
                "--glm-pack", "/p",
                "--max-context", "16384",
                "--prefill", "32768",
                "--kv-streaming", "bogus",
                "--kv-resident", "20000",
                "--vram-reserve-mib", "450",
            ]
            p = self._write_profile(Path(tmp), "bad_args.json", cfg)
            res = self._run_audit(["--json", str(p)])
            self.assertEqual(res.returncode, 1)
            errs = [e["rule"] for e in json.loads(res.stdout)["profiles"][0]["errors"]]
            self.assertIn("CFG-ARGS", errs)
            self.assertGreaterEqual(errs.count("CFG-ARGS"), 2)

            # Also verify --kv-resident > --max-context with --kv-streaming on.
            cfg2 = load_fast_base()
            cfg2["args"] = [
                "--max-context", "16384",
                "--prefill", "512",
                "--kv-streaming", "on",
                "--kv-resident", "20480",
                "--vram-reserve-mib", "450",
            ]
            p2 = self._write_profile(Path(tmp), "bad_kv.json", cfg2)
            res2 = self._run_audit(["--json", str(p2)])
            self.assertEqual(res2.returncode, 1)
            self.assertIn("CFG-ARGS", [e["rule"] for e in json.loads(res2.stdout)["profiles"][0]["errors"]])

    # ---- Negative Class 3: CFG-MODE ----
    def test_neg3_mode_incoherence(self) -> None:
        with tempfile.TemporaryDirectory(prefix="photon-cfg-neg3-") as tmp:
            td = Path(tmp)
            # fast missing DISK_SKIP_FROM
            c1 = load_fast_base()
            del c1["env"]["MAYA_GLM_DISK_SKIP_FROM"]
            # lossless setting DISK_SKIP_FROM=0
            c2 = json.loads(LOSSLESS_CONFIG.read_text(encoding="utf-8"))
            c2["env"]["MAYA_GLM_DISK_SKIP_FROM"] = "0"
            # hybrid with DISK_SKIP_FROM=0
            c3 = load_fast_base()
            c3["env"]["MAYA_GLM53_MODE"] = "hybrid"
            c3["env"]["MAYA_GLM_DISK_SKIP_FROM"] = "0"

            for idx, c in enumerate((c1, c2, c3), start=1):
                p = self._write_profile(td, f"mode{idx}.json", c)
                res = self._run_audit(["--json", str(p)])
                self.assertEqual(res.returncode, 1)
                errs = [e["rule"] for e in json.loads(res.stdout)["profiles"][0]["errors"]]
                self.assertIn("CFG-MODE", errs)

    # ---- Negative Class 4: CFG-ENV-PARITY ----
    def test_neg4_env_parity_mismatch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="photon-cfg-neg4-") as tmp:
            cfg = load_fast_base()
            cfg["env"]["MAYA_GLM_LATE_MB"] = "256"
            p = self._write_profile(Path(tmp), "parity.json", cfg)
            res = self._run_audit(["--env-sh", str(ENV_EXAMPLE), "--json", str(p)])
            self.assertEqual(res.returncode, 1)
            errs = [e["rule"] for e in json.loads(res.stdout)["profiles"][0]["errors"]]
            self.assertIn("CFG-ENV-PARITY", errs)

    # ---- Negative Class 5: CFG-MEMORY ----
    def test_neg5_memory_reserve_headroom_overflow(self) -> None:
        with tempfile.TemporaryDirectory(prefix="photon-cfg-neg5-") as tmp:
            cfg = load_fast_base()
            idx = cfg["args"].index("--vram-reserve-mib")
            cfg["args"][idx + 1] = "15000"
            cfg["env"]["MAYA_GLM_RAM_HEADROOM_GB"] = "70.0"
            cfg["env"]["MAYA_GLM_PREFILL_KEEP"] = "-1"
            p = self._write_profile(Path(tmp), "mem.json", cfg)
            res = self._run_audit(["--json", str(p)])
            self.assertEqual(res.returncode, 1)
            errs = [e["rule"] for e in json.loads(res.stdout)["profiles"][0]["errors"]]
            self.assertGreaterEqual(errs.count("CFG-MEMORY"), 3)

    # ---- Negative Class 6: CFG-BUDGET ----
    def test_neg6_budget_spec_and_cli_overflow(self) -> None:
        with tempfile.TemporaryDirectory(prefix="photon-cfg-neg6-") as tmp:
            spec = Path(tmp) / "budget.json"
            spec.write_text(
                json.dumps(
                    {
                        "dense_trunk_mib": 10000.0,
                        "kv_bytes_per_token": 65536.0,
                        "prefill_loan_mib": 1000.0,
                        "ddr5_expert_tier_gb": 60.0,
                    }
                ),
                encoding="utf-8",
            )
            res = self._run_audit(["--budget-spec", str(spec), "--json", str(FAST_CONFIG)])
            self.assertEqual(res.returncode, 1)
            doc = json.loads(res.stdout)
            errs = [e["rule"] for e in doc["profiles"][0]["errors"]]
            self.assertGreaterEqual(errs.count("CFG-BUDGET"), 2)
            self.assertEqual(doc["profiles"][0]["budget"]["inputs"]["dense_trunk_mib"]["source"], "user_budget_spec")

    # ---- Negative Class 7: CFG-THERMAL ----
    def test_neg7_thermal_inversion_and_unsafe_cap(self) -> None:
        with tempfile.TemporaryDirectory(prefix="photon-cfg-neg7-") as tmp:
            td = Path(tmp)
            c1 = load_fast_base()
            c1["env"]["MAYA_NVME_WARM_MAX_C"] = "75.0"
            c1["env"]["MAYA_NVME_RUN_MAX_C"] = "72.5"
            p1 = self._write_profile(td, "th1.json", c1)
            res1 = self._run_audit(["--json", str(p1)])
            self.assertEqual(res1.returncode, 1)
            self.assertIn("CFG-THERMAL", [e["rule"] for e in json.loads(res1.stdout)["profiles"][0]["errors"]])

            c2 = load_fast_base()
            c2["env"]["MAYA_NVME_RUN_MAX_C"] = "85.0"
            p2 = self._write_profile(td, "th2.json", c2)
            res2 = self._run_audit(["--json", str(p2)])
            self.assertEqual(res2.returncode, 1)
            self.assertIn("CFG-THERMAL", [e["rule"] for e in json.loads(res2.stdout)["profiles"][0]["errors"]])

    # ---- Negative Class 8: CFG-KERNEL ----
    def test_neg8_kernel_knobs_invalid(self) -> None:
        with tempfile.TemporaryDirectory(prefix="photon-cfg-neg8-") as tmp:
            cfg = load_fast_base()
            cfg["env"]["MAYA_IQ_PREFETCH"] = "-64"
            cfg["env"]["MAYA_POOL_MWAITX"] = "abc"
            cfg["env"]["MAYA_GLM_CPU_MT"] = "2"
            p = self._write_profile(Path(tmp), "kern.json", cfg)
            res = self._run_audit(["--json", str(p)])
            self.assertEqual(res.returncode, 1)
            errs = [e["rule"] for e in json.loads(res.stdout)["profiles"][0]["errors"]]
            self.assertGreaterEqual(errs.count("CFG-KERNEL"), 3)

    # ---- Negative Class 9: Mutually exclusive unit flags -> rc=2 ----
    def test_neg9_mutually_exclusive_unit_flags_rc2(self) -> None:
        res = self._run_audit(
            ["--usable-vram-gb", "11.47", "--usable-vram-gib", "11.47", str(FAST_CONFIG)]
        )
        self.assertEqual(res.returncode, 2)
        self.assertIn("not allowed with argument", res.stderr)

        res2 = self._run_audit(["--ram-gb", "64", "--ram-gib", "64", str(FAST_CONFIG)])
        self.assertEqual(res2.returncode, 2)
        self.assertIn("not allowed with argument", res2.stderr)


if __name__ == "__main__":
    unittest.main()
