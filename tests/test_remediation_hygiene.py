#!/usr/bin/env python3
"""Offline repository hygiene, ISA attribution, config, benchmark, and SVG checks."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SVG_NS = "http://www.w3.org/2000/svg"
MAYA_PIN = "810e54edb20b0e547173b6cfbc40ad0c04fb59e0"


def read_text(rel_path: str) -> str:
    return (REPO_ROOT / rel_path).read_text(encoding="utf-8")


def is_git_checkout(root: Path = REPO_ROOT) -> bool:
    if shutil.which("git") is None:
        return False
    probe = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--is-inside-work-tree"],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0 or probe.stdout.strip() != "true":
        return False
    top = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    if top.returncode != 0:
        return False
    return Path(top.stdout.strip()).resolve() == root.resolve()


def repo_files(root: Path = REPO_ROOT) -> list[Path]:
    if is_git_checkout(root):
        out = subprocess.check_output(
            ["git", "-C", str(root), "ls-files", "-z"],
            text=True,
        )
        return sorted(root / p for p in out.split("\x00") if p)

    excluded_dirs = {".git", "__pycache__"}
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in excluded_dirs)
        for name in sorted(filenames):
            if name.endswith(".pyc"):
                continue
            p = Path(dirpath) / name
            if p.is_file():
                files.append(p)
    return files


def strip_theme_differences(svg_text: str) -> str:
    """Normalize light/dark theme color & opacity tokens to check structural parity."""
    normalized = re.sub(r"#[0-9A-Fa-f]{6}\b", "#COLOR", svg_text)
    normalized = re.sub(r'stroke-opacity="0\.(13|14|26|28)"', 'stroke-opacity="OP"', normalized)
    return normalized


class PhotonHygieneTests(unittest.TestCase):
    def test_no_github_actions(self) -> None:
        self.assertFalse(
            (REPO_ROOT / ".github").exists(),
            ".github directory must be removed",
        )
        self.assertFalse(
            (REPO_ROOT / ".github" / "workflows" / "ci.yml").exists(),
            ".github/workflows/ci.yml must be removed",
        )
        verify_script = REPO_ROOT / "scripts" / "verify.sh"
        self.assertTrue(verify_script.is_file(), "scripts/verify.sh must exist")
        self.assertTrue(
            os.access(verify_script, os.X_OK),
            "scripts/verify.sh must be executable",
        )
        self.assertTrue(
            (REPO_ROOT / "tests" / "zen5_asm_parity_test.cpp").is_file(),
            "tests/zen5_asm_parity_test.cpp must exist",
        )

    def test_asm_no_vbmi_and_doc_attribution(self) -> None:
        asm_src = REPO_ROOT / "src" / "kernels" / "cpu" / "zen5_glm_iq_asm.S"
        with tempfile.TemporaryDirectory(prefix="photon-asm-check-") as tmp:
            obj = Path(tmp) / "zen5_glm_iq_asm.o"
            subprocess.run(
                [
                    "gcc",
                    "-c",
                    "-x",
                    "assembler-with-cpp",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-o",
                    str(obj),
                    str(asm_src),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            sections = subprocess.check_output(
                ["readelf", "-S", "-W", str(obj)],
                text=True,
            )
            self.assertNotRegex(
                sections,
                re.compile(r"init_array", re.IGNORECASE),
                "zen5_glm_iq_asm.o must not contain .init_array sections",
            )
            gnu_stack = re.search(
                r"^\s*\[\s*\d+\]\s+\.note\.GNU-stack\s+PROGBITS\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+([A-Za-z]*)\s+\d+\s+\d+\s+\d+\s*$",
                sections,
                re.MULTILINE,
            )
            self.assertIsNotNone(
                gnu_stack,
                "zen5_glm_iq_asm.o must declare a .note.GNU-stack PROGBITS section",
            )
            self.assertNotIn(
                "X",
                gnu_stack.group(1).upper() if gnu_stack else "",
                "zen5_glm_iq_asm.o .note.GNU-stack section must be non-executable",
            )

            disasm = subprocess.check_output(
                ["objdump", "-d", "-M", "intel", "--no-show-raw-insn", str(obj)],
                text=True,
            )
            for mnemonic in ("vpdpwssd", "vpmaddubsw", "vpblendmb", "vfmadd231ps"):
                self.assertRegex(
                    disasm,
                    re.compile(rf"\b{mnemonic}\b", re.IGNORECASE),
                    f"Expected {mnemonic} in zen5_glm_iq_asm.S disassembly",
                )
            self.assertNotRegex(
                disasm,
                re.compile(r"\b(vpermb|vpermi2b|vpermt2b|vpmultishiftqb)\b", re.IGNORECASE),
                "zen5_glm_iq_asm.S must contain zero AVX-512 VBMI instructions",
            )

        readme = read_text("README.md")
        results = read_text("benchmarks/RESULTS.md")
        svg_light = read_text("assets/photon-architecture.svg")
        svg_dark = read_text("assets/photon-architecture-dark.svg")

        # Reject misattribution of VBMI, K=1, or zero-spill claims in docs and SVGs.
        reg_res_phrase = "register" + "-resident"
        misattribution_patterns = [
            r"VBMI/VNNI assembly",
            r"Zen 5 ASM \+ 2-Plane VBMI",
            r"Hand-written Zen 5 ASM:\s*</tspan>\s*2-plane VBMI",
            r"ZEN 5 AVX-512 ASM\s*·\s*MAYA-S24",
            r"Zen 5 AVX-512 Assembly Microbenchmarks",
            r"Hand-written Zen 5 AVX-512 VBMI/VNNI assembly kernels",
            reg_res_phrase,
        ]
        for label, content in (
            ("README.md", readme),
            ("benchmarks/RESULTS.md", results),
            ("assets/photon-architecture.svg", svg_light),
            ("assets/photon-architecture-dark.svg", svg_dark),
        ):
            for pat in misattribution_patterns:
                self.assertNotRegex(
                    content,
                    re.compile(pat, re.IGNORECASE),
                    f"{label} contains inaccurate kernel attribution ({pat})",
                )

        # Positive attribution checks matching actual dispatch in zen5_glm_iq.cpp.
        self.assertIn("`src/kernels/cpu/zen5_glm_iq.cpp` + `src/kernels/cpu/zen5_glm_iq_asm.S`", readme)
        self.assertIn("`K=1`/`K=2`", readme)
        self.assertIn("`nt >= 3`", readme)
        self.assertIn("no superblock buffer or `.S` call", readme)
        self.assertIn("direct C++ AVX-512 VBMI/VNNI intrinsics without calling `.S`", readme)
        self.assertIn("## 2. Zen 5 AVX-512 Kernel Microbenchmarks (`0.000 ULP`)", results)
        self.assertIn("| Zen 5 AVX-512 Kernel |", results)
        self.assertIn("`K=1` (`nt = 1..2`)", results)
        self.assertIn("`K=5` (`nt >= 3`)", results)
        self.assertIn("no superblock buffer or `.S` call", results)
        for label, svg in (
            ("assets/photon-architecture.svg", svg_light),
            ("assets/photon-architecture-dark.svg", svg_dark),
        ):
            self.assertIn("C++ VBMI/VNNI (K≤2) + VNNI ASM", svg, label)
            self.assertIn("ZEN 5 AVX-512 KERNELS · MAYA-S24", svg, label)
            self.assertIn("K=1: C++ VBMI/VNNI · K=5: +VNNI ASM", svg, label)

    def test_speedup_cells_reconciled(self) -> None:
        results = read_text("benchmarks/RESULTS.md")
        readme = read_text("README.md")
        svg_light = read_text("assets/photon-architecture.svg")
        svg_dark = read_text("assets/photon-architecture-dark.svg")

        # All 6 released microbenchmark rows remain verbatim.
        expected_rows = [
            "| `K=1` decode (`IQ2_XXS` + `IQ2_S`) | `1t` | `1,050 µs` | **`638 µs`** | **`+64.6%`** | `11.05 GB/s` |",
            "| `K=1` decode (`IQ2_XXS` + `IQ2_S`) | `6t` | `208 µs` | **`136 µs`** | **`+49.6%`** | `51.65 GB/s` |",
            "| `K=1` decode (`IQ2_XXS` + `IQ2_S`) | `8t` | `164 µs` | **`128 µs`** | **`+28.1%`** | **`54.84 GB/s`** (GMI3 ceiling) |",
            "| `K=5` speculative verify (`IQ2_XXS` + `IQ2_S`) | `1t` | `1,819 µs` | **`1,255 µs`** | **`+44.9%`** | `5.59 GB/s` |",
            "| `K=5` speculative verify (`IQ2_XXS` + `IQ2_S`) | `6t` | `362 µs` | **`251 µs`** | **`+45.4%`** | `27.93 GB/s` |",
            "| `K=5` speculative verify (`IQ2_XXS` + `IQ2_S`) | `8t` | `299 µs` | **`211 µs`** | **`+37.8%`** | `33.29 GB/s` |",
        ]
        for row in expected_rows:
            self.assertIn(row, results, f"Released benchmark row altered: {row}")

        # Footnote neutrally notes direct integer us ratios without falsely attributing deltas to rounding.
        for ratio in ("+52.9%", "+44.2%", "+41.7%"):
            self.assertIn(
                ratio,
                results,
                f"benchmarks/RESULTS.md missing reconciliation footnote ratio {ratio}",
            )
        self.assertIn("preserves the originally published percentage figures verbatim", results)
        self.assertNotIn("rounding differences", results.lower())
        self.assertNotIn("integer-rounded", results.lower())

        # Core released figures remain verbatim in README and both SVGs.
        for token in ("54.8 GB/s", "+64.6%", "+28.1%", "+37.8%", "290 tok/s", "256 tok/s", "25.8 tok/s", "21.8 tok/s"):
            self.assertIn(token, readme)
        for svg in (svg_light, svg_dark):
            for token in ("54.84 GB/s (+28.1%)", "51.65 GB/s (+49.6%)", "33.29 GB/s (+37.8%)", "11.05 GB/s (+64.6%)"):
                self.assertIn(token, svg)

    def test_fast_and_lossless_configs_distinct(self) -> None:
        fast_path = REPO_ROOT / "configs" / "maya-glm53-s24-fast.example.json"
        lossless_path = REPO_ROOT / "configs" / "maya-glm53-s24-lossless.example.json"
        fast_bytes = fast_path.read_bytes()
        lossless_bytes = lossless_path.read_bytes()

        self.assertNotEqual(
            hashlib.sha256(fast_bytes).hexdigest(),
            hashlib.sha256(lossless_bytes).hexdigest(),
            "fast and lossless JSON config templates must not be byte-identical",
        )

        fast = json.loads(fast_bytes.decode("utf-8"))
        lossless = json.loads(lossless_bytes.decode("utf-8"))

        self.assertIn("env", fast)
        self.assertIn("env", lossless)
        self.assertIsInstance(fast["env"], dict)
        self.assertIsInstance(lossless["env"], dict)

        self.assertEqual(fast["env"].get("MAYA_GLM53_MODE"), "fast")
        self.assertEqual(fast["env"].get("MAYA_GLM_DISK_SKIP_FROM"), "0")
        self.assertEqual(lossless["env"].get("MAYA_GLM53_MODE"), "lossless")
        self.assertNotIn("MAYA_GLM_DISK_SKIP_FROM", lossless["env"])

        self.assertNotEqual(fast.get("log"), lossless.get("log"))
        self.assertTrue(str(fast.get("log", "")).endswith("engine-128k-fast.log"))
        self.assertTrue(str(lossless.get("log", "")).endswith("engine-128k-lossless.log"))

        env_sh = read_text("configs/env.example.sh")
        shared_knobs = {
            "MAYA_GLM_RAM_HEADROOM_GB": "6.0",
            "MAYA_GLM_PREFILL_KEEP": "11",
            "MAYA_GLM_LATE_MB": "192",
            "MAYA_GLM_WARM_SEQ": "1",
            "MAYA_NVME_WARM_MAX_C": "71.5",
            "MAYA_NVME_RUN_MAX_C": "72.5",
            "MAYA_SOFT_PACE_NVME_C": "72.0",
        }
        for key, val in shared_knobs.items():
            self.assertIn(f"export {key}={val}", env_sh)
            self.assertEqual(fast["env"].get(key), val, f"fast env mismatch for {key}")
            self.assertEqual(lossless["env"].get(key), val, f"lossless env mismatch for {key}")

    def test_no_unbiased_overclaim(self) -> None:
        word_re = re.compile(r"\bunbiased\b", re.IGNORECASE)
        for rel in (
            "README.md",
            "benchmarks/RESULTS.md",
            "configs/env.example.sh",
            "assets/photon-architecture.svg",
            "assets/photon-architecture-dark.svg",
        ):
            self.assertIsNone(
                word_re.search(read_text(rel)),
                f"{rel} must not describe deterministic cold-expert skipping as 'unbiased'",
            )

        readme = read_text("README.md")
        results = read_text("benchmarks/RESULTS.md")
        self.assertIn("approximate routing tradeoff", readme)
        self.assertIn("approximate-vs-exact routing tradeoff", results)

    def test_bench_header_not_verifier(self) -> None:
        lines = read_text("tests/zen5_glm_iq_bench.cpp").splitlines()[:5]
        header = "\n".join(lines)
        self.assertNotRegex(
            header,
            re.compile(r"0-ULP verifier|parity verifier", re.IGNORECASE),
            "tests/zen5_glm_iq_bench.cpp header must not claim to be a verifier",
        )
        self.assertIn("throughput microbenchmark", lines[0])

    def test_svg_xml_no_cdn_and_content_hygiene(self) -> None:
        svg_light = read_text("assets/photon-architecture.svg")
        svg_dark = read_text("assets/photon-architecture-dark.svg")

        # Valid XML and identical structure across light and dark variants.
        root_light = ET.fromstring(svg_light)
        root_dark = ET.fromstring(svg_dark)
        self.assertEqual(root_light.tag, f"{{{SVG_NS}}}svg")
        self.assertEqual(root_dark.tag, f"{{{SVG_NS}}}svg")
        self.assertEqual(
            len(svg_light.splitlines()),
            len(svg_dark.splitlines()),
            "Light and dark SVGs must have identical line count",
        )
        self.assertEqual(
            strip_theme_differences(svg_light),
            strip_theme_differences(svg_dark),
            "Light and dark SVGs must differ only in theme colors/opacities",
        )

        # Revision bump and CSS-hint-only font notice, zero external fetches or embedded fonts.
        forbidden_svg = re.compile(
            r"@import|@font-face|xlink:href|data:font|\.(woff2?|ttf|otf)\b",
            re.IGNORECASE,
        )
        url_re = re.compile(r"https?://[^\s\"'<>]+", re.IGNORECASE)
        for label, svg in (
            ("assets/photon-architecture.svg", svg_light),
            ("assets/photon-architecture-dark.svg", svg_dark),
        ):
            self.assertIn(">REV B<", svg, f"{label} must be bumped to REV B")
            self.assertIn("CSS hints only", svg, f"{label} missing CSS-hint-only font comment")
            self.assertIsNone(forbidden_svg.search(svg), f"{label} has forbidden font/CDN token")
            urls = [u for u in url_re.findall(svg) if u != SVG_NS]
            self.assertEqual(urls, [], f"{label} contains external URLs: {urls}")

        # Negative content hygiene scan across all repository files (git ls-files or filesystem walk).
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
        files = repo_files()
        self.assertGreater(len(files), 0, "Expected non-empty repository file list")
        for path in files:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            m = token_re.search(text)
            self.assertIsNone(
                m,
                f"Disallowed token matched in {path.relative_to(REPO_ROOT)}: {m.group(0) if m else ''}",
            )

    def test_verify_sh_works_on_git_archive_export(self) -> None:
        if os.environ.get("PHOTON_VERIFY_SUBPROCESS") == "1" or not is_git_checkout():
            self.skipTest("git archive export check runs only at top level inside a git checkout")

        with tempfile.TemporaryDirectory(prefix="photon-archive-export-") as tmp:
            export_dir = Path(tmp) / "export"
            export_dir.mkdir()
            archive_tar = Path(tmp) / "head.tar"
            subprocess.run(
                ["git", "-C", str(REPO_ROOT), "archive", "--format=tar", "-o", str(archive_tar), "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                ["tar", "-xf", str(archive_tar), "-C", str(export_dir)],
                check=True,
                capture_output=True,
                text=True,
            )
            archive_tar.unlink()

            self.assertFalse((export_dir / ".git").exists(), "git archive export must not contain .git")

            child_env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "REQUIRE_GIT")
            }
            child_env["PHOTON_VERIFY_SUBPROCESS"] = "1"

            res = subprocess.run(
                [str(export_dir / "scripts" / "verify.sh")],
                cwd=str(export_dir),
                env=child_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                res.returncode,
                0,
                f"scripts/verify.sh failed on git archive HEAD export (rc={res.returncode}):\n"
                f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
            )
            self.assertIn("SKIP (not a git checkout)", res.stdout)
            self.assertIn("ALL OFFLINE VERIFICATION GATES PASSED", res.stdout)

            # REQUIRE_GIT=1 must fail closed on a .git-less export.
            req_env = dict(child_env)
            req_env["REQUIRE_GIT"] = "1"
            req_res = subprocess.run(
                [str(export_dir / "scripts" / "verify.sh")],
                cwd=str(export_dir),
                env=req_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(
                req_res.returncode,
                0,
                "scripts/verify.sh with REQUIRE_GIT=1 must fail closed on a .git-less export",
            )

            # Gate 1 filesystem content hygiene must still fail closed on a .git-less export.
            canary = export_dir / "hygiene_probe.txt"
            canary.write_text("".join(["at", "las"]) + "\n", encoding="utf-8")
            hyg_res = subprocess.run(
                [str(export_dir / "scripts" / "verify.sh")],
                cwd=str(export_dir),
                env=child_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(
                hyg_res.returncode,
                0,
                "scripts/verify.sh Gate 1 content hygiene must fail closed on a .git-less export",
            )

    def test_gate5_fails_closed_without_pinned_maya_commit(self) -> None:
        if os.environ.get("PHOTON_VERIFY_SUBPROCESS") == "1" or shutil.which("git") is None:
            self.skipTest("Gate 5 pin check runs only at top level when git is available")

        with tempfile.TemporaryDirectory(prefix="photon-fake-maya-") as tmp:
            fake_maya = Path(tmp) / "fake-maya"
            fake_maya.mkdir()
            subprocess.run(
                ["git", "-C", str(fake_maya), "-c", "init.defaultBranch=main", "init"],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(fake_maya),
                    "-c",
                    "commit.gpgsign=false",
                    "-c",
                    "user.name=Test",
                    "-c",
                    "user.email=test@example.com",
                    "commit",
                    "--allow-empty",
                    "-m",
                    "init",
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            child_env = dict(os.environ)
            child_env["PHOTON_VERIFY_SUBPROCESS"] = "1"
            res = subprocess.run(
                [str(REPO_ROOT / "scripts" / "verify.sh"), "--maya-dir", str(fake_maya)],
                cwd=str(REPO_ROOT),
                env=child_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(
                res.returncode,
                0,
                "Gate 5 must fail closed when --maya-dir lacks pinned upstream commit",
            )
            self.assertIn(
                MAYA_PIN,
                res.stderr,
                f"Expected Gate 5 stderr to report missing pinned commit {MAYA_PIN}; got:\n{res.stderr}",
            )


if __name__ == "__main__":
    unittest.main()
