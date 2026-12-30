#!/usr/bin/env python3
"""Immutability guard pinning SHA-256 hashes of all 16 frozen v0.1 published artifacts."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Exact SHA-256 hashes of all 16 frozen v0.1 files at baseline commit 3d0396dff97a1e550220552781e4eb0c471461c4.
FROZEN_V01_SHA256: dict[str, str] = {
    ".gitignore": "577e953fcd7ccf0bb009d9468ed0735194a2b0e092debb7ffe1e24c44ee4c725",
    "LICENSE": "ede151d4ac180c738ea1a2f629647135986920943c373dfdf4f717616b7adb7e",
    "assets/photon-architecture-dark.svg": "1b636ee58fceb464d52a4bf170f33fc2abd80ccdfaedca2e8390f6c18644a630",
    "assets/photon-architecture.svg": "fd693e6c3eba57c2fabfdeb9bea06b3916fee8b44f4a37b5ed2b378bfddcf48b",
    "benchmarks/RESULTS.md": "99bffc2224ae0e8dcdde1bd394423c132fc403fe173be05a2be64525dbdfbb5e",
    "configs/env.example.sh": "eaee63f15b01384c20a76d7617190c4ba419433b6e6af074991385a1105d92ff",
    "configs/maya-glm53-s24-fast.example.json": "445148ba070304a50ce95292dceb17d6ba2b6f2021629fc41564f87973e6d73b",
    "configs/maya-glm53-s24-lossless.example.json": "9a9f4c7a352340e3c68d93c2733b661d9c17f10549b859049b4f89cd5c169c21",
    "patches/maya-v1.1.83-glm53-photon.patch": "900fca075fbd5201584c2ee25551ec68879b837c8aaed17563b8960b86633e6d",
    "scripts/apply-patch.sh": "39c52dd80cb1c716c9d48dc6eb0454b158ab324eb97f0896a1db2f4cb317d569",
    "src/kernels/cpu/zen5_glm_iq.cpp": "5af48e09e306381a41effe7d0138810853503ba440d7ed28c6aeece853ad607c",
    "src/kernels/cpu/zen5_glm_iq.hpp": "7c77056c7c00b3f7a3804945fbab6867003355bb8d9f56ff64c928a8046fec14",
    "src/kernels/cpu/zen5_glm_iq_asm.S": "648254cefd1f29dcd8aeb2482697a30dac6faa52f710df0328afd35d1edf46e3",
    "tests/test_remediation_hygiene.py": "23c4325ca8f742df6e04090e25331b49ca85eb2ec2fcc46801f2dd5947821091",
    "tests/zen5_asm_parity_test.cpp": "707e36f3b7aa5b04224c5b153103a3b206069ff3795880b9b9ec3da84719de48",
    "tests/zen5_glm_iq_bench.cpp": "14656d03c5ddfc8d4ebac12f45081c5f813bd7469b643ae5767f0054da1e7619",
}


def verify_frozen_tree(root: Path, expected: dict[str, str] = FROZEN_V01_SHA256) -> list[str]:
    errors: list[str] = []
    for rel_path, expected_sha in sorted(expected.items()):
        file_path = root / rel_path
        if not file_path.is_file():
            errors.append(f"missing frozen file: {rel_path}")
            continue
        actual_sha = hashlib.sha256(file_path.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            errors.append(
                f"frozen file drift in {rel_path}: got {actual_sha}, expected {expected_sha}"
            )
    return errors


class PublishedArtifactGuardTests(unittest.TestCase):
    def test_exact_16_frozen_v01_files_unchanged(self) -> None:
        self.assertEqual(len(FROZEN_V01_SHA256), 16, "Expected exactly 16 frozen v0.1 files")
        errors = verify_frozen_tree(REPO_ROOT)
        self.assertEqual(errors, [], "\n".join(errors))

    def test_guard_detects_tampered_copy(self) -> None:
        with tempfile.TemporaryDirectory(prefix="photon-guard-neg-") as tmp:
            mirror = Path(tmp) / "repo"
            for rel_path in FROZEN_V01_SHA256:
                dst = mirror / rel_path
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(REPO_ROOT / rel_path, dst)
            self.assertEqual(verify_frozen_tree(mirror), [])

            # Mutate a single byte of benchmarks/RESULTS.md copy and verify fail-closed detection.
            target = mirror / "benchmarks/RESULTS.md"
            target.write_bytes(target.read_bytes() + b"\n")
            errors = verify_frozen_tree(mirror)
            self.assertEqual(len(errors), 1)
            self.assertIn("benchmarks/RESULTS.md", errors[0])

            # Delete a frozen file copy and verify missing-file detection.
            (mirror / "LICENSE").unlink()
            errors2 = verify_frozen_tree(mirror)
            self.assertEqual(len(errors2), 2)
            self.assertTrue(any("LICENSE" in e for e in errors2))


if __name__ == "__main__":
    unittest.main()
