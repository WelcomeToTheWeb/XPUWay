# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/cpu_affinity.py: the replicas' core sets on a uniform and on a hybrid CPU (a fake /sys)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from serve.cpu_affinity import partition_cpu_sets


def fake_sys(root: Path, cores: list[tuple[int, int]]) -> None:
    """cores: (threads, max kHz) per physical core, CPUs numbered in order."""
    cpu = 0
    for core_id, (threads, khz) in enumerate(cores):
        for _ in range(threads):
            d = root / "devices/system/cpu" / f"cpu{cpu}"
            (d / "topology").mkdir(parents=True)
            (d / "cpufreq").mkdir()
            (d / "topology/physical_package_id").write_text("0")
            (d / "topology/core_id").write_text(str(core_id))
            (d / "cpufreq/cpuinfo_max_freq").write_text(str(khz))
            cpu += 1


class PartitionTest(unittest.TestCase):
    def test_uniform_cores_stay_contiguous(self):
        with tempfile.TemporaryDirectory() as t:
            fake_sys(Path(t), [(2, 4000000)] * 4)
            self.assertEqual(partition_cpu_sets(2, set(range(8)), sys_root=Path(t)), [[0, 1, 2, 3], [4, 5, 6, 7]])

    def test_hybrid_cores_are_shared_out(self):
        # 4 two-thread performance cores, then 4 one-thread efficiency cores
        with tempfile.TemporaryDirectory() as t:
            fake_sys(Path(t), [(2, 5500000)] * 4 + [(1, 4300000)] * 4)
            a, b = partition_cpu_sets(2, set(range(12)), sys_root=Path(t))
            self.assertEqual(a, [0, 1, 4, 5, 8, 10])
            self.assertEqual(b, [2, 3, 6, 7, 9, 11])

    def test_no_cpufreq_falls_back_to_core_order(self):
        with tempfile.TemporaryDirectory() as t:
            fake_sys(Path(t), [(1, 0)] * 4)
            self.assertEqual(partition_cpu_sets(2, set(range(4)), sys_root=Path(t)), [[0, 1], [2, 3]])


if __name__ == "__main__":
    unittest.main()
