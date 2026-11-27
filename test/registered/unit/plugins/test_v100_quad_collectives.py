"""Unit tests for V100 two-quad NVLink + striped PCIe collectives."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

with patch.object(
    sys, "path", [str(Path(__file__).resolve().parents[4] / "v100_plus"), *sys.path]
):
    from sglang_v100_plus import quad_collectives


class TestV100QuadCollectives(CustomTestCase):
    def test_quad_stripes_partition_unaligned_messages(self):
        """Remainders must neither disappear nor acquire a second writer."""
        for bridges in (3, 4):
            for count in (32768, 49152, 49153, 49167, 6291456):
                with self.subTest(bridges=bridges, count=count):
                    owners = torch.zeros(count, dtype=torch.int8)
                    for slot in range(bridges):
                        start, stop = quad_collectives.stripe_bounds(
                            count, slot, bridges
                        )
                        self.assertEqual(start % 16, 0)
                        owners[start:stop] += 1
                    self.assertTrue(bool((owners == 1).all()))

    def test_bridges_select_all_full_speed_endpoints_and_skip_slow_links(self):
        """Use all four bridges at uniform Gen3 speed, or drop degraded endpoints."""
        records = [
            dict(
                bus=f"gpu-{r}",
                peers={f"gpu-{p}" for p in range(r // 4 * 4, r // 4 * 4 + 4)},
                pcie_bw=7880,
            )
            for r in range(8)
        ]
        self.assertEqual(
            quad_collectives.bridge_plan(records),
            [(0, 4), (1, 5), (2, 6), (3, 7)],
        )
        records[2]["pcie_bw"] = 2000
        records[7]["pcie_bw"] = 2000
        plan = quad_collectives.bridge_plan(records)
        self.assertEqual(len(plan), 3)
        self.assertEqual({r for pair in plan for r in pair}, {0, 1, 3, 4, 5, 6})
        records[0]["peers"].remove("gpu-3")
        with self.assertRaisesRegex(ValueError, "complete NVLink"):
            quad_collectives.bridge_plan(records)


if __name__ == "__main__":
    unittest.main()
