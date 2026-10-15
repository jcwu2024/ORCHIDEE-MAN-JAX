"""Focused tests for the read-only CPU binding diagnostic helpers."""
import tempfile
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.dev.global_cpu_binding_diagnostic import (
    cpuset_mount,
    parse_cpus,
    read_cpuset_hierarchy,
    selection_plan,
)


def topology_records():
    """Four physical cores across two sockets, with SMT siblings on two cores."""
    return [
        {"logical_cpu": 0, "package_id": 0, "physical_core_id": 0},
        {"logical_cpu": 1, "package_id": 0, "physical_core_id": 1},
        {"logical_cpu": 2, "package_id": 1, "physical_core_id": 0},
        {"logical_cpu": 3, "package_id": 1, "physical_core_id": 1},
        {"logical_cpu": 4, "package_id": 0, "physical_core_id": 0},
        {"logical_cpu": 5, "package_id": 0, "physical_core_id": 1},
        {"logical_cpu": 6, "package_id": 0, "physical_core_id": 2},
    ]


def hierarchy(allocation_cpus="0-3", current_cpus="0-3"):
    return {
        "allocation": {
            "own_explicit_cpu_constraint": True,
            "effective_cpus_from_hierarchy": parse_cpus(allocation_cpus),
        },
        "step": {"path": "/job_123/step_0"},
        "current_effective_cpus": parse_cpus(current_cpus),
    }


class ParseCpusTests(unittest.TestCase):
    def test_parses_ranges_and_disjoint_values(self):
        self.assertEqual(parse_cpus("0-2,5,7-8"), {0, 1, 2, 5, 7, 8})

    def test_empty_list_is_empty(self):
        self.assertEqual(parse_cpus("  "), set())

    def test_rejects_malformed_and_reversed_ranges(self):
        for value in ("1,,2", "1-", "a", "3-1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_cpus(value)


class CpusetMountTests(unittest.TestCase):
    def test_resolves_v2_membership_with_mount_root_offset(self):
        mount = cpuset_mount(
            "0::/slurm/job_123/step_0\n",
            "36 25 0:32 /slurm /sys/fs/cgroup rw - cgroup2 cgroup rw\n",
        )
        self.assertEqual(mount["version"], 2)
        self.assertEqual(mount["mount_root"], "/slurm")
        self.assertEqual(mount["current_path"], str(Path("/sys/fs/cgroup") / "job_123" / "step_0"))

    def test_resolves_v1_and_unescapes_mountpoint_spaces(self):
        mount = cpuset_mount(
            "7:cpu,cpuset:/batch/job_123/step_2\n",
            "36 25 0:32 /batch /sys/fs/cgroup\\040jobs rw - cgroup cgroup rw,cpu,cpuset\n",
        )
        self.assertEqual(mount["version"], 1)
        self.assertEqual(mount["mount_point"], "/sys/fs/cgroup jobs")
        self.assertEqual(mount["current_path"],
                         str(Path("/sys/fs/cgroup jobs") / "job_123" / "step_2"))

    def test_rejects_membership_outside_mount_root(self):
        with self.assertRaises(RuntimeError):
            cpuset_mount(
                "0::/other/job_123/step_0\n",
                "36 25 0:32 /slurm /sys/fs/cgroup rw - cgroup2 cgroup rw\n",
            )


class CpusetHierarchyTests(unittest.TestCase):
    def test_tracks_own_masks_and_inherits_empty_masks_at_job_and_step_scope(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            mount = root / "cgroup"
            step = mount / "slurm" / "job_123" / "step_batch"
            step.mkdir(parents=True)
            files = {
                mount / "cpuset.cpus": "0-7\n",
                mount / "slurm" / "cpuset.cpus": "0-5\n",
                mount / "slurm" / "job_123" / "cpuset.cpus": "0-3\n",
                step / "cpuset.cpus": "\n",
            }
            for path, content in files.items():
                path.write_text(content)
            result = read_cpuset_hierarchy(
                {"mount_point": str(mount), "current_path": str(step)}, "123"
            )

        records = result["ancestors_current_to_mount"]
        self.assertEqual([Path(item["path"]).name for item in records],
                         ["step_batch", "job_123", "slurm", "cgroup"])
        self.assertFalse(records[0]["own_explicit_cpu_constraint"])
        self.assertTrue(records[1]["own_explicit_cpu_constraint"])
        self.assertEqual(records[0]["effective_cpus_from_hierarchy"], [0, 1, 2, 3])
        self.assertEqual(result["allocation"]["effective_cpus_from_hierarchy"], [0, 1, 2, 3])
        self.assertIs(result["step"], records[0])
        self.assertEqual(result["current_effective_cpus"], [0, 1, 2, 3])

    def test_does_not_accept_resolved_path_escape(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            mount = root / "cgroup"
            outside = root / "outside"
            outside.mkdir(parents=True)
            with self.assertRaises(RuntimeError):
                read_cpuset_hierarchy(
                    {"mount_point": str(mount), "current_path": str(outside)}, "123"
                )


class SelectionPlanTests(unittest.TestCase):
    def test_selects_exactly_four_distinct_physical_keys_across_sockets(self):
        plan = selection_plan(hierarchy(), 4, topology_records())
        self.assertEqual(plan["selected_cpus"], [0, 1, 2, 3])
        self.assertEqual(plan["physical_keys"], [[0, 0], [0, 1], [1, 0], [1, 1]])
        self.assertTrue(plan["allocation_membership_verified"])
        self.assertTrue(plan["current_cgroup_membership_verified"])

    def test_rejects_three_cores_even_when_smt_siblings_fill_four_cpus(self):
        data = hierarchy("0,1,2,4", "0,1,2,4")
        with self.assertRaisesRegex(RuntimeError, "exactly the declared"):
            selection_plan(data, 4, topology_records())

    def test_rejects_allocation_broader_than_declared_budget(self):
        with self.assertRaisesRegex(RuntimeError, "exactly the declared"):
            selection_plan(hierarchy("0-3,6", "0-3,6"), 4, topology_records())

    def test_rejects_step_that_excludes_one_of_the_four_cores(self):
        with self.assertRaisesRegex(RuntimeError, "cannot contain"):
            selection_plan(hierarchy("0-3", "0-2"), 4, topology_records())

    def test_rejects_unproven_allocation_constraint(self):
        data = hierarchy()
        data["allocation"]["own_explicit_cpu_constraint"] = False
        with self.assertRaisesRegex(RuntimeError, "no explicit CPU constraint"):
            selection_plan(data, 4, topology_records())

    def test_rejects_incomplete_topology_for_declared_masks(self):
        with self.assertRaisesRegex(RuntimeError, "incomplete topology"):
            selection_plan(hierarchy("0-3", "0-3"), 4, topology_records()[:3])

    def test_selection_stays_inside_allocation_and_current_mask_intersection(self):
        data = hierarchy("0-3", "0-5")
        plan = selection_plan(data, 4, topology_records())
        self.assertEqual(set(plan["selected_cpus"]), {0, 1, 2, 3})
        self.assertLessEqual(set(plan["selected_cpus"]),
                             parse_cpus("0-3") & parse_cpus("0-5"))


if __name__ == "__main__":
    unittest.main()
