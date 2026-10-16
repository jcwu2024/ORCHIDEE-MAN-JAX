"""Synthetic Slurm/topology admission tests for the CPU48 protocol."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.dev.global_cpu48_protocol import admit_rank, validate_admissions  # noqa: E402


def write_topology(root, keys):
    for logical, (package, core) in enumerate(keys):
        topology = root / f"cpu{logical}" / "topology"
        topology.mkdir(parents=True)
        (topology / "physical_package_id").write_text(f"{package}\n")
        (topology / "core_id").write_text(f"{core}\n")
        siblings = [str(index) for index, key in enumerate(keys) if key == (package, core)]
        (topology / "thread_siblings_list").write_text(",".join(siblings) + "\n")


def admission_env(rank=0):
    return {
        "SLURM_JOB_ID": "123456",
        "SLURM_JOB_PARTITION": "cnall",
        "SLURM_NTASKS": "12",
        "SLURM_JOB_NUM_NODES": "12",
        "SLURM_CPUS_PER_TASK": "4",
        "SLURM_LOCALID": "0",
        "SLURM_PROCID": str(rank),
        "SLURM_JOB_GPUS": "",
        "SLURM_STEP_GPUS": "",
        "ORCHJAX_PARENT_CPU_COUNT": "48",
        "ORCHJAX_SLURM_ALLOC_CPUS": "48",
        "ORCHJAX_SLURM_ALLOC_NODES": "12",
        "ORCHJAX_SLURM_ALLOC_TRES": "cpu=48,billing=48,node=12",
        "ORCHJAX_SLURM_ALLOC_TRES_SOURCE": "AllocTRES",
    }


class AdmitRankTests(unittest.TestCase):
    def admit(self, env, keys=None, rank=None):
        with tempfile.TemporaryDirectory() as temp:
            sysfs = Path(temp)
            write_topology(sysfs, keys or [(0, 0), (0, 1), (1, 0), (1, 1)])
            with mock.patch.object(os, "getloadavg", return_value=[1.0, 2.0, 3.0], create=True):
                return admit_rank(environ=env, allowed=list(range(len(keys or [(0, 0), (0, 1), (1, 0), (1, 1)]))),
                                  sysfs=sysfs, hostname=f"compute-{rank if rank is not None else env.get('SLURM_PROCID', 0)}")

    def test_accepts_exact_parent_and_step_cpu48_on_twelve_distinct_nodes(self):
        records = [self.admit(admission_env(rank), rank=rank) for rank in range(12)]
        self.assertTrue(validate_admissions(records))
        self.assertEqual([record["rank"] for record in records], list(range(12)))
        self.assertEqual([record["selected_logical_cpus"] for record in records], [[0, 1, 2, 3]] * 12)

    def test_rejects_four_logical_cpus_that_are_only_three_physical_cores(self):
        keys = [(0, 0), (0, 0), (0, 1), (0, 2)]
        with self.assertRaisesRegex(RuntimeError, "four unique physical cores"):
            self.admit(admission_env(), keys)

    def test_rejects_full_node_billing_instead_of_exact_parent48(self):
        env = admission_env()
        env["ORCHJAX_SLURM_ALLOC_TRES"] = "cpu=48,billing=672,node=12"
        with self.assertRaisesRegex(RuntimeError, "exact cnall"):
            self.admit(env)

    def test_accepts_only_declared_allocation_tres_sources(self):
        for source in ("AllocTRES", "TRES", "AllocTRES+TRES"):
            with self.subTest(source=source):
                env = admission_env()
                env["ORCHJAX_SLURM_ALLOC_TRES_SOURCE"] = source
                self.assertTrue(self.admit(env)["admission_passed"])

    def test_rejects_request_tres_or_missing_allocation_provenance(self):
        for source in ("ReqTRES", ""):
            with self.subTest(source=source):
                env = admission_env()
                if source:
                    env["ORCHJAX_SLURM_ALLOC_TRES_SOURCE"] = source
                else:
                    del env["ORCHJAX_SLURM_ALLOC_TRES_SOURCE"]
                with self.assertRaisesRegex(RuntimeError, "exact cnall"):
                    self.admit(env)

    def test_rejects_gpu_tres_or_slurm_gpu_assignment(self):
        cases = (("cpu=48,billing=48,node=12,gres/gpu=0", ""),
                 ("cpu=48,billing=48,node=12", "0"))
        for tres, step_gpus in cases:
            env = admission_env()
            env["ORCHJAX_SLURM_ALLOC_TRES"] = tres
            if tres.endswith("gres/gpu=0"):
                env["SLURM_JOB_GPUS"] = "0"
            else:
                env["SLURM_STEP_GPUS"] = step_gpus
            with self.subTest(tres=tres), self.assertRaises(RuntimeError):
                self.admit(env)

    def test_rejects_missing_real_allocation_environment(self):
        with self.assertRaises(RuntimeError):
            self.admit({})

    def test_rejects_invalid_rank_and_prohibited_hostname(self):
        env = admission_env(rank=12)
        with self.assertRaisesRegex(RuntimeError, "invalid rank"):
            self.admit(env)
        with tempfile.TemporaryDirectory() as temp:
            sysfs = Path(temp)
            write_topology(sysfs, [(0, 0), (0, 1), (1, 0), (1, 1)])
            with self.assertRaisesRegex(RuntimeError, "invalid rank"):
                admit_rank(environ=admission_env(), allowed=[0, 1, 2, 3], sysfs=sysfs, hostname="test04")


class AdmissionAggregationTests(unittest.TestCase):
    @staticmethod
    def records():
        return [{"rank": rank, "hostname": f"compute-{rank}", "admission_passed": True,
                 "selected_logical_cpus": [0, 1, 2, 3]} for rank in range(12)]

    def test_accepts_exactly_twelve_passing_distinct_nodes(self):
        self.assertTrue(validate_admissions(self.records()))

    def test_rejects_duplicate_hostname_or_missing_rank(self):
        records = self.records()
        records[11]["hostname"] = records[10]["hostname"]
        with self.assertRaisesRegex(ValueError, "twelve distinct nodes"):
            validate_admissions(records)
        records = self.records()
        records.pop()
        with self.assertRaisesRegex(ValueError, "twelve distinct nodes"):
            validate_admissions(records)

    def test_rejects_failed_or_incomplete_node_admission(self):
        records = self.records()
        records[4]["admission_passed"] = False
        with self.assertRaises(ValueError):
            validate_admissions(records)
        records = self.records()
        records[4]["selected_logical_cpus"] = [0, 1, 2]
        with self.assertRaises(ValueError):
            validate_admissions(records)


if __name__ == "__main__":
    unittest.main()
