"""Stdlib protocol and synthetic shard tests for the CPU48 preparation."""
import hashlib
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.dev.global_cpu48_protocol import (  # noqa: E402
    RANKS,
    TASKS,
    Exchange,
    atomic_json,
    claim_rank,
    rank_tasks,
    task_mapping,
    validate_completion,
    worker_tasks,
)


class TaskLayoutTests(unittest.TestCase):
    def test_mapping_covers_all_ordered_source_repeats_and_workers(self):
        mapping = task_mapping()
        self.assertEqual(len(mapping), TASKS)
        self.assertEqual([item["task_id"] for item in mapping], list(range(2048)))
        for item in mapping:
            task = item["task_id"]
            worker = task % 48
            self.assertEqual(item["source_point_id"], task % 64)
            self.assertEqual(item["repeat_id"], task // 64)
            self.assertEqual(item["global_worker"], worker)
            self.assertEqual(item["rank"], worker // 4)
            self.assertEqual(item["local_worker"], worker % 4)

    def test_worker_and_rank_assignments_are_disjoint_and_balanced(self):
        workers = [worker_tasks(rank, local) for rank in range(12) for local in range(4)]
        self.assertEqual(sorted(task for group in workers for task in group), list(range(2048)))
        self.assertEqual(sorted(map(len, workers)), [42] * 16 + [43] * 32)
        ranks = [rank_tasks(rank) for rank in range(RANKS)]
        self.assertEqual(sorted(task for group in ranks for task in group), list(range(2048)))
        self.assertEqual([len(group) for group in ranks], [172] * 8 + [168] * 4)
        for rank, tasks in enumerate(ranks):
            self.assertEqual(tasks, sorted(tasks))
            self.assertTrue(all(task % 48 // 4 == rank for task in tasks))

    def test_invalid_worker_coordinates_are_rejected(self):
        for rank, local in ((-1, 0), (12, 0), (0, -1), (0, 4)):
            with self.subTest(rank=rank, local=local), self.assertRaises(ValueError):
                worker_tasks(rank, local)


class CompletionTests(unittest.TestCase):
    def test_accepts_exact_grouped_completion(self):
        self.assertEqual(validate_completion([[0, 2], [1, 3]], expected=range(4)), [0, 1, 2, 3])

    def test_rejects_duplicate_missing_and_extra_tasks(self):
        cases = (
            [[0, 1], [1, 2, 3]],
            [[0, 1], [2]],
            [[0, 1], [2, 3, 4]],
        )
        for groups in cases:
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                validate_completion(groups, expected=range(4))


class ExchangeTests(unittest.TestCase):
    def test_all_reads_twelve_rank_messages_in_rank_order(self):
        with tempfile.TemporaryDirectory() as temp:
            exchange = Exchange(temp, 0, poll_seconds=.001)
            for rank in range(RANKS):
                exchange.put(f"admission-{rank}", {"rank": rank, "sequence": 7})
            values = exchange.all("admission", deadline=time.monotonic() + 1, sequence=7)
        self.assertEqual([value["rank"] for value in values], list(range(12)))

    def test_stale_sequence_waits_until_deadline(self):
        with tempfile.TemporaryDirectory() as temp:
            exchange = Exchange(temp, 0, poll_seconds=.001)
            exchange.put("command", {"sequence": 1})
            with self.assertRaises(TimeoutError):
                exchange.get("command", deadline=time.monotonic() + .01, sequence=2)

    def test_advanced_sequence_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            exchange = Exchange(temp, 0, poll_seconds=.001)
            exchange.put("command", {"sequence": 3})
            with self.assertRaisesRegex(ValueError, "advanced"):
                exchange.get("command", deadline=time.monotonic() + 1, sequence=2)

    def test_abort_is_observed_by_waiters(self):
        with tempfile.TemporaryDirectory() as temp:
            exchange = Exchange(temp, 4, poll_seconds=.001)
            exchange.abort("synthetic failure")
            with self.assertRaisesRegex(RuntimeError, "global rank failure"):
                exchange.get("missing", deadline=time.monotonic() + 1)

    def test_atomic_json_writes_complete_value(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "record.json"
            atomic_json(path, {"phase": "ready", "ranks": list(range(12))})
            self.assertEqual(path.read_text(encoding="utf-8"),
                             '{\n  "phase": "ready",\n  "ranks": [\n    0,\n    1,\n    2,\n    3,\n    4,\n    5,\n    6,\n    7,\n    8,\n    9,\n    10,\n    11\n  ]\n}')
            self.assertEqual(list(Path(temp).iterdir()), [path])


class RankClaimTests(unittest.TestCase):
    @staticmethod
    def owner(job_id="job-77", token="job-77-123-4-5"):
        return {"schema": "cpu48-independent-launch-owner-v1", "job_id": job_id,
                "run_token": token, "execution_commit": "a" * 40}

    @staticmethod
    def environment(job_id="job-77", token="job-77-123-4-5"):
        return {"SLURM_JOB_ID": job_id, "ORCHJAX_CPU48_RUN_TOKEN": token}

    def test_fresh_launcher_owned_rank_claim_is_created(self):
        with tempfile.TemporaryDirectory() as temp:
            atomic_json(Path(temp) / "run-owner.json", self.owner())
            owner = claim_rank(temp, 3, environ=self.environment())
            claim = json.loads((Path(temp) / "rank-3.claim").read_text())
        self.assertEqual(owner, self.owner())
        self.assertEqual(claim["rank"], 3)
        self.assertEqual(claim["run_token"], self.environment()["ORCHJAX_CPU48_RUN_TOKEN"])

    def test_duplicate_rank_claim_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            atomic_json(Path(temp) / "run-owner.json", self.owner())
            claim_rank(temp, 3, environ=self.environment())
            with self.assertRaises(FileExistsError):
                claim_rank(temp, 3, environ=self.environment())

    def test_missing_stale_or_unbound_owner_cannot_claim_rank(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(OSError):
                claim_rank(temp, 3, environ=self.environment())
            atomic_json(Path(temp) / "run-owner.json", self.owner())
            with self.assertRaisesRegex(RuntimeError, "direct/unbound"):
                claim_rank(temp, 3, environ=self.environment(token="wrong-token"))
            with self.assertRaisesRegex(RuntimeError, "direct/unbound"):
                claim_rank(temp, 3, environ=self.environment(job_id="old-job"))
            self.assertFalse((Path(temp) / "rank-3.claim").exists())

    def test_invalid_owner_schema_and_rank_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            owner = self.owner()
            owner["schema"] = "stale-schema"
            atomic_json(Path(temp) / "run-owner.json", owner)
            with self.assertRaisesRegex(RuntimeError, "direct/unbound"):
                claim_rank(temp, 3, environ=self.environment())
            atomic_json(Path(temp) / "run-owner.json", self.owner())
            with self.assertRaisesRegex(RuntimeError, "direct/unbound"):
                claim_rank(temp, 12, environ=self.environment())


class SyntheticGatherTests(unittest.TestCase):
    @staticmethod
    def build_responses(directory, *, omit_task=None):
        from scripts.dev.benchmark_global_cpu48_independent import execute_rank

        class FakePool:
            last_worker_samples = [{"worker": 0, "cpu_seconds": 0.0}]

            def __init__(self, rank):
                self.rank = rank

            def command(self, operation):
                assert operation == "outputs"
                tasks = rank_tasks(self.rank)
                if omit_task in tasks:
                    tasks.remove(omit_task)
                return {task: {"value": task} for task in tasks}

            def check_resources(self):
                return None

        responses = []
        for rank in range(RANKS):
            exchange = Exchange(directory, rank)
            execute_rank(FakePool(rank), exchange, {"sequence": 1, "operation": "outputs"},
                         Path(directory))
            responses.append(exchange.get(f"response-{rank}", deadline=time.monotonic() + 1,
                                           sequence=1))
        return responses

    def test_import_and_synthetic_full_gather_do_not_import_jax(self):
        from scripts.dev.benchmark_global_cpu48_independent import gather

        self.assertNotIn("jax", sys.modules)
        with tempfile.TemporaryDirectory() as temp:
            responses = self.build_responses(temp)
            seen = []
            gather(Exchange(temp, 0), responses,
                   consume=lambda rank, values: seen.extend(values))
        self.assertEqual(sorted(seen), list(range(2048)))
        self.assertNotIn("jax", sys.modules)

    def test_gather_rejects_corrupted_shard_hash(self):
        from scripts.dev.benchmark_global_cpu48_independent import gather

        with tempfile.TemporaryDirectory() as temp:
            responses = self.build_responses(temp)
            shard = Path(temp) / responses[5]["artifact"]["path"]
            shard.write_bytes(shard.read_bytes() + b"corruption")
            with self.assertRaisesRegex(ValueError, "hash/size mismatch"):
                gather(Exchange(temp, 0), responses)

    def test_gather_rejects_shard_missing_a_task(self):
        from scripts.dev.benchmark_global_cpu48_independent import gather

        with tempfile.TemporaryDirectory() as temp:
            responses = self.build_responses(temp, omit_task=17)
            with self.assertRaises(ValueError):
                gather(Exchange(temp, 0), responses)


class TerminalPublicationTests(unittest.TestCase):
    def test_terminal_record_is_published_only_after_successful_pool_close(self):
        from scripts.dev.benchmark_global_cpu48_independent import close_and_publish_terminal

        with tempfile.TemporaryDirectory() as temp:
            events = []

            class FakePool:
                def close(self):
                    events.append("closed")

            class RecordingExchange(Exchange):
                def put(self, key, value):
                    events.append("published")
                    super().put(key, value)

            exchange = RecordingExchange(temp, 2)
            close_and_publish_terminal(FakePool(), exchange, {"status": "complete"})
            terminal = json.loads((Path(temp) / "terminal-2.json").read_text())
        self.assertEqual(events, ["closed", "published"])
        self.assertEqual(terminal["status"], "complete")

    def test_close_failure_aborts_without_publishing_terminal_complete(self):
        from scripts.dev.benchmark_global_cpu48_independent import close_and_publish_terminal

        with tempfile.TemporaryDirectory() as temp:
            class FailedPool:
                def close(self):
                    raise RuntimeError("synthetic worker cleanup failure")

            exchange = Exchange(temp, 2)
            with self.assertRaisesRegex(RuntimeError, "synthetic worker cleanup failure"):
                close_and_publish_terminal(FailedPool(), exchange, {"status": "complete"})
            self.assertFalse((Path(temp) / "terminal-2.json").exists())
            failure = json.loads((Path(temp) / "failure-2.json").read_text())
        self.assertIn("worker cleanup failed", failure["reason"])


if __name__ == "__main__":
    unittest.main()
