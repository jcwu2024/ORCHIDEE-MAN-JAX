"""Real CPU48 entry control flow with stdlib-only service and worker stubs."""
import argparse
from contextlib import ExitStack
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.dev import benchmark_global_cpu48_independent as entry  # noqa: E402
from scripts.dev.global_cpu48_protocol import Exchange, atomic_json  # noqa: E402


COMMIT = "a" * 40
JOB = "job-77"
TOKEN = "job-77-test-1-2"


def admitted(rank, hostname=None):
    return {"rank": rank, "hostname": hostname or f"compute-{rank}",
            "admission_passed": True, "selected_logical_cpus": [0, 1, 2, 3]}


def worker_runtime():
    return {"jax": "0.4.38", "jaxlib": "0.4.38", "gpu_count": 0,
            "device_details": [{"platform": "cpu"}]}


class EntryStartupTests(unittest.TestCase):
    def invoke_main(self, *, duplicate_hostname=False, candidate_commit=COMMIT,
                    reference_admission_error=None, token=TOKEN, real_pool=False):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        atomic_json(root / "run-owner.json", {
            "schema": "cpu48-independent-launch-owner-v1", "job_id": JOB,
            "run_token": TOKEN, "execution_commit": COMMIT,
        })
        for rank in range(1, 12):
            host = "compute-0" if duplicate_hostname and rank == 11 else f"compute-{rank}"
            Exchange(root, rank).put(f"admission-{rank}", admitted(rank, host))
            Exchange(root, rank).put(f"ready-{rank}", {
                "rank": rank, "workers": [{"environment": worker_runtime()}]})
            Exchange(root, rank).put(f"terminal-{rank}", {
                "rank": rank, "status": "complete", "controller_CPU_seconds": 0.0,
                "worker_CPU_seconds": 0.0})

        args = argparse.Namespace(dry_run=False, output_dir=root, cache_root=root / "cache",
                                  cpu_reference_admission_record=root / "admission.json",
                                  expected_cpu_reference_admission_sha256="b" * 64,
                                  cpu_reference_dir=root / "reference")
        events = []
        pools = []

        class FakeRecorder:
            def __init__(self, path):
                self.result = {"pool_workers": [], "gates": []}
                self.stop = threading.Event()

            def flush(self):
                events.append("flush")

        class FakePool:
            def __init__(self, worker_args, recorder, cpus, exchange, deadline):
                events.append("pool-start")
                self.last_worker_samples = []
                self.exchange = exchange
                recorder.result["pool_workers"] = [{"environment": worker_runtime()}]
                self.closed = False
                pools.append(self)

            def check_resources(self):
                self.exchange.check_abort()

            def records(self):
                return []

            def close(self, *, abort=False):
                events.append("pool-close")
                self.closed = True

        processes = []

        class FakeChannel:
            def __init__(self):
                self.closed = False
                self.messages = []

            def send(self, value):
                self.messages.append(value)

            def close(self):
                self.closed = True

        class FakeProcess:
            _next_pid = 4000

            def __init__(self, target=None, args=()):
                self.pid = FakeProcess._next_pid
                FakeProcess._next_pid += 1
                self.target, self.args = target, args
                self.alive, self.kill_calls = False, 0
                processes.append(self)

            def start(self):
                self.alive = True

            def is_alive(self):
                return self.alive

            def join(self, timeout=None):
                return None

            def terminate(self):
                if self is not processes[0]:
                    self.alive = False

            def kill(self):
                self.kill_calls += 1
                if self is not processes[0] or self.kill_calls > 1:
                    self.alive = False

        class FakeContext:
            def Pipe(self):
                return FakeChannel(), FakeChannel()

            def Process(self, target=None, args=()):
                return FakeProcess(target, args)

        class FakeMultiprocessing:
            @staticmethod
            def get_context(method):
                self.assertEqual(method, "spawn")
                return FakeContext()

        pool_class = entry.LocalPool if real_pool else FakePool
        close_attempts = []

        fake_batch = types.ModuleType("scripts.dev.benchmark_global_batch")
        fake_batch.Recorder = FakeRecorder
        fake_identity = types.ModuleType("scripts.dev.global_cpu_candidate_identity")
        fake_identity.candidate_identity = lambda args, root: {"execution_commit": candidate_commit}
        fake_reference = types.ModuleType("scripts.dev.global_server_reference")

        def validate_reference(*args, **kwargs):
            if reference_admission_error:
                raise RuntimeError(reference_admission_error)
            return {"sha256": "b" * 64}

        fake_reference.validate_cpu_reference_admission = validate_reference
        fake_parser = types.SimpleNamespace(parse_args=lambda: args)
        actual_validate_admissions = entry.validate_admissions

        def track_admission_barrier(records):
            events.append("admission-barrier")
            return actual_validate_admissions(records)

        patches = [
            mock.patch.object(entry, "parser", return_value=fake_parser),
            mock.patch.object(entry, "validate_environment", side_effect=lambda _: events.append("env")),
            mock.patch.object(entry, "admit_rank", return_value=admitted(0)),
            mock.patch.object(entry.existing, "memory_guard", return_value={"available": True}),
            mock.patch.object(entry, "bind", side_effect=lambda *a, **k: events.append("bind")),
            mock.patch.object(entry, "validate_admissions", side_effect=track_admission_barrier),
            mock.patch.object(entry, "LocalPool", pool_class),
            mock.patch.object(entry, "coordinate", side_effect=lambda *a: events.append("coordinate")),
            mock.patch("scripts.dev.benchmark_global_cpu48_independent.signal.signal", return_value=None),
            mock.patch.dict("sys.modules", {
                "scripts.dev.benchmark_global_batch": fake_batch,
                "scripts.dev.global_cpu_candidate_identity": fake_identity,
                "scripts.dev.global_server_reference": fake_reference,
            }),
            mock.patch.dict(os.environ, {"SLURM_PROCID": "0", "SLURM_JOB_ID": JOB,
                                         "ORCHJAX_CPU48_RUN_TOKEN": token}, clear=False),
        ]
        if real_pool:
            original_close = entry.LocalPool.close

            def counted_close(pool, *, abort=False):
                close_attempts.append(abort)
                return original_close(pool, abort=abort)

            def fake_receive(pool, key, *, indices=None, startup=False):
                if key == "ready":
                    selected = list(range(len(pool.channels))) if indices is None else indices
                    return [{"environment": worker_runtime(), "worker_index": index}
                            for index in selected]
                if key == "metadata":
                    return [{"process_CPU_user_system_seconds": 0.0}
                            for _ in pool.channels]
                raise AssertionError(f"unexpected fake worker response {key}")

            patches.extend([
                mock.patch.object(entry.multiprocessing, "get_context", FakeMultiprocessing.get_context),
                mock.patch.object(entry.LocalPool, "check_resources", lambda pool: pool.exchange.check_abort()),
                mock.patch.object(entry.LocalPool, "receive", fake_receive),
                mock.patch.object(entry.LocalPool, "close", counted_close),
            ])
        stack = ExitStack()
        self.addCleanup(stack.close)
        for patcher in patches:
            stack.enter_context(patcher)
        error = None
        result = None
        try:
            result = entry.main()
        except BaseException as exc:
            error = exc
        return root, result, error, events, pools, processes, close_attempts

    def test_12_rank_failure_blocks_first_worker_and_jax_boundary(self):
        root, result, error, events, pools, _, _ = self.invoke_main(duplicate_hostname=True)
        self.assertIsNone(result)
        self.assertIsInstance(error, ValueError)
        self.assertEqual(pools, [])
        self.assertNotIn("pool-start", events)
        self.assertFalse((root / "admission-release.json").exists())
        self.assertFalse((root / "ready-0.json").exists())
        self.assertTrue((root / "failure-0.json").exists())
        self.assertNotIn("jax", sys.modules)

    def test_execution_pin_mismatch_blocks_pool_start(self):
        root, _, error, events, pools, _, _ = self.invoke_main(candidate_commit="c" * 40)
        self.assertIsInstance(error, RuntimeError)
        self.assertIn("execution commit differs", str(error))
        self.assertEqual(pools, [])
        self.assertNotIn("pool-start", events)
        self.assertFalse((root / "admission-release.json").exists())

    def test_missing_or_mismatched_reference_admission_blocks_pool_start(self):
        root, _, error, events, pools, _, _ = self.invoke_main(
            reference_admission_error="scalar admission SHA mismatch")
        self.assertIsInstance(error, RuntimeError)
        self.assertEqual(pools, [])
        self.assertNotIn("pool-start", events)
        self.assertFalse((root / "admission-release.json").exists())

    def test_successful_entry_crosses_both_barriers_before_pool_and_closes(self):
        root, result, error, events, pools, _, _ = self.invoke_main()
        self.assertIsNone(error)
        self.assertEqual(result, 0)
        self.assertEqual(len(pools), 1)
        pool_start = events.index("pool-start")
        self.assertGreaterEqual(events[:pool_start].count("admission-barrier"), 2)
        self.assertLess(events.index("bind"), pool_start)
        self.assertTrue((root / "admission-release.json").exists())
        self.assertTrue((root / "ready-release.json").exists())
        self.assertEqual(json.loads((root / "terminal.json").read_text())["status"], "complete")
        self.assertEqual(events.count("pool-close"), 2)  # explicit success close and idempotent finally
        self.assertNotIn("jax", sys.modules)

    def test_unbound_run_token_stops_before_protocol_or_pool(self):
        root, _, error, events, pools, _, _ = self.invoke_main(token="wrong-token")
        self.assertIsInstance(error, RuntimeError)
        self.assertEqual(pools, [])
        self.assertNotIn("env", events)
        self.assertFalse((root / "admission-0.json").exists())

    def test_close_failure_in_main_triggers_finally_reclamation_and_no_terminal(self):
        root, result, error, events, pools, processes, close_attempts = self.invoke_main(real_pool=True)
        self.assertIsNone(result)
        self.assertIsInstance(error, RuntimeError)
        self.assertIn("failed to reclaim owned worker pid", str(error))
        self.assertEqual(len(pools), 0)  # The real LocalPool is used in this fixture.
        self.assertEqual(close_attempts, [False, True])
        self.assertEqual(len(processes), 4)
        self.assertTrue(all(not process.is_alive() for process in processes))
        self.assertTrue((root / "failure-0.json").exists())
        self.assertFalse((root / "terminal-0.json").exists())
        self.assertFalse((root / "terminal.json").exists())
        self.assertNotIn("jax", sys.modules)


class PoolCleanupRetryTests(unittest.TestCase):
    def test_failed_owned_child_reclamation_remains_retryable(self):
        class Channel:
            def __init__(self):
                self.closed = False

            def send(self, value):
                return None

            def close(self):
                self.closed = True

        class Process:
            pid = 4321

            def __init__(self):
                self.alive = True
                self.kill_calls = 0

            def is_alive(self):
                return self.alive

            def join(self, timeout=None):
                return None

            def terminate(self):
                return None

            def kill(self):
                self.kill_calls += 1
                if self.kill_calls > 1:
                    self.alive = False

        channel, process = Channel(), Process()
        pool = entry.LocalPool.__new__(entry.LocalPool)
        pool.closed, pool.channels, pool.processes = False, [channel], [process]
        with self.assertRaisesRegex(RuntimeError, "failed to reclaim"):
            pool.close()
        self.assertFalse(pool.closed)
        self.assertTrue(process.is_alive())
        pool.close(abort=True)
        self.assertTrue(pool.closed)
        self.assertFalse(process.is_alive())
        self.assertEqual(process.kill_calls, 2)
        self.assertTrue(channel.closed)


if __name__ == "__main__":
    unittest.main()
