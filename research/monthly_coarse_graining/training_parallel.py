"""Persistent, ordered per-example gradient workers with a single optimizer owner."""

import importlib
import multiprocessing as mp
import traceback
from time import perf_counter, process_time


def resolve(name):
    module, symbol = name.split(":")
    return getattr(importlib.import_module(module), symbol)


def measured(fn, *args):
    wall, cpu = perf_counter(), process_time()
    value = fn(*args)
    return value, dict(cpu_s=process_time() - cpu, wall_s=perf_counter() - wall)


class Worker:
    """One checked executable and a local, bounded training data reader."""

    def __init__(self, factory, arguments):
        self.wall, self.cpu = perf_counter(), process_time()
        self.source, self.startup = measured(resolve(factory), *arguments)
        self.executable = None

    def prepare(self, p, norm, key):
        import jax

        from .compact_run import compile_checked

        item, loading = measured(lambda: jax.device_put(self.source.get(*key)))
        fn = jax.value_and_grad(self.source.objective, has_aux=True)
        self.executable, build = compile_checked(fn, p, norm, *item)
        return dict(startup=self.startup, loading=loading, build=build, cpu=self.source.cpu)

    def compute(self, p, norm, key):
        import jax
        import numpy as np

        from .compact_run import execute
        from .delivery_capture import verify

        verify(self.executable is not None, "uncompiled worker")
        item, loading = measured(lambda: jax.block_until_ready(jax.device_put(self.source.get(*key))))
        output, execution = execute(self.executable, p, norm, *item)
        host, transfer = measured(jax.device_get, output)
        (loss, (parts, stats)), gradient = host
        verify(
            np.isfinite(loss)
            and np.isfinite(parts).all()
            and np.isfinite(stats).all()
            and all(np.isfinite(x).all() for x in jax.tree.leaves(gradient)),
            "nonfinite checked trajectory or gradient",
        )
        verify(
            parts.shape == (len(self.source.record["components"]),)
            and stats.shape == (len(self.source.record["summary"]),),
            "diagnostic schema",
        )
        row = dict(
            key=list(key),
            loss=float(loss),
            parts=parts.tolist(),
            stats=stats.tolist(),
            loading=loading,
            execution=execution,
            transfer=transfer,
            cpu=self.source.cpu,
        )
        return row, gradient

    def finish(self):
        proc = self.source.proc
        return dict(
            cpu_s=process_time() - self.cpu,
            wall_s=perf_counter() - self.wall,
            peak_mib=proc.memory_info().peak_wset / 2**20,
            runtime=self.source.runtime,
            cpu=self.source.cpu,
        )


def gradient_server(connection, factory, arguments):
    """Spawn entry point. Only this process owns its executable and input cache."""
    try:
        worker = Worker(factory, arguments)
        while True:
            operation, items = connection.recv()
            if operation == "prepare":
                result = worker.prepare(*items)
            elif operation == "compute":
                result = worker.compute(*items)
            elif operation == "finish":
                connection.send(("ok", worker.finish()))
                return
            else:
                raise ValueError("unknown worker operation")
            connection.send(("ok", result))
    except BaseException:
        connection.send(("error", traceback.format_exc()))
    finally:
        connection.close()


class Remote:
    """At most one pending message; never silently recover by dropping a row."""

    def __init__(self, factory, arguments):
        ctx = mp.get_context("spawn")
        self.connection, peer = ctx.Pipe()
        self.process = ctx.Process(target=gradient_server, args=(peer, factory, arguments))
        self.process.start()
        peer.close()
        self.pending = False

    def submit(self, operation, *args):
        if self.pending:
            raise RuntimeError("worker already has a pending row")
        self.connection.send((operation, args))
        self.pending = True

    def receive(self):
        if not self.pending:
            raise RuntimeError("worker has no pending row")
        try:
            status, value = self.connection.recv()
        finally:
            self.pending = False
        if status != "ok":
            raise RuntimeError(f"remote gradient failure\n{value}")
        return value

    def finish(self):
        self.submit("finish")
        result = self.receive()
        self.process.join()
        if self.process.exitcode != 0:
            raise RuntimeError(f"worker exit {self.process.exitcode}")
        self.connection.close()
        return result

    def close(self):
        if self.process.is_alive():
            if self.pending:
                try:
                    self.receive()
                except (EOFError, OSError, RuntimeError):
                    pass
            if self.process.is_alive():
                try:
                    self.finish()
                except (EOFError, OSError, RuntimeError):
                    self.process.join(5)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join()
        self.connection.close()


def ordered_batch(local, remote, p, norm, keys):
    """Run every row, in original order. Return only a complete successful batch."""
    if not 1 <= len(keys) <= 2:
        raise ValueError("expected original one- or two-example batch")
    if remote is None or len(keys) == 1:
        return tuple(local.compute(p, norm, key) for key in keys)
    import jax

    host = jax.device_get((p, norm))
    remote.submit("compute", *host, keys[1])
    try:
        first = local.compute(p, norm, keys[0])
    except Exception:
        # Keep the other worker synchronized even when this row fails.
        try:
            remote.receive()
        except Exception:
            pass
        raise
    second = remote.receive()
    return first, second


def apply_batch(p, moments, outputs, update):
    """One original ordered average followed by one original clip/Adam update."""
    import jax
    import numpy as np

    from .delivery_capture import verify

    verify(len(outputs) in (1, 2), "incomplete original batch")
    rows, grads = zip(*outputs, strict=True)
    grads = jax.device_put(grads)
    average = jax.tree.map(lambda *gs: sum(gs) / len(gs), *grads)
    new, new_moments, gn, dn = jax.block_until_ready(update(p, moments, average))
    verify(
        np.isfinite(gn) and np.isfinite(dn) and all(np.isfinite(x).all() for x in jax.tree.leaves((new, new_moments))),
        "nonfinite optimizer",
    )
    return new, new_moments, float(gn), float(dn), rows, grads


def method_server(connection, function, arguments):
    try:
        connection.send(("ok", resolve(function)(*arguments)))
    except BaseException:
        connection.send(("error", traceback.format_exc()))
    finally:
        connection.close()


def isolated(function, arguments):
    """Separate serial and parallel method processes; compare host snapshots only in RAM."""
    import psutil

    wall, cpu = perf_counter(), process_time()
    ctx = mp.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=method_server, args=(writer, function, arguments))
    proc.start()
    writer.close()
    peak = 0.0
    try:
        while True:
            try:
                root = psutil.Process(proc.pid)
                active = [root, *root.children(recursive=True)]
                peak = max(peak, sum(p.memory_info().rss for p in active) / 2**20)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            if reader.poll(0.25):
                status, value = reader.recv()
                break
            if not proc.is_alive():
                raise RuntimeError(f"method exited {proc.exitcode} without a receipt")
        proc.join()
        if status != "ok" or proc.exitcode != 0:
            raise RuntimeError(f"method {status}, exit {proc.exitcode}\n{value}")
        return value, dict(
            supervisor_cpu_s=process_time() - cpu,
            outer_wall_s=perf_counter() - wall,
            sampled_combined_peak_mib=peak,
            sampling_seconds=0.25,
        )
    finally:
        reader.close()
        if proc.is_alive():
            proc.terminate()
            proc.join()
