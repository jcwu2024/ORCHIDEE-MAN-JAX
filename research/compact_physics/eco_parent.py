"""Independent observations of each engine's active mineral tile on the two pilots.

Trace only primal prefixes, after the full model has been compared with its
own finite differences. Callbacks cannot supply values to the integration.
Match the source clock and the outgoing active water profile at each step.
"""

import gc
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from jax_orchidee.driver import orchestration as driver
from jax_orchidee.sechiba import hydrol
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import compact_run, hybrid_run
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from . import eco_case as ec
from . import eco_local, eco_native, eco_probes, experiment, native_check, phase_scan

NODES = ("before_i", "after_i", "mc_used", "a", "b", "d", "k", "mc")
HOOK = "_paper_1961_next_step_runtime_result_compact"


def collect(forward, rows):
    """Keep both ordered hooks in a private process. Check their alignment afterwards."""
    water = hydrol.hydrol_soil_all_tiles_explicit_step
    step = getattr(driver, HOOK)

    def column(*args, **kw):
        result = water(*args, **kw)
        tile = result.tile_results[3]
        before, after = tile.coef_before_infilt, tile.coef_after_infilt
        packed = jnp.stack(
            (
                before.bin_i[0],
                after.bin_i[0],
                after.mc_used[0],
                after.a[0],
                after.b[0],
                after.d[0],
                after.k[0],
                result.mc[0, :, 3],
            )
        )
        jax.debug.callback(lambda a: rows.append(np.array(a, copy=True)), packed, ordered=True)
        return result

    def clocked(*args, **kw):
        result = step(*args, **kw)
        fields = result.next_state.fields_by_component
        soil = fields["hydrol_previous_step_state"]
        h = fields["diffuco_previous_step_state"]["humrel"][0, 13]
        values = jnp.concatenate(
            (
                jnp.stack((kw["source_clock"].istp, h, result.entry_payload["gpp"][0, 13])),
                soil["mc"][0, :, 3],
                soil["nroot"][0, 13],
                soil["us"][0, 13, 3],
            )
        )
        jax.debug.callback(lambda a: rows.append(np.array(a, copy=True)), values, ordered=True)
        return result

    def tapped(q, x):
        with patch.object(hydrol, "hydrol_soil_all_tiles_explicit_step", column), patch.object(driver, HOOK, clocked):
            return forward(q, x)

    return tapped


def unpack(rows, first, last, daily):
    """Every source step must have exactly one HYDROL and one matching driver event."""
    verify(len(rows) == 2 * (last - first + 1), "wrong callback count")
    nodes, steps = np.stack(rows[::2]), np.stack(rows[1::2])
    verify(nodes.shape[1:] == (len(NODES), 11) and steps.shape[1:] == (36,), "native shape")
    np.testing.assert_array_equal(steps[:, 0], np.arange(first, last + 1))
    np.testing.assert_array_equal(steps[:, 3:14], nodes[:, -1])
    np.testing.assert_allclose(steps[:, 2].reshape(-1, 48).sum(1), daily[:, 0], atol=1e-13, rtol=1e-13)
    detail = dict(
        clock=steps[:, 0].astype("i8"), humrel=steps[:, 1], gpp=steps[:, 2], roots=steps[:, 14:25], us=steps[:, 25:36]
    )
    for name, values in zip(NODES, nodes.transpose(1, 0, 2), strict=True):
        if name.endswith("_i"):
            np.testing.assert_array_equal(values, np.floor(values))
            values = values.astype("i4")
        detail[name] = values
    return detail


def compact_observer(forward):
    """Use the same local integration, surfacing the active tile at the same source steps."""
    integrate = phase_scan.integrate
    interval = eco_probes.observe_interval(phase_scan.interval)

    def tapped(q, *inputs):
        boxes = []

        def measured(*args):
            y = integrate(*args, observe=True)
            boxes.append(y[1][3])
            return y

        with patch.object(phase_scan, "integrate", measured), patch.object(phase_scan, "interval", observed):
            daily, end = forward(q, *inputs)
        (detail,) = boxes

        def layers(name):
            return detail[name].reshape((-1, 11))

        # In Compact the observed humrel array is at entry. Use the exit
        # profile via a separate interval hook to line up with full JAX.
        data = {k: layers("after_" + k) for k in ("mc_used", "a", "b", "d", "k")}
        data.update(
            before_i=layers("before_bin_i").astype("i4"),
            after_i=layers("after_bin_i").astype("i4"),
            gpp=detail["gpp"].reshape(-1),
            humrel=detail["exit_humrel"].reshape(-1),
            **{k: layers(k) for k in ("mc", "roots", "us")},
        )
        return daily, end, data

    def observed(*args, **kwargs):
        state, out = interval(*args, **kwargs)
        out[-1]["exit_humrel"] = state[0].humrel
        return state, out

    return tapped


def scenario(parent, site):
    if site == ec.CASES[1]:
        verify(parent["first_day"] == 2 and parent["last_day"] == 365, "expected 249 first year")
        return 2, 89, "VCMAX25"
    verify(
        site == ec.CASES[0] and parent["first_day"] == 367 and parent["last_day"] == 393, "expected 141 second January"
    )
    return 367, 393, "MAINT_RESP_SLOPE_C"


def run(args, record):
    spec, row, case, start, met = ec.prepare(args, record)
    folder, report = native_check.linked(args, args.candidate)
    verify(
        report["site"] == args.case
        and report["files"] == row["files"]
        and report["engine"] in ("full_jax", "compact")
        and report["zero"]["bits_changed"] == 0,
        "local parent",
    )
    first, last, axis = scenario(report, args.case)
    begin = (first - 1) * 48
    stop = last * 48
    count = last - first + 1
    days = compact_run.interval(met, begin, first - 1, count)
    restart = native_check.linked(args, report["trace"]) if first > 365 else None
    full = report["engine"] == "full_jax"
    loader = eco_native.native if full else eco_local.compact
    forward, inputs, ref = loader(args.root, row, case, start, days, record, restart)
    device = ec.device(*inputs)
    record.update(
        engine=report["engine"],
        plain_source=args.candidate,
        first_day=first,
        last_day=last,
        first_clock=begin + 1,
        last_clock=stop,
        through=report["through"],
        axis=axis,
        observations={},
    )
    v = np.eye(4)[spec["params"].index(axis)]
    base = pkg.read_npz(folder / "base.npz", report["base"])["obs"][:count]
    arms = dict(base=(np.ones(4), base))
    for point in report["axes"][axis]["probes"]:
        h = point["h"]
        if h in spec["original_h"]:
            pair = pkg.read_npz(folder / f"{axis}-{h:g}.npz", point["sha"])["obs"]
            for sign, arr in zip((-1, 1), pair, strict=True):
                arms[f"{sign * h:g}"] = (1 + sign * h * v, arr[:count])

    def sample(tap):
        invoke = ec.execute(record)
        rows = []
        function = forward
        if tap:
            function = collect(forward, rows) if full else compact_observer(forward)
        result = {}
        for key, (q, expected) in arms.items():
            rows.clear()
            daily, end, *extra = invoke("observed" if tap else "plain", function, key, jax.device_put(q), *device)
            jax.effects_barrier()
            verify(int(end) == stop, "clock")
            daily = np.asarray(daily)
            np.testing.assert_allclose(daily, expected, rtol=1e-10, atol=2e-9)
            info = record["observations"].setdefault(key, {})
            info["closure"] = hybrid_run.audit(daily, ref[first - 2, 6])["closure"]
            item = result[key] = dict(daily=daily)
            if tap:
                info["parent_delta"] = ec.zero(daily, expected)
                if full:
                    item.update(unpack(rows, begin + 1, stop, daily))
                else:
                    (detail,) = extra
                    item.update(jax.tree.map(np.asarray, detail), clock=np.arange(begin + 1, stop + 1))
                    np.testing.assert_allclose(item["gpp"].reshape(-1, 48).sum(1), daily[:, 0], atol=1e-13, rtol=1e-13)
            else:
                verify(not rows, "callback retained")
            print("observed" if tap else "plain", key, len(rows), info["parent_delta"], flush=True)
        return result

    captured = sample(True)
    # If every daily output matches the archived longer graph bitwise, it
    # is already a direct zero-change control against the nominal evidence.
    # For any prefix drift, also test without taps at the identical shape.
    check = last != report["last_day"] and any(
        c["parent_delta"]["bits_changed"] for c in record["observations"].values()
    )
    record["same_shape_recheck"] = check
    if check:
        jax.clear_caches()
        gc.collect()
    plain = sample(False) if check else None
    for key, data in captured.items():
        rec = record["observations"][key]
        ordinary = plain[key]["daily"] if check else arms[key][1]
        rec["control"] = ec.zero(data["daily"], ordinary)
        np.testing.assert_allclose(data["daily"], ordinary, atol=2e-9, rtol=1e-10)
        rec["events"] = {}
        for name in ("before_i", "after_i"):
            indices = np.argwhere(data[name] != captured["base"][name])
            rec["events"][name] = [[int(i + begin + 1), int(j + 1)] for i, j in indices]
        payload = {**data, "plain": ordinary}
        rec["file"] = store.saved(args.output / (key + ".npz"), payload)
        print(key, rec["control"], rec["events"]["after_i"][:3], flush=True)


if __name__ == "__main__":
    experiment.execute(run, cases=ec.CASES, candidate=True)
