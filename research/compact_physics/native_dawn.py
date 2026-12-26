"""Read the 47 actual first-day DIFFUCO calls after the clock-one initialization."""

from unittest.mock import patch

import numpy as np

from jax_orchidee.driver import orchestration as d
from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining import multisoil_control as control
from research.monthly_coarse_graining import teacher50_store as store
from research.monthly_coarse_graining.delivery_capture import verify

from . import experiment, native_capture, native_check, native_targets, phase_window


def observe(original, observed):
    def step(*args, **kwargs):
        result = original(*args, **kwargs)
        verify(result.tstep == len(observed) + 1 and result.ready_for_next_state, "origin steps 2 to 48")
        p = result.enerbil.diffuco_precall.payload
        observed.append(
            dict(
                clock=result.tstep + 1,
                humrel=p["humrel"][0, 13],
                qsurf=p["qsurf"][0],
                lai=p["lai"][0, 13],
                veget=p["veget"][0, 13],
                vcmax=p["assim_param"][0, 13, 0],
                temp_growth=p["temp_growth"][0],
                inundation=p["control_inudate"][0],
            )
        )
        return result

    return step


def run(args, record):
    folder, ref = native_check.linked(args, args.candidate)
    case, _, _ = phase_window.prepare(args.root, args.case, record)
    for k in ("runtime", "physics", "site", "inputs", "reference", "campaign_table", "identity", "arm", "flags"):
        verify(record[k] == ref[k], "capture mismatch: " + k)
    native_check.check_capture(ref, record)
    verify(ref["passed"] and ref["year"] == 1961, "successful native cold capture required")
    saved = pkg.read_npz(folder / "origin.npz", ref["origin"]["trace"])
    direct = []
    name = "paper_1961_next_step_hydrol_precall_scaffold"
    with patch.object(d, name, observe(getattr(d, name), direct)):
        *_, rows, daily = native_capture.origin(args.root, case, record)
    for phase in ("step1", "day1"):
        verify(
            record["origin"][phase] == ref["origin"][phase] and record["origin"][phase]["identical"], "origin changed"
        )
    np.testing.assert_array_equal(daily, ref["origin"]["daily"])
    verify(len(direct) == 47, "incomplete initial day")
    measured = native_capture.stack(direct)
    keys = ("clock", *native_targets.INLET, *native_targets.DAWN)
    record.update(
        capture=args.candidate,
        through=1961,
        first_clock=1,
        last_clock=48,
        direct=store.saved(args.output / "precalls.npz", measured),
        reproduction=control.delta(saved, native_capture.stack(rows)),
        precall_delta=control.delta({k: saved[k][1:] for k in keys}, measured),
    )
    record["passed"] = not (record["reproduction"]["bits_different"] or record["precall_delta"]["bits_different"])
    print(case.site, "day-one inlet verification", record["passed"], record["precall_delta"], flush=True)


if __name__ == "__main__":
    experiment.execute(run, cases=(phase_window.COLD, phase_window.WARM), candidate=True)
