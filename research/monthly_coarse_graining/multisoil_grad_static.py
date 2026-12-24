"""D5 USDA2-only cold derivative check using the production scalar binding."""

import json

import numpy as np

from . import multisoil_common as common
from . import multisoil_grad as gradient
from . import multisoil_input as inputs
from . import multisoil_physical as physical
from .delivery_capture import sha, verify

SOURCES = tuple(dict.fromkeys((*gradient.SOURCES, *physical.SOURCES, "multisoil_grad_static")))


def production_start(start):
    """Dispatch the validated site before tracing. StaticUSDA2 is a distinct pytree type."""
    site = start["site"]
    physical.check_texture(site, 2)
    bind = physical.bind2(lambda bound: bound)
    return dict(start, site=bind(site))


def work(args, record):
    verify(args.site in common.SITES and common.SITES[args.site] == 2, "only the registered class 2 control")
    path = args.output.parent
    old, pin = common.verified(path / "gradient-01", args.site, "gradient")
    # Before the host specialization the two compact files had different bytes.
    # Pin the entire indexed manifest, including the derivative experiment.
    initial = "806a56e92e3779424755729b69651e5ed355fe28cd13e823e9fa25acb3b8d8e2"
    verify(sha(json.dumps(old["source"], sort_keys=True).encode()) == initial, "indexed source mismatch")
    inputs_dir = path / "input-01"
    start, days, _, digest = inputs.load(inputs_dir, args.site, last=1965, digest=old["input_report"])
    verify(old["prefix_days"] == [7, 28, 365, 367] and old["final_clock"] == 367 * 48, "indexed window")
    record.update(input_report=digest, indexed_report=pin, water_thresholds="legacy2")
    result = gradient.run_case(production_start(start), days, count=367)
    for key in ("parameters", "values", "outputs", "metrics", "prefix_days", "start_clock", "final_clock"):
        np.testing.assert_array_equal(result[key], old[key], err_msg=key)
    record.update(result)
    record["indexed_base"] = gradient.compare(result["base"], old["base"], atol=1e-8, rtol=0.0)
    record["indexed_jvp"] = gradient.compare(result["jvp"], old["jvp"], atol=1e-9, rtol=1e-8)
    print(args.site, [p["gap"] for p in result["probes"]], record["indexed_jvp"], flush=True)


if __name__ == "__main__":
    common.job(common.parser(__doc__).parse_args(), "gradient-static", SOURCES, work)
