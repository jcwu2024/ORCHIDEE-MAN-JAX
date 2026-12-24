"""Lock the invariant USDA code once per compiled kernel, independently of all weather and states."""

from . import compact_package as pkg
from . import multisoil_common as common
from . import multisoil_control as control
from . import multisoil_input as inputs
from . import multisoil_labels as labels
from . import teacher50_run as blocks
from . import teacher50_store as store
from .delivery_capture import verify

SOURCES = (*control.SOURCES, "multisoil_specialize")


def fixed(fn, cls):
    """Avoid dynamic selects between invariant soil tables in a single-site scan."""
    import jax.numpy as jnp
    from jax.experimental import checkify

    verify(cls in common.CLASSES, "USDA class")

    def apply(site, *args):
        checkify.check(jnp.all(site.heat.njsc == cls), "wrong texture executable")
        heat = site.heat._replace(njsc=jnp.array([cls], dtype=site.heat.njsc.dtype))
        return fn(site._replace(heat=heat), *args)

    return apply


class Specialized(blocks.Kernels):
    def __init__(self, report):
        super().__init__(report)
        self.cls = report["njsc"]

    def __call__(self, key, fn, args):
        return super().__call__(key, fixed(fn, self.cls), args)


def run(args, report):
    import jax

    root = args.output.parent
    site = args.site
    verify(site == control.OLD_SITE, "D2 station only")
    start, days, _, digest = inputs.load(root / "input-01", site)
    report.update(inputs=digest)
    path, pins = control.old_inputs(args.root, site, root / "input-01", report)
    init, met = jax.block_until_ready(jax.device_put((start, days)))
    invoke = Specialized(report)
    link = labels.binding(site, "base", digest, start["params"], report["source"])
    state, previous = start["column"], digest
    changes = report["checks"] = {}
    for end in store.ENDS:
        key = str(end)
        header = blocks.header(link, end, previous)
        new, result, one, control_days = blocks.compute(init, met, jax.device_put(state), header, invoke, {})
        checks = blocks.check_block(new, state, result, one, start["seed"], header)
        old, _ = store.sealed(path / key, pins[key]["report"])
        _, before, carry, after = blocks.read_block(path / key, old["header"], expected=pins[key]["report"])

        def compare_states(a, b):
            return control.delta(pkg.flatten({"column": a}), pkg.flatten({"column": b}))

        if one is not None:
            changes["day1"] = compare_states(after, one)
            report["origin"] = control_days
        changes["end-" + key] = compare_states(carry, result)
        changes[key] = control.delta(before, new)
        # No fluxes or states are supplied from D2. The prefix chain is only
        # an audit comparison; the trajectory keeps its own full carry.
        print(end, control.summary(changes), flush=True)
        report["through"] = end
        report["latest_closure"] = checks
        if control.summary(changes)["bits_different"]:
            break
        state = result
        previous = "internal-" + key
    report.update(result=control.summary(changes))
    report["identical"] = report["through"] == 2010 and not report["result"]["bits_different"]


if __name__ == "__main__":
    common.job(common.parser(__doc__).parse_args(), "specialize", SOURCES, run)
