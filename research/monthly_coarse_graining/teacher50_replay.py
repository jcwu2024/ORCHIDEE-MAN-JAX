"""D2. Verify the restart with one uninterrupted D1-style label scan."""

from pathlib import Path

from . import bridge_origin_teacher as origin
from . import compact_package as pkg
from . import teacher50_run as production
from . import teacher50_source as source
from . import teacher50_store as store
from .compact_audit import array_sha
from .delivery_capture import verify

SOURCES = (*production.SOURCES, "teacher50_replay")


def exact(actual, expected):
    store.equal(actual, expected)
    verify(all(array_sha(v) == array_sha(expected[k]) for k, v in actual.items()), "bitwise replay")
    return sum(int(v.size) for v in actual.values())


def replay(args, report):
    import jax

    site = args.site
    verify(site == store.SITES[0] and production.prefix(args.archive / "base") == store.ENDS, "021 base only")
    start, days, _, inputs = source.load(args.inputs, site)
    link = production.binding(site, "base", inputs, start["params"])
    report.update(inputs=inputs, blocks={})
    kernels = production.Kernels(report)
    columns = {}

    def invoke(key, fn, values):
        result = kernels(key, fn, values)
        step = int(result[0].clock)
        if key == "first" or step % (48 * store.DAYS) == 0:
            columns[step] = pkg.flatten(dict(column=result[0]))
        return result

    full, daily = origin.collect(*jax.device_put((start, days)), "base", invoke, report)
    verify(len(full) == 54 and len(daily) == 33 and len(columns) == 11, "replay coverage")
    previous = inputs
    for i, end in enumerate(store.ENDS):
        meta = production.header(link, end, previous)
        digest, fields, state, one = production.read_block(args.archive / "base" / str(end), meta)
        rows = slice(i * store.DAYS, (i + 1) * store.DAYS)
        values = exact(fields, {k: v[rows] for k, v in full.items()})
        carry = exact(pkg.flatten(dict(column=state)), columns[meta["after"]])
        if one is not None:
            carry += exact(pkg.flatten(dict(column=one)), columns[48])
        report["blocks"][str(end)] = dict(report=digest, values=values, carry=carry)
        previous = digest
    report.update(
        bitwise=True,
        fields=len(full),
        columns=len(columns),
        elements=sum(a["values"] + a["carry"] for a in report["blocks"].values()),
    )


if __name__ == "__main__":
    parser = store.new_parser(__doc__)
    for name in ("inputs", "archive"):
        parser.add_argument("--" + name, type=Path, required=True)
    store.job(parser.parse_args(), "replay", SOURCES, replay)
