"""50-year end-to-end gradient diagnostic on the final fit at the registered train site."""

from . import bridge_origin_data
from . import large_cost as cost
from . import large_data as data
from . import large_eval as evaluation
from . import large_fit as fit
from . import large_run as run
from . import teacher_bulk_inputs as source
from .delivery_capture import verify

SOURCES = (*evaluation.SOURCES, "large_eval_speed")


def work(args, record):
    from . import large_speed

    verify(len(args.fit) == 64, "fit pin")
    p, norm, stamp = fit.weights(args.root, args.cohort, args.model, pin=args.fit)
    verify(stamp["release"] == args.release, "wrong speed cohort")
    ds, old_norm, _ = run.prepared(args.root, args.cohort, args.release, stamp["prepare"])
    verify(data.encode(norm) == data.encode(old_norm), "wrong normalization")
    site = cost.SITE
    spec = ds.roster[site]
    start, days, _, pin = source.load(source.inputs(args.root, site), site, digest=spec["inputs"])
    case = bridge_origin_data.Case(**start, days=days)
    record.update(fit=stamp, evaluation=evaluation.contract(), site=site, inputs=pin)
    timing = large_speed.measure(case, p, norm)
    record["speed"] = timing
    print(
        args.model,
        timing["status"],
        timing["strict"]["status"],
        timing["signed"]["forward"]["median_s"],
        timing["signed"]["reverse"].get("median_s"),
        flush=True,
    )
    verify(timing["days"] == 18250 and record["evaluation"] == evaluation.contract(), "changed test")
    # A failed derivative or domain check is a reported result, never a timing success.
    for kind in ("strict", "signed"):
        for name, item in timing[kind].items():
            if name in ("forward", "reverse", "jvp") and item["status"] == "failed":
                verify(item.get("phase") != "build", "compilation failed in " + kind + " " + name)


if __name__ == "__main__":
    parser = run.options(__doc__, ["speed"])
    parser.add_argument("--fit", required=True)
    args = parser.parse_args()
    run.job(args, SOURCES, work)
