"""Check the public forecast path and reproduce archived metrics before scoring new endpoints."""

from time import perf_counter, process_time

import numpy as np

from . import forge_pool as spec
from . import forge_runtime as runtime
from . import teacher50_store as store
from .delivery_capture import verify

NOTE = "3f28c2eff0dc27c2e83899aef554639160464859b93ef596928e066a9fc3ea06"


def note():
    verify(spec.digest(spec.HERE / "FORGE_CHECKS.md") == NOTE, "D10 diagnostic registration")
    return NOTE


def historical(root):
    from . import atlas_data as origin
    from . import forge_score as score

    rows, pin = score.references(root)
    old, _ = store.sealed(root / origin.OUT / "scores/D9-007-01", pin)
    result = {}
    for ref in score.atlas_score.REFERENCES:
        for mode in score.ev.MODES:
            panel, _ = score.panel(rows, [score.HISTORIC], ref, mode)
            x = old["report"][ref][mode]["models"][score.HISTORIC]
            y = panel["models"][score.HISTORIC]
            verify((x["success"], x["paired"]) == (y["success"], y["paired"]), "denominator changed")
            error = max(abs(v - y["own"][k]) for k, v in x["own"].items())
            verify(error == 0, "legacy metrics changed")
            result[ref + "-" + mode] = dict(success=y["success"], pairs=y["paired"], max_abs=error)
    return dict(receipt=pin, results=result)


def run(a):
    start = perf_counter(), process_time()
    from . import forge_eval as ev

    _, _, data, info = runtime.start(a, *ev.SOURCES, "forge_validate", "forge_controls", "forge_score", "forge_start")
    from . import forge_controls as controls
    from . import forge_forecast, forge_start, large_eval, large_eval_core, large_eval_report

    d = a.root / spec.OUT / "forecast-check" / str(a.attempt)
    d.mkdir(parents=True)
    s = spec.groups("J")[1][0][0]
    case = spec.read(a.root, s, data).case
    result = dict(runtime=info, site=s, days=730, note=note(), history=historical(a.root), models={})
    output = {}
    for arm, kind in zip(spec.ARMS, (large_eval_core.Runner, forge_forecast.Runner), strict=True):
        a.arm, a.stage = arm, "J"
        (p, _, norm), _ = forge_start.exact(a, data, a.initial)
        runner = kind(p, norm)
        item = result["models"][arm] = {}
        for mode in ev.MODES:
            signed = mode == "signed"
            call, obs, fields = runner.forecast(case, signed=signed)
            verify(large_eval.admissible(call, obs, fields, signed, 730), "unsupported control")
            large_eval_report.observations(obs, call, n=730)
            item[mode] = dict(call=call, last=np.asarray(obs[-1]).tolist())
            if arm == "m96":
                output[mode] = obs, fields
            else:
                item[mode]["max_error"] = controls.close(output[mode], (obs, fields))
            print(arm, mode, item[mode].get("max_error"), call["closure"], flush=True)
    runtime.finish(info)
    result.update(**store.elapsed(start))
    print(store.seal(d, result), flush=True)


if __name__ == "__main__":
    parser = runtime.parser(__doc__)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--initial", required=True)
    run(parser.parse_args())
