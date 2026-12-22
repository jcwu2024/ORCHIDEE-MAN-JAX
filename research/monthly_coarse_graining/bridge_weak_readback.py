"""Independent B16 source, daily forecast, terminal state and metric readback."""

import numpy as np

from . import bridge_weak as forecast
from . import compact_package as package
from . import independent_response as independent
from . import training_secants, window_review
from . import weak_directions as weak
from .compact_audit import read_json
from .delivery_capture import sha, verify
from .spatial_evidence import close, digest


def read_site(folder, case, actual, item):
    """Recompute every original success/failure comparison and every direction score."""
    predictions = {backend: {} for backend in weak.BACKENDS}
    files = {backend: set() for backend in weak.BACKENDS}
    for arm, entry in item["arms"].items():
        verify(set(entry) == set(weak.BACKENDS) | {"comparison"}, "B16 attempt entry identity")
        outcomes = {}
        for backend in weak.BACKENDS:
            attempt = entry[backend]
            outcomes[backend] = window_review.prediction(folder / backend, arm, attempt, case, backend)
            daily, final, _ = outcomes[backend]
            if daily is None:
                continue
            files[backend].update((f"{arm}.npz", f"{arm}-end.npz"))
            predictions[backend][arm] = daily["obs"]
            verify(daily["obs"].shape == (2190, 6), "B16 continuous six-year observations")
            verify(int(final["column.clock"]) == 35040 + 48 * 2190, "B16 six-year terminal clock")
        parity = weak.overlap(**outcomes)
        verify(close(parity, entry["comparison"]), "B16 strict/signed overlap readback")
    for backend in weak.BACKENDS:
        verify(
            {p.name for p in (folder / backend).iterdir()} == files[backend], "B16 success/failure archive inventory"
        )
        predicted = predictions[backend]
        saved = item[backend]
        arrays = package.read_npz(folder / f"{backend}-response.npz", saved["archive"])
        windows, projected = independent.windows(actual, predicted)
        expected = dict(projected)
        expected.update({"physical.daily." + key: value for key, value in actual.items()})
        expected.update({"forecast.daily." + key: value for key, value in predicted.items()})
        verify(set(arrays) == set(expected), "B16 daily and projected response archive fields")
        for key, value in expected.items():
            np.testing.assert_array_equal(arrays[key], value)
        verify(
            saved["status"] == ("admitted" if len(predicted) == len(independent.ARM_NAMES) else "model_failed")
            and close(windows, saved["windows"])
            and close(weak.central_metrics(actual, predicted), saved["central"])
            and close(training_secants.channel_responses(actual, predicted), saved["channels"]),
            "B16 projected response or channel metric readback",
        )
    return dict(
        arrays={arm: sha(values.tobytes()) for arm, values in actual.items()},
        central=weak.central_metrics(actual, actual),
        channels=training_secants.channel_responses(actual, actual),
    )


def read_model(root, inputs, ident, kind, seed):
    compact, directions, train, entries, input_proof = inputs
    folder = forecast.forecast_path(root, kind, seed)
    record, run_digest = weak.complete_report(folder)
    receipt_digest = digest(folder / "complete.json")
    forecast.verify_receipt(root, folder, record, run_digest, ident, train, entries, input_proof, kind, seed)
    physical = {}
    for entry, row in entries:
        if entry["status"] != "admitted":
            continue
        site = row["site"]
        item = record["sites"][site]
        case = independent.native_case(compact, ident, record["physics"], site, row)
        verify(
            item["case"] == case.origin["case"]
            and item["initial"] == case.origin["initial"]
            and item["forcing"] == case.origin["forcing"]
            and int(case.state.clock) == 35040,
            "B16 original physical case and initial clock",
        )
        actual, configs, proof = independent.read_labels(compact, directions, entry, case, row)
        verify(item["reference"] == proof and item["configuration"] == configs, "B16 original target receipts")
        physical[site] = read_site(folder / site, case, actual, item)
        print(kind, seed, site, "read back", flush=True)
    verify(
        len(physical) == 7
        and digest(folder / "run.json") == run_digest
        and digest(folder / "complete.json") == receipt_digest
        and read_json(folder / "complete.json") == forecast.seal(kind, seed, run_digest),
        "B16 raw forecast receipt changed",
    )
    return record, dict(run=run_digest, receipt=receipt_digest), physical


def common_identity(previous, current):
    for key in ("physics", "inputs", "roster", "parameters", "channels", "arms"):
        verify(previous[key] == current[key], "B16 common identity: " + key)
    for backend in ("candidate", "signed_candidate"):
        a, b = previous[backend], current[backend]
        verify(
            {k: v for k, v in a.items() if k != "fit"} == {k: v for k, v in b.items() if k != "fit"},
            "B16 prediction backend identity",
        )
    verify(previous["training"]["roster"] == current["training"]["roster"], "B16 common full training roster")
    for site, row in current["sites"].items():
        older = previous["sites"][site]
        verify(row["status"] == older["status"], "B16 physical site status")
        if row["status"] == "physically_admitted":
            for key in ("role", "case", "initial", "forcing", "reference", "configuration"):
                verify(row[key] == older[key], "B16 physical site identity: " + key)
        else:
            verify(row == older, "B16 original physical failure changed")
