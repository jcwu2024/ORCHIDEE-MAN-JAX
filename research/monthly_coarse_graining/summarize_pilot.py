"""Summarize the final pilot runs and check that the reported loss and derivatives agree."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def summarize(folder):
    records = []
    for months in (1, 12, 60):
        controls = []
        for batch in (1, 16):
            modes = ["forward", "reverse"]
            if months == 60:
                modes.append("block1")
            for mode in modes:
                src = folder / f"{months}-{batch}-{mode}.json"
                result = json.loads(src.read_bytes())
                if (result["months"], result["batch"], result["mode"], result["cpu"]) != (months, batch, mode, [2]):
                    raise ValueError(src)
                data = np.array(result["times_ms"])
                np.testing.assert_allclose(
                    np.quantile(data, [0.1, 0.5, 0.9]), [result[k] for k in ("q10_ms", "median_ms", "q90_ms")]
                )
                if mode == "forward":
                    expected = result["loss"]
                else:
                    np.testing.assert_allclose(result["loss"], expected, rtol=0, atol=1e-10)
                    controls.append([expected, *result["param_grad"], result["first_gpp_grad"]])
                row = {
                    k: result[k]
                    for k in (
                        "months",
                        "days",
                        "batch",
                        "mode",
                        "compile_s",
                        "first_ms",
                        "q10_ms",
                        "median_ms",
                        "q90_ms",
                        "peak_mib",
                        "xla_temp_bytes",
                        "loss",
                    )
                }
                row.update(
                    repeats=len(data),
                    site_years_per_cpu_hour=batch * result["days"] / 365 * 3.6e6 / result["median_ms"],
                )
                records.append(row)
        np.testing.assert_allclose(controls, np.broadcast_to(controls[0], np.shape(controls)), rtol=0, atol=1e-10)
    with (folder / "summary.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    summarize(parser.parse_args().folder)
