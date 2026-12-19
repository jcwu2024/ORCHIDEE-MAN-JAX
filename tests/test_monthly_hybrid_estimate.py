"""The independent solver uses only sparse rows and the prepared observation map."""

import numpy as np
import pytest

from research.monthly_coarse_graining import daily_inverse, hybrid_estimate, hybrid_observe


class Linear:
    """Small full monthly operator with known independent multiplier directions."""

    def __init__(self):
        self.years = np.array([1963, 1964])
        self.params = np.array([60.0, 0.03, 0.3, 75.0])
        self.design = np.zeros((len(self.years) * 12 * 7, 4))
        self.rows = np.array([0, 15, 85, 127, 167, 28], dtype=np.int32)
        self.design[self.rows] = [
            [4.0, 0, 0, 0],
            [0, 3.0, 0, 0],
            [0, 0, 5.0, 0],
            [0, 0, 0, 2.0],
            [1.0, 1.0, -1.0, 2.0],
            [-2.0, 0.0, 1.0, 0.0],
        ]
        self.offset = np.full(len(self.design), 3.0)
        self.calls = 0

    def scale(self, q):
        return np.asarray(q)

    def values(self, q):
        return self.offset + self.design @ q

    def evaluate(self, q):
        prediction = self.values(q).reshape(len(self.years), 12, 7)
        jacobian = self.design.reshape(len(self.years), 12, 7, 4)
        build = (
            {"reused": True}
            if self.calls
            else {"lower": {"cpu_s": 0.01, "wall_s": 0.01}, "compile": {"cpu_s": 0.02, "wall_s": 0.02}, "temp_bytes": 0}
        )
        self.calls += 1
        return hybrid_observe.Evaluation(np.asarray(q).copy(), prediction, jacobian, jacobian / self.params), {
            "build": build,
            "call": {"cpu_s": 0.001, "wall_s": 0.002},
        }


def test_sparse_csv_projection_recovers_known_linear_target(tmp_path):
    model = Linear()
    hidden = np.array([1.06, 0.88, 1.08, 0.93])
    path = tmp_path / "monthly.csv"
    lines = [",".join(hybrid_observe.INPUT_COLUMNS)]
    # Reorder the rows and retain duplicate independent observations.
    rows = model.rows[[5, 2, 4, 0, 1, 3, 3]]
    target = model.values(hidden)
    for row in rows:
        y, m, ch = np.unravel_index(row, (2, 12, 7))
        lines.append(f"{model.years[y]},{m + 1},{hybrid_observe.VARIABLES[ch]},{target[row]:.17g},0.2")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sparse, checksum = hybrid_observe.read_observations(path, model.years)
    assert len(checksum) == 64
    report, initial, final = hybrid_estimate.estimate(model, sparse, np.ones(4))
    assert report["success"] and report["initial"]["local_rank"] == 4 and report["final"]["local_rank"] == 4
    assert report["solver"]["executions"] == model.calls <= 40
    assert report["timings"]["reused_executions"] == model.calls - 1
    assert report["timings"]["compile_cpu_s"] == 0.03
    assert report["timings"]["model_call_cpu_s"] == pytest.approx(model.calls * 0.001)
    np.testing.assert_allclose(final.scale, hidden, atol=1e-8, rtol=0)
    assert report["initial"]["cost"] > 0.1 and report["final"]["cost"] < 1e-15
    packet = hybrid_estimate.prediction_packet(model, sparse, initial, final)
    np.testing.assert_array_equal(packet["index"], rows)
    np.testing.assert_allclose(packet["final_selected"], target[rows], atol=1e-8, rtol=0)
    np.testing.assert_array_equal(packet["final_parameters"], final.scale * model.params)
    np.testing.assert_array_equal(packet["final_jacobian_physical"], packet["final_jacobian_multiplier"] / model.params)


def test_bounds_prior_and_budget_are_reported():
    model = Linear()
    target = model.values(np.array([1.5, 0.9, 1.07, 0.85]))
    sparse = hybrid_observe.Sparse(model.rows, target[model.rows], np.full(len(model.rows), 0.05))
    report, _, final = hybrid_estimate.estimate(model, sparse, np.ones(4), 40, prior=0.5)
    assert report["success"] and report["solver"]["at_bound"][0] == 1
    np.testing.assert_allclose(final.scale[0], daily_inverse.UPPER[0], rtol=0, atol=1e-8)
    assert report["final"]["prior_cost"] > 0 and report["final"]["data_cost"] > 0
    assert report["final"]["cost"] == pytest.approx(report["final"]["data_cost"] + report["final"]["prior_cost"])
    np.testing.assert_allclose(report["final"]["cost"], report["solver"]["cost"])
    model = Linear()
    limited, initial, final = hybrid_estimate.estimate(model, sparse, np.ones(4), limit=1)
    assert limited["budget_exhausted"] and not limited["success"] and model.calls == 1
    np.testing.assert_array_equal(initial.scale, final.scale)
    with pytest.raises(ValueError, match="budget"):
        hybrid_estimate.estimate(model, sparse, np.ones(4), limit=41)
    with pytest.raises(ValueError, match="prior"):
        hybrid_estimate.estimate(model, sparse, np.ones(4), prior=0.0)
    with pytest.raises(ValueError, match="original bounds"):
        hybrid_estimate.estimate(model, sparse, np.array([0.7, 1.0, 1.0, 1.0]))


def test_insufficient_and_rank_deficient_rows_are_explicit():
    model = Linear()
    rows = model.rows[:3]
    sparse = hybrid_observe.Sparse(rows, model.values(np.ones(4))[rows], np.ones(3))
    with pytest.raises(ValueError, match="four or more observation rows"):
        hybrid_estimate.estimate(model, sparse, np.ones(4))
    assert model.calls == 0
    rows = np.repeat(model.rows[0], 4)
    sparse = hybrid_observe.Sparse(rows, model.values(np.array([1.05, 1.0, 1.0, 1.0]))[rows], np.ones(4))
    report, _, _ = hybrid_estimate.estimate(model, sparse, np.ones(4))
    assert report["success"] and report["initial"]["rank_deficient"] and report["final"]["rank_deficient"]
    assert report["final"]["local_rank"] == 1 and report["final"]["diagnostic"]["condition"] is None
