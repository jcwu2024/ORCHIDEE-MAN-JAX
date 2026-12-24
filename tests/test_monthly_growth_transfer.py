import pytest

from research.monthly_coarse_graining import growth_transfer as transfer


def test_separate_forcing_cells_including_rejected_sites():
    training = {"long": (2, 9), "short": (3, 8)}
    dev = {"failed": transfer.cell({"forcing_indices": [[8, 1]]}), "accepted": (1, 9)}
    transfer.separate(training, dev)
    with pytest.raises(ValueError, match="station reuse"):
        transfer.separate(training, {"long": (8, 1)})
    with pytest.raises(ValueError, match="cell reuse"):
        transfer.separate(training, {"other": (3, 8)})
    with pytest.raises(ValueError, match="cell reuse"):
        transfer.separate(training, {"one": (1, 7), "two": (1, 7)})
    with pytest.raises(ValueError, match="indices"):
        transfer.cell({"forcing_indices": [1.4, 4]})
