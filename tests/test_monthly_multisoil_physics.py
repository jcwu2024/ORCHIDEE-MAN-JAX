"""Synthetic 1961 deck checks without station assets."""

import pytest

from research.monthly_coarse_graining.multisoil_physics import audit_deck

DECK = b"DEPTH_MAX_H = 2.0\nSOILTYPE_CLASSIF = USDA\n"


def test_mineral_depth_controls():
    assert audit_deck(DECK + b"CWRR_NKS_N0 = 9.5D-1\naltmax_for_nroot_thresh = 4\n") == audit_deck(DECK)
    assert len(audit_deck(DECK)["depth"]) == 7


@pytest.mark.parametrize(
    "key,value",
    [
        ("CWRR_NKS_N0", "0.9"),
        ("CWRR_NKS_POWER", "0.35"),
        ("CWRR_AKS_A0", "0.012"),
        ("CWRR_AKS_POWER", "0.52"),
        ("KFACT_DECAY_RATE", "1"),
        ("KFACT_STARTING_DEPTH", "0.5"),
        ("KFACT_MAX", "12"),
        ("SLOPE", "0.001"),
        ("SOILTYPE_CLASSIF", "fao"),
        ("DEPTH_MAX_H", "1.9"),
    ],
)
def test_unsupported_deck(key, value):
    base = {b"DEPTH_MAX_H": b"2.0", b"SOILTYPE_CLASSIF": b"USDA"}
    base[key.encode()] = value.encode()
    with pytest.raises(ValueError, match="unsupported"):
        audit_deck(b"".join(k + b" = " + v + b"\n" for k, v in base.items()))
