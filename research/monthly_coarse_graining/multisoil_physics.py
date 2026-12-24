"""Host audit of the effective 1961 deck for the mineral compact column.

Use on the exact serialized run.def bytes returned by multisoil_common.paper.
The temperature gate and initial state checks still require the actual driver.
See MULTISOIL_PHYSICS.md for source details and the admitted branch.
"""

from jax_orchidee.driver.init import parse_run_def_float
from jax_orchidee.sechiba import hydrol


def audit_deck(deck: bytes) -> dict:
    """Verify controls that compact_water fixes when building and applying CWRR tables."""
    values = {}
    for row in deck.decode("utf-8").splitlines():
        name, sep, value = row.partition(" = ")
        if not sep or not name or name in values:
            raise ValueError("expected one materialized assignment per key")
        values[name] = value

    # hydrol_var_init 3898–4059, 4150–4244. Use the driver parser to keep
    # its handling of Fortran exponents and omitted controls. The inactive
    # altmax_for_nroot_thresh switch is excluded by table_kwargs().
    active = hydrol.hydrol_depth_parameters_from_run_def(values).table_kwargs()
    defaults = hydrol.hydrol_depth_parameters().table_kwargs()
    depth = {key: float(value) for key, value in active.items()}
    for key, value in depth.items():
        if value != float(defaults[key]):
            raise ValueError(f"unsupported CWRR depth control {key}={value}")

    # slowproc 2021–2022, hydrol_soil 5871–5880. A non-zero fraction
    # carries rejected infiltration to the next step, absent from WaterState.
    slope = float(values.get("SLOPE", "0.0"))
    maximum = parse_run_def_float(values, "DEPTH_MAX_H")
    classification = values["SOILTYPE_CLASSIF"].lower()
    if slope != 0.0:
        raise ValueError(f"unsupported SLOPE={slope}")
    if maximum != 2.0:
        raise ValueError(f"unsupported DEPTH_MAX_H={maximum}")
    if classification != "usda":
        raise ValueError(f"unsupported SOILTYPE_CLASSIF={classification}")
    return dict(depth=depth, reinf_slope=slope, maximum_depth_m=maximum, soil_classification=classification)
