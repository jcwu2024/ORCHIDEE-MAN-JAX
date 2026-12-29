"""Local counterfactuals at an authenticated annual inlet. Never continued."""

import jax.numpy as jnp
import numpy as np

from research.monthly_coarse_graining import compact_package as pkg
from research.monthly_coarse_graining.delivery_capture import verify

from .. import activity


def compare(site, dec, params, batch, readout, invoke, ordinary):
    """Only vary the annual maximum. A fictitious cold profile feeds altcalc,
    never the prognostic temperature or the water/energy solver. Jan 1
    discards private ALT anyway. Record rather than claim a natural cap.
    """
    verify(int(dec.clock) == 17520 and len(batch.end_clock) == 28, "counterfactual clock")
    outputs = {}
    x = site.heat.znt
    for name, depth in (("same", 31), ("shallow", 9), ("thin", 7), ("zero", 0)):
        profile = jnp.full_like(dec.column.fast.thermal.ptn, 280.0)
        if depth < 31:
            profile = profile.at[:, depth:].set(273.15)
        record = activity.update(site, profile, dec.active, 2)
        inlet = dec._replace(active=record)
        limit = float(record.altmax[0, 1])
        verify(limit == (float(x[depth - 1]) if depth else 0.0), "unexpected artificial ALT")
        roots = activity.hy.hydrol_nroot_from_humcste(
            humcste=jnp.asarray([0.8]),
            dz_mm=site.water.dz,
            zz_mm=site.water.zz,
            altmax=record.altmax[:, 1:],
            ok_leak=True,
            ok_pc=False,
        )[0, 0]
        end, (daily, _, _, detail, _) = invoke("watch28", readout, (site, inlet, params, batch))
        fields = {
            k: np.asarray(detail[k])
            for k in (
                "roots_in",
                "us_in",
                "roots",
                "us",
                "rootsink",
                "humrel",
                "exit_humrel",
                "growth",
                "transpir",
                "gpp",
            )
        }
        np.testing.assert_allclose(fields["roots_in"][0, 0], roots, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(fields["us_in"][0, 0], dec.column.fast.soil.soil.us)
        np.testing.assert_array_equal(fields["humrel"][0, 0], dec.column.fast.humrel)
        for k, v in (("previous_mc", dec.column.fast.soil.soil.mc), ("previous_liquid", dec.liquid)):
            np.testing.assert_array_equal(detail[k][0, 0], v)
        if name == "same":
            from .column import bitwise

            verify(not bitwise(dict(end=end, daily=daily, detail=detail), ordinary)["bits_different"], "zero control")
        outputs[name] = dict(
            **fields,
            obs=np.asarray(daily.obs),
            limit=limit,
            znh=site.water.zz / 1000.0,
            final_carbon=end.column.plant.carbon,
        )
    return pkg.flatten(outputs)
