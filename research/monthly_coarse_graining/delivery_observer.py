"""Read actual half-hour operands without changing the physical state or public API."""

from contextlib import contextmanager


class Observer:
    def __init__(self, *, exchange=False):
        self.rows = {}
        self.exchange = exchange

    def record(self, step, values):
        import numpy as np

        t = int(step)
        if t in self.rows:
            raise ValueError(f"duplicate step {t}")
        self.rows[t] = {k: np.array(v, copy=True) for k, v in values.items()}

    @contextmanager
    def installed(self):
        import jax
        import jax.numpy as jnp

        from jax_orchidee.driver import orchestration as driver

        original = driver._paper_next_step_runtime_entry_payload_from_components

        def observe(**kw):
            entry = original(**kw)
            if entry is None:
                return entry
            data = kw["diffuco_local"].kwargs
            trans = data["trans_co2_inputs"]
            hyd = kw["hydrol"]
            diag = hyd.diagnostics

            def scalar(x):
                return jnp.asarray(x).reshape(())

            values = {
                k: scalar(trans[k])
                for k in (
                    "vcmax",
                    "ca",
                    "control_salinity",
                    "control_inudate",
                    "qsurf",
                    "swdown",
                    "t2m",
                    "pb",
                    "temp_growth",
                    "arjv",
                )
            }
            values.update({k: data[k][0, 13] for k in ("humrel", "veget", "veget_max", "lai")})
            values.update(
                qair=scalar(data["qair"]),
                rain=scalar(entry["precip_rain"]),
                gpp=entry["gpp"][0, 13],
                transpir=kw["enerbil_local"].step.evapveg_pft.transpir[0, 13],
                end_humrel=diag.humrel[0, 13],
                vegstress=diag.vegstress[0, 13],
                slow_water=entry["humrel"][0, 13],
                roots=diag.nroot[0, 13],
                liquid=hyd.module.soil.mcl[0, :, 3],
                uptake=diag.us[0, 13, 3],
            )
            if self.exchange:
                energy = kw["enerbil_local"].step
                canopy = hyd.module.canop
                boundary = kw["diffuco_local"].result.boundary
                values.update(
                    bare=scalar(energy.evapveg_grid.vevapnu),
                    wet=energy.evapveg_pft.vevapwet[0, 13],
                    ground=canopy.precisol[0, 13],
                    intercepted=canopy.precip2canopy[0, 13],
                    store=canopy.qsintveg[0, 13],
                    capacity=data["qsintmax"][0, 13],
                    store_in=data["qsintveg"][0, 13],
                    resistance=data["rstruct"][0, 13],
                    limit=scalar(data["evap_bare_lim"]),
                    limit_out=scalar(diag.evap_bare_lim),
                    drag=scalar(boundary.drag.q_cdrag),
                    rho=scalar(data["rau"]),
                    wspeed=scalar(entry["wspeed"]),
                    potential=scalar(energy.flux.evapot),
                    qsat_new=scalar(energy.surftemp.qsol_sat_new),
                    end_q=scalar(energy.flux.qsurf),
                    surface_temp=scalar(entry["temp_sol"]),
                )
            jax.debug.callback(self.record, kw["tstep"], values, ordered=True)
            return entry

        driver._COMPILED_SECHIBA_SCAN_CACHE.clear()
        driver._paper_next_step_runtime_entry_payload_from_components = observe
        try:
            yield self
        finally:
            driver._paper_next_step_runtime_entry_payload_from_components = original
            driver._COMPILED_SECHIBA_SCAN_CACHE.clear()

    def finish(self, day, clock, row):
        import jax
        import numpy as np

        jax.effects_barrier()
        keys = range((day - 1) * 48, day * 48)
        if sorted(self.rows) != list(keys):
            raise ValueError(f"day {day}: missing step or wrong clock {sorted(self.rows)}")
        fields = {name: np.stack([self.rows[t][name] for t in keys]) for name in self.rows[keys.start]}
        self.rows.clear()
        fields["istp"] = np.arange(clock - 47, clock + 1)
        for k, v in fields.items():
            if not np.isfinite(v).all():
                raise ValueError(k)
        np.testing.assert_array_equal(fields["vegstress"], fields["slow_water"])
        np.testing.assert_allclose(fields["gpp"].sum(), row["GPP"], rtol=0, atol=2e-9)
        np.testing.assert_allclose(fields["humrel"][1:], fields["end_humrel"][:-1], rtol=0, atol=1e-12)
        np.testing.assert_allclose(fields["uptake"].sum(1), fields["end_humrel"], rtol=0, atol=1e-12)
        return fields
