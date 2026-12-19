"""Use the shared frozen-cohort evaluation protocol with the flux predictor."""

from . import compact_package as package
from . import flux_run
from . import shared_assess as assess
from .delivery_capture import verify


class Flux:
    name = "flux"
    sources = tuple(dict.fromkeys(assess.SOURCES + flux_run.SOURCES + ("flux_assess",)))

    def __init__(self, folder, ck):
        loaded = flux_run.load_weights(folder, ck["step"])
        self.p, self.norm = loaded.p, loaded.norm
        verify(loaded.receipt == ck, "flux weights")
        self.cache = {}

    def __call__(self, case, params):
        import jax

        from . import flux_model as model

        initial = model.begin(self.p, case.state)
        args = jax.block_until_ready(jax.device_put((case.site, initial, params, case.days, self.p, self.norm)))
        (end, daily), timing = flux_run.simulate(args, 1095, self.cache)
        fields = package.flatten(daily)
        try:
            audit = flux_run.audit(fields, jax.device_get(initial), end, jax.device_get(args[3]))
        except (ValueError, AssertionError) as exc:
            # Forecast audit failure is a failed arm, just like a model
            # checkify error. Weight, roster and package checks live outside
            # this block and must still stop an incompatible assessment.
            raise FloatingPointError(f"flux trajectory audit: {exc}") from exc
        return end, fields, dict(**audit, **timing)


if __name__ == "__main__":
    assess.run(assess.options(), Flux)
