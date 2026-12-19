"""Use the shared frozen-cohort protocol with the strict daily water ledger."""

from . import compact_package as package
from . import ledger_run
from . import shared_assess as assess
from .delivery_capture import verify


class Ledger:
    name = "ledger"
    sources = tuple(dict.fromkeys(assess.SOURCES + ledger_run.SOURCES + ("ledger_assess",)))

    def __init__(self, folder, ck):
        loaded = ledger_run.load_weights(folder, ck["step"])
        self.p, self.norm = loaded.p, loaded.norm
        verify(loaded.receipt == ck, "ledger weights")
        self.cache = {}

    def __call__(self, case, params):
        import jax

        from . import ledger_model as model

        initial = model.begin(case.site, self.p, case.state)
        args = jax.block_until_ready(jax.device_put((case.site, initial, params, case.days, self.p, self.norm)))
        (end, daily), timing = ledger_run.simulate(args, 1095, self.cache)
        fields = package.flatten(daily)
        site, initial, days = jax.device_get((args[0], args[1], args[3]))
        try:
            audit = ledger_run.audit(fields, initial, end, site, days)
        except (ValueError, AssertionError) as exc:
            raise FloatingPointError(f"ledger trajectory audit: {exc}") from exc
        return end, fields, dict(**audit, **timing)


if __name__ == "__main__":
    assess.run(assess.options(), Ledger)
