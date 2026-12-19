"""Same frozen partition, metrics and test guard as the direct daily network."""

from . import compact_package as package
from . import daily_run, rooted_run
from . import shared_assess as assess
from .delivery_capture import verify


class Rooted:
    name = "rooted"
    sources = assess.SOURCES + rooted_run.SOURCES + ("rooted_assess",)

    def __init__(self, folder, ck):
        from . import rooted_boundary

        self.p, self.norm, loaded = rooted_boundary.load_fit(folder, ck["step"])
        verify(loaded == ck, "rooted weights")
        self.cache = {}

    def __call__(self, case, params):
        import jax

        from . import rooted_model

        initial = rooted_model.begin(self.p, case.state)
        args = jax.block_until_ready(jax.device_put((case.site, initial, params, case.days, self.p, self.norm)))
        (end, daily), timing = rooted_run.simulate(args, 1095, self.cache)
        fields = package.flatten(daily)
        return end, fields, dict(**daily_run.audit(fields, jax.device_get(initial), end), **timing)


if __name__ == "__main__":
    assess.run(assess.options(), Rooted)
