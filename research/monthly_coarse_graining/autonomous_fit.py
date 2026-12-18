"""Small CPU weather-network experiment, supervision is restricted to the calibration period."""

import argparse
import json
import sys
import time
from pathlib import Path

from .autonomous import POWER, K, features, load_case, network
from .delivery_capture import sha, verify
from .paired_cost import pin

HOLDOUT = ("295", "301")
LAST = 1981


def run(args):
    tic = time.perf_counter()
    pin(args.cpu)
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax

    verify(jax.default_backend() == "cpu" and args.steps > 0 and 0 < args.area_power <= 1, "CPU and training settings")
    manifest = (args.cases / "run.json").read_bytes()
    rows = []
    training = {}
    for name, info in json.loads(manifest)["cases"].items():
        if name in HOLDOUT:
            continue
        path = args.cases / (name + ".npz")
        verify(sha(path.read_bytes()) == info["case"], "case")
        case = load_case(path)
        years = min(info["end"], LAST) - info["start"] + 1
        n = years * 365
        verify(years > 0 and int(case["start"]) == info["start"], "years")
        x, light, _, temp = features(case["weather"][:n], case["co2"][:years], case["env"])
        teacher = args.packs / name / "inputs.npz"
        verify(sha(teacher.read_bytes()) == info["pack"], "teacher")
        with np.load(teacher, allow_pickle=False) as saved:
            gpp, air, root, resource, lai, eff = saved["drivers"][:n].T
            np.testing.assert_array_equal(case["params"], saved["params"])
        power = resource if args.resource_power else args.area_power
        potential = light * (-np.expm1(-K * lai)) ** power * (case["params"][3] * eff / 40) ** POWER
        rows.append((x, np.column_stack((potential, gpp, resource, (root - temp) / 3))))
        training[name] = dict(
            site=info["site"], years=years, last=info["start"] + years - 1, pack=info["pack"], case=info["case"]
        )
    x, y = map(np.concatenate, zip(*rows, strict=True))
    mu, sd = x.mean(0), np.maximum(x.std(0), 1e-6)
    x = (x - mu) / sd
    rng = np.random.default_rng(args.seed)
    weights = {}
    for i, (a, b) in enumerate([(x.shape[1], 32), (32, 32), (32, 3)]):
        weights["w" + str(i)] = jnp.asarray(rng.normal(0, (2 / (a + b)) ** 0.5, (a, b)))
        weights["b" + str(i)] = jnp.zeros(b)

    opt = optax.adamw(optax.cosine_decay_schedule(0.004, args.steps, alpha=0.025), weight_decay=1e-4)
    state = opt.init(weights)

    def loss(w, data, truth):
        eff, r, t = network(w, data, jnp).T
        potential, gpp, resource, temp = truth.T
        err = (potential * eff - gpp) / (1 + 0.15 * potential)
        return jnp.mean(err**2 + 4 * (r - resource) ** 2 + 0.2 * (t - temp) ** 2)

    @jax.jit
    def update(w, state, x, y):
        value, grad = jax.value_and_grad(loss)(w, x, y)
        moves, state = opt.update(grad, state, w)
        return optax.apply_updates(w, moves), state, value

    for iteration in range(args.steps):
        idx = rng.integers(len(x), size=512)
        weights, state, value = update(weights, state, x[idx], y[idx])
    weights = {k: np.asarray(v) for k, v in weights.items()}
    verify(np.isfinite(float(value)), "training loss")
    args.output.mkdir(exist_ok=False, parents=True)
    out = args.output / "weights.npz"
    np.savez(out, **weights, mu=mu, sd=sd, area_power=args.area_power, resource_power=args.resource_power)
    report = dict(
        command=sys.argv,
        source=sha(Path(__file__).read_bytes()),
        model=sha(Path(__file__).with_name("autonomous.py").read_bytes()),
        python=sys.executable,
        jax=jax.__version__,
        optax=optax.__version__,
        training=training,
        excluded=HOLDOUT,
        days=len(x),
        seed=args.seed,
        steps=args.steps,
        area_power=args.area_power,
        resource_power=args.resource_power,
        cases=sha(manifest),
        weights=sha(out.read_bytes()),
        cpu_s=time.process_time(),
        wall_s=time.perf_counter() - tic,
    )
    (args.output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(len(x), float(value), report["wall_s"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("cases", "packs", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--cpu", type=int, default=4)
    cli.add_argument("--seed", type=int, default=20261218)
    cli.add_argument("--steps", type=int, default=2400)
    cli.add_argument("--area-power", type=float, default=1.0)
    cli.add_argument("--resource-power", action="store_true")
    run(cli.parse_args())
