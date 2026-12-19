"""Publish a minimal independent daily or rooted forecast bundle."""

import argparse
import json
import re
import stat
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from zipfile import ZipFile

import numpy as np

from . import compact_driver as driver
from . import compact_package as package
from . import shared_assess as assess
from . import shared_data
from .delivery_capture import sha, verify
from .fit_water import identity, scripts
from .memory_inputs import runtime

PAYLOAD = (
    "case/case.json",
    "case/initial.npz",
    "case/weather/run.json",
    "case/weather/atmosphere.npz",
    "fit/run.json",
    "fit/weights.npz",
    "RUN.txt",
)
CASE_FILES = {"case.json", "initial.npz", "weather"}
CASE_OPTIONAL = {"export.json", "used_run.def", "weights.npz"}
WEATHER_FILES = {"run.json", "atmosphere.npz"}
IDENTITY_KEYS = {
    "command",
    "python",
    "module",
    "git",
    "physics",
    "platform",
    "cpu",
    "jax",
    "numpy",
    "optax",
    "precision",
    "backend",
    "runtime",
    "source",
    "checks",
    "archive_panel",
}
CASE_KEYS = {"format", "initial", "weather", "bundle", "native_manifest"} | IDENTITY_KEYS
WEATHER_KEYS = {
    "format",
    "inputs",
    "counts",
    "years",
    "forcing",
    "prepare_cpu_s",
    "cpu_s",
    "wall_s",
    "peak_mib",
} | IDENTITY_KEYS
BUNDLE_KEYS = {"format", "site_code", "start", "package", "physics", "deck", "config", "mode", "name"}
BUNDLE_OPTIONAL = {"history", "panel_selection", "weights", "seed"}
START_KEYS = {"site", "year", "parameter_readback", "initial_clock", "checkpoint_sha256", "forcing_sha256"}
YEAR_KEYS = {"year", "days", "first", "last", "co2"}
YEAR_OPTIONAL = {"forcing_path", "forcing_sha256", "first_forcing"}
WEATHER_FIELDS = set(driver.Atmosphere._fields) | {"precip_snow", "istp", "new_year", "salinity", "tide_height"}
DICTIONARY_FIELDS = {
    "site.aeration": (
        "control_inudate_min",
        "agb_agr_ven_all_st",
        "agb_agr_ven_all_pn",
        "h_agr_max_st",
        "h_agr_max_pn",
    ),
    "site.snow": ("snowdz", "snowtemp", "snowrho"),
    # diffuco.pft14_trans_co2_parameter_inputs_from_run_def, with dynamic arjv removed by compact_exchange.
    "site.exchange.parameters": (
        "tphoto_min",
        "tphoto_max",
        "ok_laidev",
        "ext_coeff",
        "a1",
        "b1",
        "stress_gs",
        "e_kmc",
        "e_kmo",
        "e_sco",
        "e_gamma_star",
        "e_rd",
        "e_jmax",
        "d_jmax",
        "asj",
        "bsj",
        "e_vcmax",
        "d_vcmax",
        "asv",
        "bsv",
        "e_gm",
        "d_gm",
        "s_gm",
        "brjv",
        "gm25",
        "stress_gm",
        "g0",
        "kmc25",
        "kmo25",
        "sco25",
        "gamma_star25",
        "alpha_ll",
        "theta",
        "stress_vcmax",
        "rveg_pft",
        "rstruct_const",
        "lai_light",
    ),
}


def digest(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def local(path, *, exists=True):
    """Reject traversal, links and Windows junctions before opening local files."""
    path = Path(path)
    verify(".." not in path.parts, f"path traversal: {path}")
    path = path.absolute()
    for part in (*reversed(path.parents), path):
        try:
            info = part.lstat()
        except FileNotFoundError:
            verify(not exists, f"missing path: {part}")
            continue
        reparse = getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        verify(not stat.S_ISLNK(info.st_mode) and not reparse, f"symbolic link or reparse point: {part}")
    return path


def file(path):
    path = local(path)
    verify(path.is_file(), f"expected regular file: {path}")
    return path


def entries(folder, required, optional=(), *, dirs=()):
    folder = local(folder)
    verify(folder.is_dir(), f"expected directory: {folder}")
    actual = {child.name for child in folder.iterdir()}
    verify(set(required) <= actual <= set(required) | set(optional), f"unexpected or missing package entries: {folder}")
    for name in actual:
        child = local(folder / name)
        verify(child.is_dir() if name in dirs else child.is_file(), f"unexpected entry type: {child}")
    return actual


def read_json(path):
    raw = file(path).read_bytes()
    value = json.loads(raw)
    verify(isinstance(value, dict), f"expected JSON object: {path}")
    return raw, value


def json_bytes(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")


def exact_fields(path, expected):
    """Inspect NPZ membership before loading arrays, including duplicate names."""
    with ZipFile(file(path)) as archive:
        entries = archive.infolist()
        names = [item.filename for item in entries]
        verify(
            len(names) == len(set(names)) and set(names) == {k + ".npy" for k in expected},
            f"unexpected numeric fields: {path}",
        )
        verify(
            all(not item.is_dir() and not stat.S_ISLNK(item.external_attr >> 16) for item in entries),
            f"invalid NPZ member: {path}",
        )


def initial_fields():
    classes = package.classes()

    def names(path):
        children = classes[path]._fields if path in classes else DICTIONARY_FIELDS.get(path)
        if children is None:
            return {path}
        return set().union(*(names(f"{path}.{child}") for child in children))

    return {"params"} | names("site") | names("column")


def case_metadata(folder):
    present = entries(folder, CASE_FILES, CASE_OPTIONAL, dirs=("weather",))
    entries(folder / "weather", WEATHER_FILES)
    raw, meta = read_json(folder / "case.json")
    weather_raw, weather = read_json(folder / "weather/run.json")
    verify(set(meta) <= CASE_KEYS and set(weather) <= WEATHER_KEYS, "unexpected case or weather metadata")
    original = meta["bundle"]
    verify(BUNDLE_KEYS <= set(original) <= BUNDLE_KEYS | BUNDLE_OPTIONAL, "unexpected case bundle metadata")
    start = original["start"]
    verify(set(start) == START_KEYS and original["site_code"] == start["site"], "initial provenance")
    params = np.asarray(start["parameter_readback"], dtype=np.float64)
    verify(
        isinstance(start["site"], str)
        and type(start["year"]) is int
        and type(start["initial_clock"]) is int
        and params.shape == (4,)
        and np.isfinite(params).all(),
        "initial source cursor or parameters",
    )
    verify(
        all(digest(start[k]) for k in ("checkpoint_sha256", "forcing_sha256"))
        and all(digest(original[k]) for k in ("package", "deck", "config")),
        "initial provenance digests",
    )
    verify(meta["format"] == original["format"] == weather["format"] == 1, "numeric case format")
    verify(original["mode"] in ("control", "direct", "feedback"), "numeric case mode")
    verify(("weights.npz" in present) == (original["mode"] != "control"), "unexpected embedded decoder")
    verify(digest(meta["initial"]) and digest(meta["weather"]) and digest(weather["forcing"]), "case checksums")
    verify(sha(weather_raw) == meta["weather"], "weather metadata checksum")
    for row in weather["years"]:
        verify(YEAR_KEYS <= set(row) <= YEAR_KEYS | YEAR_OPTIONAL, "unexpected annual metadata")
    exact_fields(folder / "initial.npz", initial_fields())
    exact_fields(folder / "weather/atmosphere.npz", WEATHER_FIELDS)
    # These are the fields consumed by the public physical case and weather loaders.
    bundle = {name: original[name] for name in sorted(BUNDLE_KEYS)}
    bundle.update(mode="control", name="control")
    met = {k: weather[k] for k in ("format", "inputs", "counts", "forcing")}
    met["years"] = [{k: row[k] for k in sorted(YEAR_KEYS)} for row in weather["years"]]
    met_bytes = json_bytes(met)
    case = dict(format=1, initial=meta["initial"], weather=sha(met_bytes), bundle=bundle)
    provenance = dict(
        original_case=sha(raw),
        original_weather=sha(weather_raw),
        original_mode=original["mode"],
        initial=meta["initial"],
        atmosphere=weather["forcing"],
        site=original["site_code"],
        derived_case=sha(json_bytes(case)),
        derived_weather=sha(met_bytes),
    )
    return case, met, provenance


def backend_spec(name):
    if name == "daily":
        from .daily_fit import load_fit

        return assess.Daily, load_fit, ("daily_boundary",), "daily_run"
    verify(name == "rooted", "unknown daily backend")
    from .rooted_assess import Rooted
    from .rooted_boundary import load_fit

    return Rooted, load_fit, ("daily_boundary", "root_replay", "rooted_boundary"), "rooted_run"


def fit_description(folder, name, physics):
    raw, meta = read_json(folder / "run.json")
    complete_raw, _ = read_json(folder / "complete.json")
    verify(
        meta["physics"] == physics and meta["roster"]["selection"] == shared_data.SELECTION,
        "training physics or partition",
    )
    verify(type(meta["completed"]) is int and meta["completed"] > 0, "training step")
    ck = assess.provenance(folder, None, meta["roster"])
    verify(ck["report"] == sha(raw) and ck["step"] == meta["completed"], "training report changed")
    verify(sha(file(folder / "complete.json").read_bytes()) == sha(complete_raw), "completion report changed")
    network = ck["network"]
    verify(
        set(network) == {"seed", "width", "memory"}
        and all(type(v) is int for v in network.values())
        and network["seed"] >= 0
        and network["width"] > 0
        and network["memory"] > 0,
        "network architecture",
    )
    selected = meta["checkpoints"][str(ck["step"])]
    filename = selected["file"]
    verify(
        isinstance(filename, str) and re.fullmatch(r"weights-[0-9]+\.npz", filename) is not None,
        "checkpoint path traversal or unexpected filename",
    )
    path = file(folder / filename)
    verify(digest(ck["weights"]) and sha(path.read_bytes()) == ck["weights"], "checkpoint checksum")
    backend, _, source_names, _ = backend_spec(name)
    source = {k: meta["source"][k] for k in source_names}
    verify(source == scripts(source_names), "decoder source")
    description = dict(
        completed=ck["step"],
        network=network,
        source=source,
        checkpoints={str(ck["step"]): dict(file="weights.npz", sha=ck["weights"])},
    )
    receipt = dict(
        original=ck,
        original_completion_sha256=sha(complete_raw),
        original_checkpoint=filename,
        derived={**ck, "report": sha(json_bytes(description))},
    )
    key = assess.fingerprint(backend.name, ck, physics, scripts(backend.sources))
    return description, receipt, key, path


def authorization(path, key):
    if path is None:
        return dict(status="development-unfrozen")
    raw, plan = read_json(path)
    verify(assess.guard("test", key, path) == sha(raw), "freeze changed")
    names, keys = plan["names"], plan["authorized"]
    winner = plan["decision"]["winner"]
    verify(
        len(names) == len(keys) == len(set(names)) and names[0] == winner and keys.count(key) == 1,
        "invalid frozen candidate roster",
    )
    verify(plan["script"] == scripts(("shared_selection",)), "selection source")
    name = names[keys.index(key)]
    verify(
        plan["validation"][name]["candidate"] == key and digest(plan["validation"][name]["sha"]),
        "frozen registration receipt",
    )
    return dict(
        status="frozen",
        sha256=sha(raw),
        selection=plan["selection"],
        protocol=plan["protocol"],
        name=name,
        winner=winner,
        validation_report_sha256=plan["validation"][name]["sha"],
        script=plan["script"],
    )


def cli_commands(name, step, cpu):
    module = "research.monthly_coarse_graining."
    _, _, _, runner = backend_spec(name)
    prefix = ["conda", "run", "-n", "ORCJAX", "--no-capture-output", "python", "-B", "-m"]
    common = ["--root", ".", "--cache", "<cache>", "--cpu", str(cpu)]
    verify_cmd = prefix + [module + "daily_bundle", "verify", *common, "--bundle", "<bundle>"]
    run_cmd = prefix + [
        module + runner,
        *common,
        "--case",
        "<bundle>/case",
        "--fit",
        "<bundle>/fit",
        "--step",
        str(step),
        "--output",
        "<new-run>",
        "--block",
        "365",
    ]
    return dict(verify=verify_cmd, forecast=run_cmd)


def command_text(commands):
    def line(tokens):
        return " ".join('"' + token + '"' if "<" in token else token for token in tokens)

    return (
        "Run from the research checkout with ORCJAX, CPU x64 and one PJRT/BLAS thread.\n"
        "Replace the quoted path placeholders with your own paths and select an available logical CPU.\n\n"
        + line(commands["verify"])
        + "\n\n"
        + line(commands["forecast"])
        + "\n"
    ).encode("utf-8")


def checksums(folder):
    result = {}
    for name in PAYLOAD:
        path = file(folder / name)
        blob = path.read_bytes()
        result[name] = dict(sha256=sha(blob), bytes=len(blob))
    return result


def validate(folder, ident, physics, freeze=None):
    """Verify the complete portable package with the public case and weight loaders."""
    entries(folder, {"case", "fit", "manifest.json", "RUN.txt"}, dirs=("case", "fit"))
    entries(folder / "case", CASE_FILES, dirs=("weather",))
    entries(folder / "case/weather", WEATHER_FILES)
    entries(folder / "fit", {"run.json", "weights.npz"})
    raw, manifest = read_json(folder / "manifest.json")
    verify(manifest["format"] == 1 and manifest["files"] == checksums(folder), "bundle payload checksum")
    verify(
        manifest["physics"] == physics and manifest["script"] == scripts(("daily_bundle",)),
        "bundle physical or packager source",
    )
    name = manifest["backend"]
    backend, loader, decoder_sources, _ = backend_spec(name)
    original = manifest["fit"]["original"]
    key = assess.fingerprint(backend.name, original, physics, scripts(backend.sources))
    verify(manifest["candidate"] == key, "candidate source or receipt changed")
    admitted = manifest["authorization"]
    verify(admitted["status"] in ("frozen", "development-unfrozen"), "bundle authorization status")
    if admitted["status"] == "frozen":
        verify(
            digest(admitted["sha256"])
            and digest(admitted["validation_report_sha256"])
            and admitted["selection"] == shared_data.SELECTION
            and admitted["protocol"] == assess.protocol()
            and admitted["script"] == scripts(("shared_selection",)),
            "frozen receipt",
        )
    if freeze is not None:
        verify(authorization(freeze, key) == admitted, "frozen authorization mismatch")

    case, weather, provenance = case_metadata(folder / "case")
    verify(
        manifest["case"]["derived_case"] == manifest["files"]["case/case.json"]["sha256"]
        and manifest["case"]["derived_weather"] == manifest["files"]["case/weather/run.json"]["sha256"]
        and manifest["case"]["initial"] == provenance["initial"]
        and manifest["case"]["atmosphere"] == provenance["atmosphere"]
        and manifest["case"]["site"] == provenance["site"],
        "derived case receipt",
    )
    verify(all(digest(manifest["case"][k]) for k in ("original_case", "original_weather")), "original case receipt")
    verify(
        file(folder / "case/case.json").read_bytes() == json_bytes(case)
        and file(folder / "case/weather/run.json").read_bytes() == json_bytes(weather),
        "minimal case metadata",
    )
    values, _, met = package.load(folder / "case", ident, physics)
    verify(manifest["days"] == len(values[3].end_clock) == sum(met["counts"]), "bundle source days")
    del values

    fit_raw, fit = read_json(folder / "fit/run.json")
    expected = dict(
        completed=original["step"],
        network=original["network"],
        source=scripts(decoder_sources),
        checkpoints={str(original["step"]): dict(file="weights.npz", sha=original["weights"])},
    )
    verify(fit == expected and fit_raw == json_bytes(expected), "minimal fit description")
    _, _, receipt = loader(folder / "fit", original["step"])
    verify(receipt == manifest["fit"]["derived"] == {**original, "report": sha(fit_raw)}, "derived weight receipt")
    verify(
        digest(original["report"]) and digest(manifest["fit"]["original_completion_sha256"]),
        "original training receipt",
    )
    verify(
        manifest["commands"] == cli_commands(name, original["step"], manifest["cpu"])
        and file(folder / "RUN.txt").read_bytes() == command_text(manifest["commands"]),
        "bundle command",
    )
    return manifest, sha(raw)


def copy_bytes(source, target, expected):
    data = file(source).read_bytes()
    verify(sha(data) == expected, f"changed source: {source}")
    with target.open("xb") as stream:
        stream.write(data)


def pack(args, ident, physics):
    case_folder, fit_folder = local(args.case), local(args.fit)
    dest = local(args.output, exists=False)
    verify(
        not dest.exists()
        and all(not dest.is_relative_to(src) and not src.is_relative_to(dest) for src in (case_folder, fit_folder)),
        "bundle output must be separate from inputs",
    )
    case, weather, origin = case_metadata(case_folder)
    values, _, met = package.load(case_folder, ident, physics)
    days = len(values[3].end_clock)
    verify(days == sum(met["counts"]), "case days")
    del values
    description, fit, key, checkpoint = fit_description(fit_folder, args.backend, physics)
    frozen = authorization(args.freeze, key)
    commands = cli_commands(args.backend, fit["original"]["step"], args.cpu)

    with TemporaryDirectory(prefix="orc-daily-bundle-") as tmp:
        stage = Path(tmp)
        (stage / "case/weather").mkdir(parents=True)
        (stage / "fit").mkdir()
        copy_bytes(case_folder / "initial.npz", stage / "case/initial.npz", origin["initial"])
        copy_bytes(case_folder / "weather/atmosphere.npz", stage / "case/weather/atmosphere.npz", origin["atmosphere"])
        copy_bytes(checkpoint, stage / "fit/weights.npz", fit["original"]["weights"])
        (stage / "case/case.json").write_bytes(json_bytes(case))
        (stage / "case/weather/run.json").write_bytes(json_bytes(weather))
        (stage / "fit/run.json").write_bytes(json_bytes(description))
        (stage / "RUN.txt").write_bytes(command_text(commands))
        manifest = dict(
            format=1,
            backend=args.backend,
            physics=physics,
            script=scripts(("daily_bundle",)),
            candidate=key,
            authorization=frozen,
            fit=fit,
            case=origin,
            days=days,
            cpu=args.cpu,
            commands=commands,
            files=checksums(stage),
        )
        (stage / "manifest.json").write_bytes(json_bytes(manifest))
        _, manifest_sha = validate(stage, ident, physics, args.freeze)
        dest.mkdir(exist_ok=False, parents=True)
        for name in PAYLOAD:
            target = dest / name
            target.parent.mkdir(exist_ok=True, parents=True)
            copy_bytes(stage / name, target, manifest["files"][name]["sha256"])
        # The complete checksum manifest is the last member published.
        copy_bytes(stage / "manifest.json", dest / "manifest.json", manifest_sha)
    return manifest, manifest_sha


def run(args):
    t, c = perf_counter(), process_time()
    proc, ident = runtime(args)
    physics = identity(args)["physics"]
    if args.action == "pack":
        manifest, digest = pack(args, ident, physics)
    else:
        manifest, digest = validate(local(args.bundle), ident, physics, args.freeze)
    print(
        json.dumps(
            dict(
                manifest_sha256=digest,
                backend=manifest["backend"],
                authorization=manifest["authorization"],
                days=manifest["days"],
                bytes=sum(row["bytes"] for row in manifest["files"].values()),
                cpu_s=process_time() - c,
                wall_s=perf_counter() - t,
                peak_mib=proc.memory_info().peak_wset / 2**20,
            ),
            allow_nan=False,
        ),
        flush=True,
    )


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    both = [sub.add_parser(name) for name in ("pack", "verify")]
    for action in both:
        action.add_argument("--root", type=Path, required=True)
        action.add_argument("--cache", type=Path, required=True)
        action.add_argument("--cpu", type=int, default=10)
        action.add_argument("--freeze", type=Path)
    create, check = both
    for name in ("case", "fit", "output"):
        create.add_argument("--" + name, type=Path, required=True)
    create.add_argument("--backend", choices=("daily", "rooted"), required=True)
    check.add_argument("--bundle", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    run(options())
