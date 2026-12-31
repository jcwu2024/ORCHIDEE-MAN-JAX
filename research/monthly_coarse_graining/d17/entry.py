"""Isolated dispatcher and loading receipt for a registered D17 release."""

import collections
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path


def ensure(ok, what):
    if not ok:
        raise RuntimeError(what)


def main():
    wd = Path.cwd()
    release = json.loads((wd / "registration.json").read_bytes())["release"]
    root = Path(release["runtime"])
    core = Path(release["sources"])
    venv = Path(release["environment"])
    rt = wd.parents[2]
    out = Path(os.environ["ORCHIDEE_OUTPUT_ROOT"])
    ensure(sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize, "isolated Python required")
    ensure(
        wd == Path(release["path"]) and sys.prefix == str(venv) and Path(sys.executable) == venv / "bin/python",
        "interpreter",
    )
    ensure(
        release["overlay"] == os.environ["ORCHIDEE_BENCH_GIT"] and str(core) == os.environ["ORCHIDEE_REPO_ROOT"],
        "release",
    )
    ensure(release["checks"] == hashlib.sha256((wd / "checks.sha256").read_bytes()).hexdigest(), "runtime pins")
    ensure(
        not sys.path.count("")
        and all(Path(p).is_relative_to(venv) or Path(p).is_relative_to(sys.base_prefix) for p in sys.path),
        "foreign search root",
    )
    ensure(not {"PYTHONPATH", "PYTHONHOME", "ORCHIDEE_REFERENCE_ROOT", "LD_PRELOAD"} & set(os.environ), "mixed stack")
    sys.path[:0] = [str(wd), str(core), str(root / "python")]
    # Restrict project paths during real reads as well as inspecting sys.path.
    permitted = (wd, root, rt / "toolchains", out, *map(Path, release["teacher_dirs"]))
    seen = set()
    opened = collections.Counter()

    def label(path):
        for i, parent in enumerate(permitted):
            if path.is_relative_to(parent):
                return ("release", "support", "toolchains", "D17", "teacher-a", "teacher-b")[i]
        raise RuntimeError(f"foreign project dependency {path}")

    def watch(event, args):
        if event != "open" or not isinstance(args[0], (bytes, str)):
            return
        name = os.fsdecode(args[0])
        if not name.startswith("/"):
            name = os.path.abspath(name)
        if name in seen or not name.startswith(str(rt) + "/"):
            return
        path = Path(name).resolve()
        group = label(path)
        if group.startswith("teacher"):
            ensure(path == Path(name), "aliased teacher")
        seen.add(name)
        opened[group] += 1

    sys.addaudithook(watch)
    # The standard library has already loaded using the isolated interpreter.
    entry = sys.argv.pop(1)
    # Old A/B and device controls remain available from their immutable revisions.
    ensure(entry in ("train", "check_c"), "use the registered release for historical controls")
    impl = importlib.import_module("research.monthly_coarse_graining.d17." + entry)
    ensure(Path(impl.__file__).resolve().is_relative_to(wd), "release source")
    try:
        impl.main()
    finally:
        modules = {}
        for key, module in sys.modules.copy().items():
            name = getattr(module, "__file__", None)
            if not name or not os.path.isabs(name):
                continue
            path = Path(name)
            if path.is_relative_to(rt):
                label(path.resolve())
            if key.startswith(("research.", "jax_orchidee")):
                expected = wd if key.startswith("research.monthly_coarse_graining.d17") else core
                ensure(path.is_relative_to(expected), "unbound source " + str(path))
            if path.is_relative_to(rt):
                modules[key] = str(path)
        libs = sorted(
            {
                line.split()[-1]
                for line in Path("/proc/self/maps").read_text().splitlines()
                if "r-xp" in line and line.split()[-1].startswith("/")
            }
        )
        for name in libs:
            path = Path(name).resolve()
            if path.is_relative_to(rt):
                label(path)
        ensure(
            str(root / "lib/ld-linux-x86-64.so.2") in libs and str(root / "lib/libm.so.6") in libs,
            "unverified dynamic loader",
        )
        evidence = dict(
            commit=release["overlay"],
            entry=entry,
            interpreter=sys.executable,
            real_python=os.path.realpath(sys.executable),
            sys_path=sys.path,
            ld_library_path=os.environ.get("LD_LIBRARY_PATH", ""),
            source_sha256=release["archive_sha256"],
            support_sha256=release["support_sha256"],
            opened=dict(opened),
            origins=dict(collections.Counter(label(Path(p)) for p in modules.values())),
            project_maps=[p for p in libs if Path(p).is_relative_to(rt)],
            all_maps_sha256=hashlib.sha256("\n".join(libs).encode()).hexdigest(),
            origins_sha256=hashlib.sha256(json.dumps(modules, sort_keys=True).encode()).hexdigest(),
            versions={
                p: getattr(sys.modules.get(p), "__version__", None)
                for p in ("jax", "jaxlib", "numpy", "psutil", "optax")
            },
        )
        print("D17_RUNTIME " + json.dumps(evidence, sort_keys=True, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
