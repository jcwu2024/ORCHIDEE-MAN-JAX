"""Verify a D16 small-probe receipt offline. No JAX backend, station simulation or optimizer execution."""

import argparse
import io
import json
import tarfile
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..delivery_capture import verify
from ..forge_pool import digest
from .restart import fingerprint
from .windows import SAMPLE

TAG = "hybrid-d16-74fef2e4"


def unpack(raw):
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        verify(len(z.files) == len(set(z.files)), "duplicate checkpoint key")
        return dict(z)


def checkpoint(raw, proof):
    verify(sha256(raw).hexdigest() == proof["pin"], "optimizer archive")
    fields = unpack(raw)
    trees = {
        k: {n.split(".", 1)[1]: a for n, a in fields.items() if n.startswith(k + ".")}
        for k in ("initial", "new", "gradient", "state")
    }
    start, new, gradients, adam = trees.values()
    n = len(start)
    verify(
        len(fields) == n * 5 + 1
        and len(adam) == 2 * n + 1
        and start.keys() == gradients.keys() == new.keys()
        and int(adam["adam_0"]) == 1,
        "Adam structure",
    )
    verify(fingerprint(start) == proof["initial"] and fingerprint(new) == proof["updated"], "weights")
    norm = np.sqrt(sum(np.sum(g**2) for g in gradients.values()))
    np.testing.assert_allclose(norm, proof["gradient_norm"], rtol=1e-12, atol=0.0)
    verify(np.isfinite(norm) and norm > 0, "zero or nonfinite gradients")
    for i, k in enumerate(sorted(start), 1):
        grad = gradients[k] / max(1.0, norm)
        verify(grad.dtype == np.float64, "precision")
        np.testing.assert_allclose(adam[f"adam_{i}"], 0.1 * grad, atol=1e-14, rtol=1e-11)
        np.testing.assert_allclose(adam[f"adam_{i + n}"], 0.001 * grad**2, atol=1e-14, rtol=1e-11)
        np.testing.assert_allclose(new[k], start[k] - 1.0e-4 * grad / (np.abs(grad) + 1.0e-8), atol=1e-12, rtol=0)
    verify(proof["initial"] != proof["updated"], "unchanged weights")
    return sum(w.size for w in start.values())


def verify_packet(path, pin, version):
    verify(digest(path) == pin, "whole tar")
    shared = f"transfer/{TAG}/{version}/"
    out = f"outputs/research/{TAG}/{version}"
    with tarfile.open(path, "r:") as src:
        members = src.getmembers()
        verify(all(t.isfile() or t.name == out and t.isdir() for t in members), "nonregular member")
        verify(len(members) == len(set(t.name for t in members)), "duplicate member")
        files = {t.name: src.extractfile(t).read() for t in members if t.isfile()}
    verify(files.pop(out + ".status").strip() == b"0", "nonzero process exit")
    log = files.pop(out + ".log")
    registration = json.loads(files.pop(shared + "registration.json"))
    release = registration["release"]
    code, base, sample = files.pop(shared + "identity.txt").decode().split()
    verify(code == release["overlay"] and sample == registration["sample"], "source or sample")
    verify(sha256(files.pop(shared + "checks.sha256")).hexdigest() == release["checks"], "overlay")
    complete = files.pop(out + "/complete.json")
    verify(b"complete.json " + sha256(complete).hexdigest().encode() in log and b"passed " in log, "log seal")
    expected = json.loads(complete)
    verify(set(files) == {out + "/" + k for k in expected}, "members")
    packet = {k: files[out + "/" + k] for k in expected}
    verify(all(sha256(v).hexdigest() == expected[k] for k, v in packet.items()), "file pin")
    m, r, p = (json.loads(packet[name + ".json"]) for name in ("inputs", "restart", "probe"))
    binding = m["binding"]
    verify(binding == p["binding"] and code == binding["implementation"] and sample == binding["source"], "trial")
    verify(
        set(map(tuple, m["order"])) == set(SAMPLE)
        and p["updates"] == 1
        and len(m["order"]) == p["attempted"] == p["accepted"] == len(SAMPLE),
        "denominators",
    )
    verify([c["cursor"] for c in r["cases"]] == [182, 365], "restart days")
    verify(r["last"] == [(year + 4 - 1960) * 17520 for _, year in m["order"]], "end clocks")
    for case in r["cases"]:
        name = f"state-{case['cursor']}.npz"
        verify(case["pin"] == expected[name] and max(case["max_abs"].values()) <= 1e-8, "restart")
        state = unpack(packet[name])
        context = json.loads(state.pop("context").tobytes())
        verify(context == dict(**binding, clocks=case["clocks"]), "checkpoint identity")
        np.testing.assert_array_equal(
            state["clock"], [(year - 1961) * 17520 + case["cursor"] * 48 for _, year in m["order"]]
        )
        verify(len(state) == 21 and all(np.isfinite(a).all() for a in state.values()), "nonfinite state")
        np.testing.assert_allclose(state["boundary.us"].sum(1), state["boundary.humrel"], rtol=0, atol=1e-10)
    verify(max(p["max_abs"].values()) <= 1e-8 and np.max(r["max_abs_canopy_soil_water_carbon"]) < 1e-8, "closure")
    np.testing.assert_allclose(p["prediction"], r["stocks"], rtol=0, atol=1e-8)
    terms = np.asarray(p["terms"])
    w = np.asarray(p["weights"])
    np.testing.assert_allclose(terms.mean(0) @ w / w.sum(), p["loss"], atol=1e-13, rtol=0)
    verify(np.isfinite(terms).all() and binding["weights"] == p["update"]["initial"], "loss/weights")
    verify(checkpoint(packet["probe-only.npz"], p["update"]) == m["parameters"], "parameter count")
    if version != "r01":
        adj = p["terminal_check"]
        np.testing.assert_allclose(adj["loss"], terms[:, -1].mean(), atol=1e-13, rtol=0)
        verify(
            adj["updates"] == 0
            and adj["weight_gradient_norm"] > 0
            and all(0 < v < np.inf for v in adj["day_zero_mc_norm"]),
            "growth check",
        )
    return dict(
        tar_sha256=pin,
        sealed=sha256(complete).hexdigest(),
        release=release,
        base=base,
        receipt=m,
        members=len(members),
        bytes=path.stat().st_size,
        restart=r,
        update=p,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tar", type=Path)
    cli.add_argument("pin")
    cli.add_argument("version")
    args = cli.parse_args()
    print(json.dumps(verify_packet(args.tar, args.pin, args.version), allow_nan=False, indent=2, sort_keys=True))
