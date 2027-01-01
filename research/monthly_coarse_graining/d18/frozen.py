"""Read-only epoch identities. No dependence on the mutable current head or implicit latest weight."""

import json

import numpy as np

from .. import forge_pool
from ..d17 import c_config, route, source
from ..d17.split import require, sha

FIT = route.OUT / "fit-01"
REV = "1040c792eb8f851d305c8f95f0d8f77f087920c3"
PIN = {
    "head.json": "876731505e5c5cd306fee6c5d4246e54ededcf8881abc8508acae846454f32ac",
    "binding.json": "61490b823a3359138fbb3bcd0b9c76c1ef0291f25b01af3457bc2c230e497b5b",
    "normalization.json": "3be3b34aa425415d37429049d074bf82634022673a2cea72c705c90fb5b1ab63",
    "epoch-06.npz": "e561611f240a1a3fe9f344071b0ca53ae95c7d2b8413eac14e55d891317e27ec",
    "epoch-08.npz": "a8f4953f08c4df6c0914917b041a9b7d64f048d99837e3f5ff5a1cccff354278",
    "epoch-11.npz": "a92baf6c8337c8330bbdc1d7302cf6d673b1422b67a81ea716e3f352a6bf9a30",
    "validation-06.json": "8fd764e48b7b1ef61922007380a3d2e3979bbb4e63a7e1052930fc4d70c00cab",
    "validation-08.json": "f0947f8d0027d4843f9ad3febb52163d5acd8a5420ce5468f4945c1244d64c2b",
    "validation-11.json": "0411812d1b04eb32668feb4bd15433b3690050d3a367581f4a18a7b8d7383ed2",
    "slot-1.npz": "ddf7c6a8635842a1379a9348592baef9b73576769c782a41f8abadddb6a4c81a",
    "blocked-12-0074-1798797463374924741.json": "fb7c2a3ca0d61626cfda98a6369fcf9365d67e8afcc7e5c2e3762b36e2fd7b5c",
}
EPOCHS = (6, 8, 11)


def read(file, root=FIT):
    p = root / file
    require(p.resolve(strict=True) == p and sha(p.read_bytes()) == PIN[file], file)
    return p


def sealed(file, root=FIT):
    data = json.loads(read(file, root).read_bytes())
    require(sha(route.encode(data["payload"])) == data["sha256"], "signed payload")
    return data["payload"]


def settings():
    binding = sealed("binding.json")
    scales = json.loads(read("normalization.json").read_bytes())
    require(
        binding["code"] == REV
        and binding["source"] == source.RELEASE
        and binding["loss"] == c_config.binding()
        and binding["physical"] == route.BIND["physical"]
        and binding["stats"] == sha(route.encode(scales)),
        "wrong release or scales",
    )
    return binding, forge_pool.norm(scales)


def endpoint(n, binding):
    require(n in EPOCHS, "not preselected")
    name = f"epoch-{n:02}.npz"
    evidence = sealed(f"validation-{n:02}.json")
    require(evidence["weights"] == PIN[name] and evidence["results"]["count"] == 67, "validation mismatch")
    with np.load(read(name), allow_pickle=False) as z:
        require(
            int(z["step"]) == 168 * n and json.loads(z["record"].tobytes())["binding"] == binding, "checkpoint binding"
        )
        vector = z["weights"]
    require(vector.dtype == np.float64 and vector.shape == (357857,) and np.isfinite(vector).all(), "weights")
    return vector, evidence["results"]["rows"]
