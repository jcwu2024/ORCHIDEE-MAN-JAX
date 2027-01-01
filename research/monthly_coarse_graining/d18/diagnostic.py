"""Dedicated validation-only reader. Does not implement training, normalization or resampling."""

import zipfile

import numpy as np

from ..d16 import unified
from ..d16.packets import file_bytes
from ..d17 import route, source
from ..d17.split import require


class Validation:
    def __init__(self):
        entries = route.read(route.OUT / "routes", "validation", source.RELEASE)
        self.stations = {key: source._Station(key, row, "evaluate") for key, row in entries.items()}

    def load(self, site, year):
        require(site in self.stations and year in route.YEARS, "unassigned diagnostic")
        st = self.stations[site]
        # The original evaluator first authenticates the station, run, manifest and weather.
        m, fields, _ = st.read(site, year, use="evaluate")
        w = st.index[site]["windows"][route.YEARS.index(year)]
        with st.shard_lock:
            path = st.shard(site)
        with zipfile.ZipFile(path) as z:
            for name in ("start", "origin", "annual", "cut", "labels", "aux"):
                a = unified.unpack(file_bytes(z, w["prefix"], name, m))
                meta = m["files"][name]
                require(len(a) == meta["fields"] and unified.fingerprint(a) == meta["arrays"], "array receipt " + name)
                fields[name] = a
        state = fields["start"]
        source.check_origin(state, fields["origin"], m["input"], st.index[site], w)
        last = {k: np.asarray(v[-1]) for k, v in fields["annual"].items()}
        require(
            state.keys() == fields["cut"].keys() == last.keys()
            and unified.fingerprint(state) == w["start"]
            and unified.fingerprint(last) == w["end"] == m["end"],
            "restart state",
        )
        np.testing.assert_array_equal(fields["annual"]["column.clock"], m["before"] + np.arange(1, 6) * 17520)
        for key, v in fields["annual"].items():
            np.testing.assert_array_equal(v[0], fields["cut"][key])

        # Reuse the reference audit only, without exposing a validation Source as a train Source.
        class Packet:
            stations = self.stations

            def read(self, s, y):
                require((s, y) == (site, year), "different packet")
                return m, fields, last

        example, meta = source.Source.sample(Packet(), site, year)
        return example, meta, fields["labels"], m["files"]["origin"]["arrays"]
