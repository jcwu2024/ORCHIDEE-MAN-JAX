"""Station metadata only. Resolve the frozen campaign before importing its reader."""

# The two frozen sets are disjoint. All stations must still pass the upstream
# pure-train roster check and the source, package and forcing checks.
D5 = ("021.0-111.0", "221.0-089.0", "101.0-091.0", "285.0-089.0", "221.0-087.0", "281.0-089.0")
D6 = (
    "249.0-113.0",
    "141.0-075.0",
    "101.0-117.0",
    "297.0-089.0",
    "177.0-095.0",
    "281.0-087.0",
    "323.0-083.0",
    "319.0-073.0",
)
# Original six paired pilots and the separately verified snow-free transition.
PANEL = ("249.0-113.0", "141.0-075.0", "021.0-111.0", "101.0-117.0", "221.0-089.0", "101.0-091.0", "285.0-089.0")


# Independent full-JAX controls on a frozen training-only D9 snapshot.
# No new D9 indices are created. Each request still has to pass the original pair gates.
ATLAS = {
    "273.0-101.0": ("native-273.0-101.0-01", "2a88dfb4e8ab8899ec136e19e43d83ca23278f395939ac46c97814659eabd785"),
    "247.0-113.0": ("native-247.0-113.0-01", "81a19c762d1c1993519be715a610d4b8c935c6b577b61455f5fc76194820a1e1"),
    "261.0-105.0": ("native-261.0-105.0-01", "9bea9262c205f72ff7d4b3785772cb1f7f9412f884f6fd801e72e799783a662f"),
    "253.0-111.0": ("native-253.0-111.0-01", "ab8414cbbf95dbbdb0c45f79980fa7751c47b94177b24a340ee579df9577cf5b"),
}
CASES = (*D5, *D6, *ATLAS)


def campaign(site):
    if site in D5:
        return ""
    if site in D6 or site in ATLAS:
        # Select the existing shared dependencies. Atlas inputs have their own authenticated reader.
        return "expand_837c9fb5"
    raise ValueError("no registered site identity or whole native reference")


def select():
    """A single-site invocation can never inherit the wrong archive from its parent."""
    import argparse
    import os
    import sys

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--case", choices=CASES)
    args, _ = parser.parse_known_args()
    if args.case is None:
        if not any(k in sys.argv for k in ("-h", "--help")):
            parser.error("--case is required")
        return
    if "research.monthly_coarse_graining.multisoil_common" in sys.modules:
        raise RuntimeError("run a station in a fresh process before importing study readers")
    os.environ["ORCHIDEE_HYBRID_CAMPAIGN"] = campaign(args.case)
