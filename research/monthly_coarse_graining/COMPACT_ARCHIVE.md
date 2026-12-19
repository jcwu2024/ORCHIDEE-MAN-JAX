# Spatial panel from retained C108 year-end packets

The panel is based on the archived 1962 year-end checkpoint of the frozen
production `6a006d79808fc4a14f967239fd4938bc7e5ecbfe` (C108). The historic
packet supplies the initial conditions at source clock 35040. New runs start
in 1963 and generate their own trajectories using the current research
source. The archive selection uses site identity, recoverability and static
physical admission only. The historical GPP, NPP, biomass and scientific
acceptance values are excluded from candidate screening and sampling.

## Local inventory

The C108 production ran 669 sites during 1961–2010. Its 653-site rolling
001–082 campaign retains all 32,650 year-end checkpoints in compressed
archives on `E:`. Rolling 001–010 have 8 sites per batch and can be found
through the first ten `rolling-*` entries of
`outputs/reviews/main-physics-20261207/exceedance-distribution/annual-inputs-proof.json`.
The listed annual files are used solely to locate their adjacent batch
archive and its separate archive receipt. The final archived attempt of
rolling 001 is 001-a03. Rolling 011–082 have 573 unique sites and all
28,650 annual checkpoints enumerated with member path and SHA-256 under
`outputs/reviews/main-physics-20261205/explore-rolling/handoff/*.backed-up.json`.
Their archives are in that campaign's `batches/` directory. The 72 later
archives total 3,156,889,838 bytes and have the size declared by their
receipts; original calibrated `run.def` files for all 573 sites were
independently hash-checked during inventory.

The original two eight-site pilot groups are separate from the 653-site
rolling inventory. Their retained loose packages are `outputs/e8-17080612`
and `outputs/e8-17089798-raw`. The former includes the Linux 331 prefix
through 1988; its full formal Windows trajectory is retained separately at
`outputs/reviews/main-physics-20261201/first-eight-recovery/331/windows-331-runs.tar.gz`.
The panel uses the common rolling archive format and its enclosing SHA-256
receipt so that recovery is uniform across all sampled sites.

## Frozen assignment

`compact_archive.inventory` enumerates the 653 rolling archive sites.
`static_screen` reads the original canonical `sechiba_start.nc` adjacent to
the calibrated `run.def`, screening for USDA texture `njsc=2`, full PFT14,
zero reference nonbiological fraction, peat carbon and snow fields, and
free drainage equal to one. The current compact mineral-water domain
requires `njsc=2` in `compact_prepare.check_domain`; static reference values
are a prescreen and actual selected annual states undergo separate checks.
Nine previously specified sites are excluded by the complete landpoint ID,
including the 109 and 359 development cases and seven originally held-out
sites. Eight previously specified sites appear in the separate pilot group,
and 359.0-071.0 appears in the rolling pool. Of the 653 rolling sites, 372
did not have reference `njsc=2`, one was previously assigned, and 280 were
eligible in 94 spatial blocks.

The center coordinate represented by `XXX.0-YYY.0` is
longitude `XXX-180`, latitude `YYY-90`, in degrees. Fixed 10-degree blocks
are the integer floor of each signed coordinate divided by 10. A sorted
block list is permuted once using NumPy `default_rng(20261219)`. The first
56 blocks are selected without replacement, and one site is randomly
drawn from the sorted list inside each selected block. The first 32 sites
form training, the next 8 validation, and the final 16 testing. All 56
selected sites therefore occupy distinct blocks. No replacement draw is
performed after freezing. A site's full ID is used in the bundle, folder
and group list, including different latitude cells with a common longitude.

The unique frozen `selection.json` (SHA-256
`9a10065cc71f78500422e11572a108bab9a6dfd1382f4b4b0d724045e89b3ef1`)
is under the canonical project root at
`outputs/research/monthly_coarse_graining/compact_20261219/panel`.
It records every screened candidate's outcome, all accepted static
coordinates and source references, the selected sites and blocks, the
original ordered groups, and the source archive identities. Provenance and
later domain failures never change those assignments.

## Archive recovery and admission

For the chosen 56 stations, 44 distinct archive SHA-256 values were
recomputed from the local compressed files against their recorded archive
receipts. The reader streams the tar and retains only each selected site's
1962 checkpoint/journal and materialized `used_run.<hash>.def`, together
with the archive's member manifest and site-staging receipt. Every retained
member matches the archived numerical byte count and digest. The original
calibrated `run.def` is checked against its independent site-staging member
and retained separately. The historical C108 source fingerprint
`9e189d2353ddbeeaec75a3948bb6a67483ed4d2ad35e13a4213ea86ae9a09949`
is verified against the corresponding 111 Git archive source/config files.

Only the digest-checked and locally trusted original checkpoint pickle is
loaded. Its metadata is compared to the paired JSON journal, including
run identity, years, site, PFT layout and materialized deck path. Both
historical years must be complete, the second entry must have zero
handoff gaps and clock 35040, and the current `driver_year_handoff_state_gaps`
and `validate_source_clock_packet_cursor` must succeed. The actual restart
`hydrol_previous_step_state.njsc` must still be 2. All four materialized
physiological parameters and Arjv are read from that deck and compared with
the original calibrated run definition.

All 56 recovered bundles passed these gates. Their original bytes are
at `panel/archive/<full-site-id>/` as `start.pkl`, `summary.json`,
`used_run.def` and `original_run.def`. A control bundle under
`panel/bundles/<full-site-id>/` contains original `start.pkl`, original
materialized `used_run.def` and a SHA-identified `manifest.json` compatible
with `compact_driver.bundle_inputs` and `compact_package.export`. It binds
the current physical package/configuration to the original clock and
parameters and identifies the historical producer separately. The 1963
forcing file SHA-256 is
`9b4a223a2c821791c5ba30730ff6ba05ea6cc2372cf3888557ab7b21bbff69d2`.
Each `panel/bundle-receipts/<full-site-id>.json` is a terminal result
(`admitted` or `excluded` with a reason). The archive layer is distinct
from the subsequent warm atmosphere, complete effective context and compact
column `check_domain` admission and current physical label generation.

`panel/archive-run.json` records every recovered station in the frozen
group order, current runtime identity, archive member and digest receipts,
and historical source verification. Its SHA-256 is
`964115a858f3fd47613ad3a3632de0f6cb9ffa7e8de659496043686cd60a18da`.
All 56 archived and bundle file hashes were independently read back,
including 56 original deck and 56 original journal copies, and each
per-station receipt matches the aggregate record. The archive copies
total 21,798,696 bytes and the control bundle copies 20,091,200 bytes.
Peak working set for recovery was 263.96 MiB; per-station recovery loop
wall time was 57.93 s, excluding initial runtime/source/forcing verification.

## Reproduction

Run from the research checkout with ORCJAX, CPU 12, JAX x64 and
`PJRT_NPROC=1`. Use a fresh panel directory to reproduce the selection;
the original selection and assignments are immutable.

```powershell
$env:PJRT_NPROC='1'
$newPanel='E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/compact_20261219/panel-rerun'
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.compact_archive select --root 'E:/ORCHIDEE-MAN-JAX' --panel $newPanel --cpu 12
conda run -n ORCJAX --no-capture-output python -B -m research.monthly_coarse_graining.compact_archive bundles --root 'E:/ORCHIDEE-MAN-JAX' --panel $newPanel --cpu 12
```

Selection used script SHA-256
`45e4293f3c25b0aceefceff5c7898a05729b0cc6750aa84d5e63bc2a662b6ee8`.
Before the recovery run an unused `import hashlib` was removed. The
delivered source and recovery-run script SHA-256 are
`e74e5172b80c9babe6d13ab939367d0dc954d8bf0b1f78ca9ae0ba237cf153c6`.
The deterministic site selection code is otherwise identical. The two
lightweight tests verify deterministic disjoint block assignment, streamed
site-specific member selection and rejection of changed archive or member
digests. Both passed, with Ruff checks and formatting passing.

The independent historic annual table
`outputs/reviews/main-physics-20261207/exceedance-distribution/annual-inputs.csv.gz`
contains the four production/reference annual carbon metrics for all 33,450
point-years, and `spatial/sites.csv` there gives their spatial locations
and classifications. They remain available for historical context. The
new panel selection has no dependence on either historic output metric
or weather-derived rain or radiation statistics. Future wet and dry
window evaluation can use newly generated physical boundaries and the
locally retained annual original DIM2 meteorological files, with a fixed
independent rule for chronological intervals.
