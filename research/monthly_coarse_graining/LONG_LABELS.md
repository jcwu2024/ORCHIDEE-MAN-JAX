# Fixed 24-year training labels

The experiment extends the existing training-only long physical panel to
the first 24 consecutive source years (1963–1986, 8760 days, 420480
half-hours) for the three sites with an admitted 48-year base trajectory.
The fixed full denominator remains the four selected training sites.

| Site | Physical long-horizon status | Label scope |
| --- | --- | --- |
| 021.0-111.0 | 48-year control admitted | Five ordinary 24-year training arms |
| 189.0-093.0 | 48-year control admitted | Five ordinary 24-year training arms |
| 083.0-113.0 | 48-year weather and 20-year thermal gates failed | Retain physical exclusion |
| 313.0-079.0 | 48-year control admitted | Five ordinary 24-year training arms |

The arms are the original training `FIT_ARMS` from `daily_fit.py` and
`ARMS` from `daily_labels.py`: `base`, `vc90`, `vc110`, `slow_minus`,
`slow_plus`. No mixed hold-out arm, validation or test trajectory is
created or opened, and no trajectory label after 1986 is generated. Each
arm begins independently at the original 1962 year-end checkpoint from
`shared_20261219/long_panel/cases/<site>` (source clock 35040). The
24-year endpoint is at clock 455520. Training itself is outside this
experiment.

## Source procedure

`long_labels.py` binds the genuine completed 48-year physical base
receipt and its independently verified first-six-year source case. It
loads that same long numeric case through `compact_package` and
`compact_run.read_case`, slices only its first 8760 consecutive days with
`compact_run.interval`, and compiles the original
`daily_labels.simulate` unchanged. Every arm uses the source four physical
parameter values multiplied by the ordinary arm factors. A new call of
the compiled function starts from the original initial state rather than
continuing another arm. `daily_labels.simulate` calls
`compact_model.advance(..., trace=True)` for each source day in a single
`lax.scan`, obtains the physical half-hour `humrel`, `qsurf`, `growth`,
`stempdiag`, `shumdiag`, GPP, conductance, active gate and surface flux
labels, and retains its native daily carbon and water/energy diagnostics.
The original annual firstcall is only triggered by the source calendar.
All annual and half-hour inputs remain live and no teacher trajectory is
replayed to construct new readouts.

The source label readout is the original `daily_labels.py` implementation,
including the entry/end humidity and surface humidity assignment at every
new day. The underlying source process gates remain those in the unchanged
`compact_model`, `compact_heat`, `compact_water`, `compact_carbon`,
`compact_exchange` and native time/input admission. The fixed JAX physics
tree is `6219279e75803ed1d36847771e56e18689a55001` and the research checkout
on `research/efficient-differentiable-hybrid` was at
`861d3ccb80247fae83924296d8d897c971ea7063` when admitted. The main-tree code
graph is stale and the research paths are missing; relevant actual source
reads include `daily_labels.simulate/run/validate`,
`daily_fit.labels`, `compact_run.audit/interval/read_case`,
`long_panel.verify_control` and `long_shared.fixed_physics`.

## Required numerical checks and outputs

For each independent arm, the existing public `compact_run.audit` and
`daily_labels.validate` enforce native balance and calendar gates,
including the full daily clocks, original water/energy/carbon closure
thresholds, finite labels, entry/end temporal continuity of humidity and
surface humidity, zero GPP in inactive assimilation frames, integrated
half-hour GPP consistent with daily GPP, and physical plant-stock
consistency. Then every label/daily field for the same first 2190 days is
compared with the corresponding existing ordinary training arm from the
same frozen station in `compact_20261219/panel/labels`. Floating values
use absolute `1e-8, rtol=0` and discrete values match exactly. Explicit
source assimilation, carbon, moisture availability, root and uptake gates
and daily/half-hour GPP-zero predicates are reported with denominators and
mismatches. The base arm also compares all daily fields and zero-GPP
predicates over the entire first 8760 days against the independently
accepted `long_panel/control/<site>` physical base. The original
`daily_labels.compare_base` runs on that same interval.

Each successful arm is stored once through `compact_package.save_npz` and
its hash, parameter readback, timing, source and script identities,
original audit, same-arm six-year prefix parity and (for base) full
24-year control comparison are recorded. All successful arrays are
reloaded via `daily_fit.labels` using the original format-1 `run.json`
contract and verified exactly on every field shape, dtype and value. The
long label directory binds the long numeric case's original case digest,
not the former six-year case digest. A new checkify/audit/readback failure
is recorded with its stage, original error and traceback; the other
independent ordinary arms continue. Failed arms do not enter the admitted
`arms` table and no incomplete arm is asserted as a training target.

All results remain under
`E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/shared_20261219/long_labels/`.
Each station's `labels/<site>/run.json` and `*.npz` files use the original
public training label schema. `manifest.json` reports the fixed four sites,
20 planned site/arm slots including the five slots excluded by physical
admission, and the 15 eligible labels. It records per-station and per-arm
state, source archive hashes, parameter readback, comparisons, timing,
working set, failures and all appropriate denominators. There is no
second large label copy.

CPU20 is reserved one site at a time with ORCJAX CPU x64,
`PJRT_NPROC=1`, single-thread OMP/OpenBLAS/MKL and the existing task-local
`tmp/long-panel-20261219` cache. Heavy launches and new arms wait for free
virtual memory above 8 GiB. Process peak working set and synchronized
original timing are measured. The standard command, once per fixed
eligible site in order, is:

```powershell
$x = 'E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/shared_20261219'
conda run --no-capture-output -n ORCJAX python -m research.monthly_coarse_graining.long_labels --root E:/ORCHIDEE-MAN-JAX --panel E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/compact_20261219/panel --physical "$x/long_panel" --output "$x/long_labels" --cache tmp/long-panel-20261219 --cpu 20 --site 021.0-111.0
```

The three focused helper tests passed (0.30 s, peak 56.4 MiB), covering
the explicit source gate mismatch even inside numeric tolerance, the
full base comparison restricted to 24 years, and the strict training
schema and arm/period scope. Ruff lint and formatting checks passed.
`unit-tests.json` records the test command and source identities.
## Completed 24-year training window

All fifteen physically eligible (site, ordinary arm) pairs completed and
passed the original numerical and readout gates. They retain the fixed
planned denominator of 20 combinations, of which five at 083 remain
physical exclusions. There were no new arm failures. All successful
labels finish at source clock 455520 and the public `daily_fit.labels`
reload reproduces every field exactly.

| Site | Ordinary arms passed | Base/vc90/vc110/slow−/slow+ GPP-zero days | Site CPU s | Site wall s | Peak MiB | NPZ bytes |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 021 | 5/5 | 60 / 81 / 80 / 60 / 69 | 646.31 | 711.47 | 978.32 | 321845825 |
| 189 | 5/5 | 0 / 0 / 0 / 0 / 0 | 637.17 | 688.65 | 980.59 | 280685716 |
| 313 | 5/5 | 608 / 476 / 669 / 663 / 567 | 623.28 | 1592.88 | 979.64 | 325808809 |

The 313 wall time includes the deliberate resource wait for system free
virtual memory above 8 GiB before the first heavy calculation. The
threshold was kept in place during the wait. Each arm contains the 54
original label and daily fields. All 3,644,160 compared first-six-year
label values and 586,920 explicit gate values per arm agreed exactly,
for a total of 54,662,400 label values and 8,803,800 gate values. Across
the three base trajectories, 2,338,920 full 24-year daily values and 26,280
explicit zero-GPP predicates agreed exactly with their independently
admitted full physical control. Every archive was also SHA256-verified
against its final station receipt. The fifteen final archives occupy
928,340,350 bytes with no additional scientific array copies. Exact
commands, parameter readback and per-arm timing/closure/identity are in
the per-site `run.json` files and aggregate manifest. The three helper
tests and final Ruff checks passed. Research HEAD at completion was
`99c0f611e82c1e360d8161308c9745589d283bc9`, with the unchanged fixed
underlying JAX physical tree.
