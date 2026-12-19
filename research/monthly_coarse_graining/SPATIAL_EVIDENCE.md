# Spatial evidence export

`python -m research.monthly_coarse_graining.spatial_evidence` checks completed
shared-assessment reports against their source data and writes a new directory
containing `summary.json` and `sites.csv`. It is read-only with respect to its
inputs and does not train or run the model. For example:

```text
python -m research.monthly_coarse_graining.spatial_evidence \
  --candidate pre=PATH_TO_PRE_REPORT --candidate joint=PATH_TO_JOINT_REPORT \
  --group train --panel PATH_TO_PANEL --output NEW_OUTPUT_DIRECTORY --cpu 23
```

The group can be `train`, `validation`, or `test`. Test requires `--freeze`
pointing to the `frozen.json` produced by `shared_selection`. Before reading a
test candidate report or target data, the tool checks the frozen selection and
protocol and binds each requested name to its authorized fingerprint. It then
checks the actual candidate fingerprint against that name. Non-test runs reject
`--freeze`. The output directory must not already exist. Inputs must be complete
reports with the same physical roster and physics, and the current evaluator
and physical target source files must match their recorded hashes.

The original roster and terminal receipts are checked, including planned sites
that failed or were excluded. Fit receipts, selected checkpoint hashes, case
and target provenance, arm parameters, prediction and physical file hashes,
and calendar are rechecked. NPZ extraction reads only `obs` and `clock`; end
files are hashed but not decompressed. All daily diagnostics and complete-site
spatial scores are independently recalculated and checked against the report.
An integrity mismatch aborts the export; it is not counted as a model failure.
For a partially failed model site, successful arms retain their daily evidence,
while the site has no formal A/D score. Failed arms and physical sites retain
their status and reason in the CSV.

CSV rows represent candidate, site and arm. Fluxes are cumulative over six
years; stocks are final values. `percent` is signed relative to the physical
value and is empty if that value is zero. The exact-zero counts are for GPP;
true zeros are physical zeros correctly predicted. Complete-site per-variable
trajectory and intervention response errors use the predeclared physical-base
normalization. Direction fields include the physical and predicted changes,
the informative threshold and sign match. Summary direction counts report
both the informative denominator and correct count. The summary provides each
candidate's planned/status counts, complete-site equal-weight A/D statistics,
the physical-base GPP-zero strata (at least 30 versus fewer), and the same
statistics on the intersection of complete sites. Timing, memory and closure
are stored observations, not new performance benchmarks; arm samples exclude
other overhead. JSON records original report hashes and candidate fingerprints.

Training group results are development diagnostics, not blind validation or
test evidence. Running a held-out group requires an explicit future invocation;
the tool does not select or open other held-out groups. Training provenance is
checked against the training roster even during held-out evaluation.

## Development check, 2026-12-19

With the ORCJAX environment, one CPU (23), and BLAS/OpenMP threads set to one,
the completed `shared_20261219/train/pre` and `train/joint` reports were checked
against `compact_20261219/panel`. The export is in
`outputs/research/monthly_coarse_graining/shared_20261219/spatial_evidence/train_dev_final`
under the main project storage root. Both candidates had 32 planned sites: 29
complete, two physically failed and one physically excluded. The common set
contained 29 sites; the zero-day strata contained 10 and 19 sites. The mean
A/D were 0.18332777/0.12662921 for pre and 0.12596585/0.11065870 for joint.
This was a training-only diagnostic. The export recorded 7.16 CPU seconds and
62.8 MiB peak working set for its final run on Windows; these numbers describe
the evidence reader, not model inference. No validation or test directory was
opened for this check.
