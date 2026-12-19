# Confirmation-panel physical labels

This entry point generates original compact-physics daily labels for the
frozen confirmation panel. It requires the completed `inputs.json` and
`inputs-complete.json` from confirmation input preparation, including terminal
receipts for all 16 scheduled sites. It does not choose sites, replace failures,
fit models, or use predictions. Each of `base`, `mix1`, `mix2`, `mix3`, `mix4`
starts independently from the same original six-year restart; the four frozen
per-site multipliers use the `daily_inverse` parameter order. ARJV and the
remaining site inputs are not varied.

The caller must explicitly start the command after the input inventory is
complete. The expected Windows environment is ORCJAX with CPU backend and x64,
and `PJRT_NPROC`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and
`OMP_NUM_THREADS` all set to `1`. CPU 10 is required:

```powershell
$env:JAX_PLATFORMS='cpu'; $env:JAX_ENABLE_X64='1'
$env:PJRT_NPROC='1'; $env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'
conda run --no-capture-output -n ORCJAX python -B -m research.monthly_coarse_graining.confirm_labels `
  --root E:/ORCHIDEE-MAN-JAX --panel <confirmation-panel> `
  --cache tmp/horizon_20261219/cache --cpu 10
```

`confirm_protocol.read` supplies the selection and intervention plan. Before
any simulation, all input receipt hashes, identities, terminal statuses and
admitted case paths are checked. Each admitted site then uses the existing
`compact_run.read_case`, `panel_labels.checked_input`, checkified compiler,
`daily_labels.simulate`, `compact_run.audit` and `daily_labels.validate`.
The existing public `daily_fit.labels` reader checks each committed arm. These
checks include the six-year source clock, physical closure and detailed label
continuity. Compilation, execution timing, site cost, closure and arm checks
are retained in each site's `labels/<site>/run.json`.

For the first base arm that succeeds, the ordinary public `compact_run` path
also executes the same six-year case without trace. `daily_labels.compare_base`
compares every ordinary daily field to the trace readout, and the control
receipt and maximum differences are saved. Failed earlier sites remain in the
denominator; this control does not replace any site. The independent control's
own run receipt records its separate compilation and execution costs.

Each arm is committed with the existing `panel_labels` pending-file journal.
A restart verifies the existing contract and complete arm readback before
continuing; it can recover a verified pending journal. An incomplete NPZ with
no journal, an ambiguous transaction, or a changed source requires inspection
and is never silently accepted. A terminal site failure retains its reason and
the hashes of previously completed arms; it is not automatically retried or
substituted. A sampled watchdog aborts the process at a 2.5 GiB peak working
set, so the cap is monitored rather than a guarantee against a transient
overshoot between samples. An interrupted run may require transaction review.

`labels.json` preserves the complete ordered denominator, input inventory SHA,
selection SHA, source hashes and per-site status, case receipt, case and arm
digests. `labels-complete.json` seals its SHA only after every site is terminal
and the input contract is rechecked. If interruption occurs between writing
the inventory and its seal, a restart reconstitutes the site receipts and
seals only an identical inventory. `confirm_labels.roster(panel)` returns the
verified `(labels_dict, labels_sha)` and checks both inventories, source
versions, site and arm order, case identities, origins, parameters and run
metadata. It deliberately does **not** open or hash the arm NPZ files: the
consumer must independently verify each NPZ digest and readback before use.

Development verification used synthetic temporary receipts and metadata only;
no confirmation or historical scientific label files were read and no physical
simulation was launched.
