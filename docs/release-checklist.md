# Release Checklist

The [CPU research handoff](RESEARCH_WORKFLOW.md) records the internal
validation scope. The public release still needs the checks below.

## Required Before the First Public Release

- Select and add the JAX repository license.
- Confirm whether the Fortran source may be redistributed; keep it excluded
  until that decision is documented.
- Add project authors, citation metadata, and the paper DOI when finalized.
- Run `uv sync --frozen --extra dev` from a clean source checkout.
- Run the release CI suite and `orchidee-jax inventory` against the external
  data package.
- Review the cluster-specific Slurm account, partition, wall time, memory,
  and scratch paths before a new submission.
- Reconcile the release candidate with the archived `6a006d79` forward
  results for all 669 sites. Report the 598 direct passes, two attributed
  exceedances, and 69 open cases separately. Identify the revision tested
  for any subsequent reruns.

## Repository Boundary

The supported deployment is a Git source checkout. Large scientific inputs,
Fortran references, raw traces, checkpoints, model outputs, and XLA caches are
external. Python wheels contain the model package and CLI but still require
`ORCHIDEE_REPO_ROOT` to point to a checkout containing `configs/` and
`manifests/`.

Historical paper Fortran run scripts are tracked unchanged as provenance.
They are not production launchers and their absolute cluster paths are not
portable.
