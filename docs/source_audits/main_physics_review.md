# Physical process comparisons

Process comparisons use matched forcing, parameter values, incoming state
and source time. A comparison of two freely evolving trajectories can reveal
a divergence. To identify a difference in a process calculation, evaluate
both implementations on the same inputs and check how the next process
consumes the result. See the [validation overview](../validation.md) for the
annual comparison and the [process index](README.md) for individual checks.

## Stage24 — explicit snow mass removal

The branch at `src_sechiba/explicitsnow.f90:349` depends on the cumulative
mass interval at the point of removal. With requested removal `R` smaller
than the bottom-layer mass, only that layer is affected. Reaching another
layer requires `R` to be at least the bottom-layer mass.

The density test `xrhosmax = 750` controls whether an update runs. It does
not constrain the density after the update. A universal bound on removal
would also need to hold for the supported restart states, transfers, phase
changes and sublimation. That bound has not been established. The
[branch classification](pft14_arm_dispositions_sechiba.yaml) therefore
retains this case as conditional. Neither activation in the paper simulations
nor a numerical defect has been established for this branch.
