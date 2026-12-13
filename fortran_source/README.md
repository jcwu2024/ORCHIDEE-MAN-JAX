# Fortran source for component comparisons

To regenerate the reference calculations, supply the matching ORCHIDEE
source tree under `fortran_source/ORCHIDEE/`. Git ignores this directory.
The [source audits](../docs/source_audits/README.md) identify the relevant
source files, routines and line ranges. Running the JAX model uses the
[scientific inputs](../docs/data-layout.md) and requires no Fortran build.
