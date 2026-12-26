# Model outputs

This is the default output root for results, annual checkpoints and JAX
compilation caches. Set `ORCHIDEE_OUTPUT_ROOT` to use a different writable
location. Keep independent simulations in separate directories. Generated
files are ignored by Git.

See the [run guide](../docs/running.md) for checkpoint and validation commands.

## Finding and storing results

Keep each run in its own directory. These paths are relative to the output root.
Create a directory when there is material to store.

| Material | Path |
| --- | --- |
| Physical comparisons, original gates and recovery evidence | `reviews/<campaign>/<case>/` |
| Hybrid teachers, training and evaluation | `research/monthly_coarse_graining/<experiment>/` |
| New Compact, assimilation or belowground experiments | `research/<research-line>/<experiment>/` |
| Archive inventories, verification and restore instructions | `maintenance/<campaign>/` |

Record the producing commit, inputs, configuration, sites, years, parameter
sets, data split, reader and restart dependencies. Report archive integrity
separately from model accuracy. Preserve original results for unsuccessful runs.

Keep temporary exports and compilation caches separate from scientific results.
Reference shared inputs by their immutable location and checksum. Use a new
directory for a changed run. Before retiring a working copy, check active
consumers and links, verify the archive and restore a sample in a fresh
directory. Check the accompanying journal when restoring a checkpoint.
