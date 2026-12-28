# Process and validation evidence

For the measured results and their limits, start with the
[validation overview](../validation.md). The records in this directory
describe specific source revisions, experiments and supported configurations.

| Question | Reference |
| --- | --- |
| How were the annual outputs evaluated? | [Scientific criteria](paper_scientific_acceptance_policy.md) and [numerical tolerances](numeric_tolerance_ledger.md) |
| Can annual means hide differences in growth? | [Year-end stocks and water supply](pft14_growth_and_supply.md) and [recalculation script](pft14_forward_screen.py) |
| How were gradients tested? | [Detailed methods](pft14_gradient_validation.md) and [recalculation script](pft14_gradient_cpu_readback.py) |
| Which process paths were considered? | [SECHIBA](sechiba_pft14_branch_microcase_matrix.md) and [STOMATE](stomate_branch_microcase_matrix.md) |
| What crosses a restart boundary? | [Year handoff](restart_year_handoff_audit.md) and [parameter and state contracts](parameter_state_closeout_plan.md) |
| What evidence would support broader equivalence? | [PFT14 criteria](pft14_equivalence_delivery_contract.md) and [original validation sequence](pft14_completion_execution_plan.md) |

Trace names and paths under `outputs/`, `traces/` and `fortran_source/ORCHIDEE/`
identify external artifacts or source locations. Their presence in a ledger
does not imply that the files are included in the repository. Dated audits
describe the configuration at the time of each comparison.
