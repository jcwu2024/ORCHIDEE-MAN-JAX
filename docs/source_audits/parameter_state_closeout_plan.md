# Parameter and state handoff

A comparison starts by binding the selected site's effective configuration,
parameter values, forcing and source clock. Restart fields must be compared
at the phase where they are consumed. Equal year-end totals alone cannot
establish that the following year read the intended state.

| Entry path | Required evidence |
| --- | --- |
| Cold start | Initialization runs once before the first physical step. |
| File restart | The driver, SECHIBA and STOMATE files describe the same site and source step. The first step reads their state and the new year's forcing. |
| Continuous simulation | The previous state and context reach the next step without repeating initialization. |

## Conditional reference soil carbon (C56)

For configurations using reference soil organic carbon (`refSOC`), the
field must survive initialization, transfer and restart. Its conditional
presence is separate from the 93 standard scientific fields. The local
file round trips cover the 14- and 2-PFT layouts used by the tests.
The four WATCHOUT coefficients arrive from forcing.

See the [SECHIBA field definitions](sechiba_state_field_contract.yaml),
[STOMATE state ledger](stomate_restart_state_ledger.md) and
[year boundary checks](restart_year_handoff_audit.md) for phase-specific
details and limits.
