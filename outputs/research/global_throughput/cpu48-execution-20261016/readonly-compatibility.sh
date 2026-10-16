#!/bin/bash
# Login-node identity/shell/scheduler reads only; no deployment or computation.
set -u
PROJECT=/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX
printf 'utc='; date -u +%FT%TZ
printf 'host='; hostname
printf 'bash_version=%s\n' "$BASH_VERSION"
printf 'path=%s\n' "$PATH"
type -a git
whereis git
git --version
printf 'git_C_probe_begin\n'
git -C "$PROJECT" --version
printf 'git_C_probe_exit=%s\n' "$?"
printf 'canonical_cpu_git='; if [[ -x "$PROJECT/.venvs/orcjax_cpu/bin/git" ]]; then "$PROJECT/.venvs/orcjax_cpu/bin/git" --version; else printf 'not_present\n'; fi
printf 'target_checkout='; if [[ -e "$PROJECT/runtime/worktrees/global-throughput-cpu48-independent-20261016" ]]; then
  ls -ld "$PROJECT/runtime/worktrees/global-throughput-cpu48-independent-20261016"
else printf 'not_present\n'; fi
printf 'old_n32_git_usage_begin\n'
if [[ -f "$PROJECT/runtime/worktrees/global-throughput-cpu-scalar-pool-v3/scripts/hpc/slurm_global_server_cpu_4core.sh" ]]; then
  sed -n '108,132p' "$PROJECT/runtime/worktrees/global-throughput-cpu-scalar-pool-v3/scripts/hpc/slurm_global_server_cpu_4core.sh"
fi
printf 'scheduler_capacity_begin\n'
/rmprog/slurm/v22.05.7/bin/sinfo -p cnall -o '%P %a %D %t %c %m'
printf 'scheduler_capacity_end\n'
