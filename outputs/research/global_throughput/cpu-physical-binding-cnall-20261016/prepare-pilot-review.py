"""Prepare a placement-only review object; never submits or imports JAX."""
from pathlib import Path
import difflib, hashlib, json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PREVIOUS = ROOT / 'outputs/research/global_throughput/cpu-scalar-pool-telemetry-fix-20261015/v3'

def main():
    original = (PREVIOUS / 'PROPOSED_SUBMISSION.sh').read_text(encoding='utf-8')
    proposed = original.replace('# Proposed one-off pilot submission. Not approved or executed by preparation.',
        '# REVIEW ONLY: placement-only candidate, not authorized or submitted.\n# ibc11b09n32 is selected for historical actual physical-core admission;\n# its current OS topology is unverified, and a pinned node may queue.')
    proposed = proposed.replace('--nodes=1 --ntasks=1 --cpus-per-task=4 --time=01:30:00 --no-requeue',
        '--nodes=1 --ntasks=1 --cpus-per-task=4 --time=01:30:00 --no-requeue\n  --nodelist=ibc11b09n32')
    assert proposed != original
    name = 'PROPOSED_CPU4_N32_PILOT.sh'
    (HERE / name).write_text(proposed, encoding='utf-8', newline='\n')
    diff = ''.join(difflib.unified_diff(original.splitlines(True), proposed.splitlines(True),
        fromfile='previous-v3-PROPOSED_SUBMISSION.sh', tofile=name))
    (HERE / 'pilot-submission-diff.patch').write_text(diff, encoding='utf-8', newline='\n')
    admission = json.loads((PREVIOUS / 'scalar-admission.json').read_bytes())
    review = {'schema': 'global_cpu4_historical_node_pilot_review_v1', 'authorized': False, 'submitted': False,
        'diagnostic_dependency': 'job15895364 is pending and gives no new n24 cause. This n32 placement-only proposal is independently reviewable from historical actual single-core admission plus current availability; future pilot must prove4 physical cores through the original pre-JAX gate. Completing n24 or every cluster node is not a prerequisite.',
        'code_diff': 'none; reuse existing immutable benchmark/launcher/admission; only submission wrapper comments and nodelist differ',
        'execution_commit': 'bae03d9ef78726f00987737cdc58eac705a922ae', 'execution_ref': 'codex/global-cpu-scalar-pool-v3',
        'cwd': '/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/global-throughput-cpu-scalar-pool-v3',
        'command': 'bash /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/cpu-physical-binding-cnall-20261016/' + name,
        'proposal_sha256': hashlib.sha256(proposed.encode()).hexdigest(),
        'resources': {'partition':'cnall','nodelist':'ibc11b09n32','nodes':1,'tasks':1,'billable_CPUs':4,'workers':4,'GPUs':0,
            'wall_seconds':5400,'exclusive':False,'no_requeue':True,'memory_reservation':None},
        'worst_case': {'allocated_core_hours':6,'CNY_at_0_05':0.30,'CNY_at_0_07':0.42,'rates_verified':False},
        'runtime_limits': {'pool_start_concurrency':1,'pool_start_timeout_seconds':1200,'pool_command_timeout_seconds':300,
            'pool_memory_abort_GiB':64,'host_MemAvailable_guard_GiB':64,'RLIMIT_AS':None},
        'identity': admission['candidate_identity'],
        'CPU_scalar_stage_sha256': admission['scalar_source']['stage_sha256'],
        'scalar_admission_sha256':'259936bb09f5d0006895b1f5ae17fa298c0baada07edcb23b2355ed892ef796a',
        'workload':admission['scalar_source']['workload'],
        'scientific_contract':'unchanged native dtypes/760 masks, atol1e-8/rtol1e-10, discrete exact, original strict CPU/reset and existing GPU exploratory policy; no scientific acceptance transfer',
        'node_evidence':'historical job15820467 OS56/CPU0 singleton SMT and actual scalar admission; current scheduler IDLE0/load0.01 at2026-10-16T02:04:07Z is availability only, not current OS/4core proof',
        'pre_JAX_gate':'existing package/core exact4 admit remains fatal before JAX or workers; new allocation must independently pass',
        'new_model_or_free_jobs':0,'reference_arrays_opened':False,'JAX_imported':False}
    (HERE / 'pilot-review.json').write_text(json.dumps(review,indent=2,sort_keys=True)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({'proposal_sha256':review['proposal_sha256'],'code_diff':review['code_diff'],'worst_case':review['worst_case']}))

if __name__ == '__main__':
    main()
