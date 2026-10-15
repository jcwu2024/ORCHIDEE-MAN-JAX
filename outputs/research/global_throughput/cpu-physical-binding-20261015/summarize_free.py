"""Summarize only metadata/text diagnostic receipts; no scientific arrays."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    source = json.loads((HERE / 'free-source-manifest.json').read_text())
    for item in source['files']:
        assert sha(HERE / item['name']) == item['sha256'], item['name']
    parent = (HERE / 'free-sacct-parent.psv').read_text().strip().split('|')
    assert parent[:5] == ['15878262', 'COMPLETED', '0:0', '6', '4']
    statuses = dict(line.split('\t') for line in (HERE / 'free-v1/variant-exit-codes.tsv').read_text().splitlines())
    variants = []
    for name in ('batch', 'current-cores', 'unbound', 'unbound-selected'):
        item = json.loads((HERE / 'free-v1' / (name + '.json')).read_text())
        assert not item['JAX_imported'] and not item['model_execution']
        cg = item['cgroup']
        variants.append({'label': name, 'exit_code': int(statuses.get(name, '0')),
            'allocation_cpuset_path': cg['allocation']['path'],
            'allocation_cpuset_files': cg['allocation']['files'],
            'allocation_physical_keys': item['allocation_physical_keys'],
            'step_cpuset_path': cg['step']['path'], 'step_cpuset_files': cg['step']['files'],
            'step_physical_keys': item['step_physical_keys'],
            'task_affinity': item['task_affinity'], 'task_physical_keys': item['task_unique_physical_keys'],
            'selection': item.get('selection'), 'selected_task_affinity': item.get('selected_task_affinity'),
            'physical_model_admission': item['physical_model_admission']})
    selected = json.loads((HERE / 'free-v1/unbound-selected.json').read_text())
    assert selected['all_workers_bound_inside_proven_allocation']
    workers = []
    for probe in selected['stdlib_worker_probes']:
        item = json.loads((HERE / 'free-v1/unbound-selected-workers' / f"cpu{probe['cpu']}.json").read_text())
        assert item['selected_task_affinity'] == [probe['cpu']]
        assert probe['single_cpu_bound_and_proven'] and probe['returncode'] == 0
        workers.append({'cpu': probe['cpu'], 'pid': item['pid'], 'actual_bound_affinity': item['selected_task_affinity'],
            'allocation_verified': item['selection']['allocation_membership_verified'],
            'current_cgroup_verified': item['selection']['current_cgroup_membership_verified'],
            'JAX_imported': item['JAX_imported'], 'model_execution': item['model_execution']})
    pin = json.loads((HERE / 'execution-code-pin.json').read_text())
    v2 = json.loads((HERE / 'execution-code-pin-v2.json').read_text())
    current_sources = []
    for item in pin['files']:
        path = ROOT / item['path']
        proposed = next(record for record in v2['files'] if record['path'] == item['path'])
        assert sha(path) == proposed['sha256']
        current_sources.append({'path': item['path'], 'free_execution_v1_sha256': item['sha256'],
            'current_source_sha256': sha(path), 'matches_free_execution_v1': sha(path) == item['sha256'],
            'matches_proposed_execution_v2': True})
    summary = {'schema': 'cpu_physical_binding_diagnostic_result_v1',
        'execution_commit': pin['execution_commit'], 'research_base_commit': pin['base_commit'],
        'proposed_execution_commit': v2['execution_commit'],
        'v2_change_scope': v2['change_scope'], 'v2_compute_executed': False,
        'hwloc_view_limitation': 'v1 default view is cpuset-filtered; its L# cannot verify the abstract47-50 hypothesis. Proposed v2 also captures --whole-system read-only, without changing affinity.',
        'free_job': {'job_id': parent[0], 'state': parent[1], 'exit_code': parent[2],
                     'parent_elapsed_seconds': int(parent[3]), 'allocated_CPUs': int(parent[4]),
                     'TRES': parent[5], 'node': parent[6], 'abstract_CPU_IDs': '0-3'},
        'raw_files_verified': len(source['files']), 'variants': variants,
        'stdlib_workers': workers, 'all_three_variants_exit_zero': all(value == '0' for value in statuses.values()),
        'free_node_scope': 'ibtest01: observed 28 OS logical CPUs; scheduler advertises28. This is not ibc11b02n24 OS112 evidence.',
        'findings': ['same-job allocation and all step cpusets explicitly constrain CPUs0-3, four package/core keys',
                     'cores and none bindings both preserve four physical keys on this node',
                     'verified selection stays within job/current step masks; four stdlib children each bind one distinct CPU',
                     'no task-affinity loss reproduced on this topology; neither none nor selector is a validated production fix for the failed cnall node'],
        'current_sources': current_sources,
        'test_fixture_correction': {'local_tests_passed': 15,
            'detail': 'post-v1 test input0,1,4,5(two physical keys) changed to0,1,2,4(three keys); v2 also adds optional whole-system hwloc metadata; no core algorithm change or free rerun',
            'execution_pin_test_bytes_preserved': True},
        'production_launcher_or_admission_changed': False, 'scientific_source_changed': False,
        'JAX_imported': False, 'model_execution': False, 'paid_submissions': 0,
        'cnall_validated': False, 'cnall_proposal': {'authorized': False,
            'command': 'bash /WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/outputs/research/global_throughput/cpu-physical-binding-20261015/PROPOSED_CNALL_DIAGNOSTIC.sh',
            'cwd': '/WORK/liwei_work/jcwu/ORCHIDEE-MAN-JAX/runtime/worktrees/global-cpu-physical-binding-v2',
            'execution_commit': v2['execution_commit'], 'nodes': 1, 'tasks': 1, 'billable_CPUs': 4,
            'GPUs': 0, 'wall_seconds': 300, 'nodelist': 'ibc11b02n24', 'exclusive': False,
            'no_requeue': True, 'memory_reservation': None,
            'node_reason': 'reproduce known OS112 topology and original affinity failure; may queue on busy target',
            'worst_case_core_hours': 4*300/3600, 'rates_verified': False,
            'worst_case_CNY_at_0.05': 4*300/3600*0.05,
            'worst_case_CNY_at_0.07': 4*300/3600*0.07,
            'proposal_sha256': sha(HERE / 'PROPOSED_CNALL_DIAGNOSTIC.sh')},
        'remaining_uncertainty': 'original failed job has no saved job/step cgroup masks; need same-node allocation/step/task evidence before claiming a fix or changing request/billing',
        'scontrol_terminal_collection': 'job aged out before final scontrol fetch; initial/terminal monitor and sacct/inside-job snapshots retained'}
    (HERE / 'result-summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True)+'\n', encoding='utf-8', newline='\n')
    print(json.dumps({'free_job': summary['free_job'], 'raw_files_verified': summary['raw_files_verified'],
        'all_three_variants_exit_zero': summary['all_three_variants_exit_zero'],
        'stdlib_worker_count': len(workers), 'cnall_validated': False, 'paid_submissions': 0}, indent=2))


if __name__ == '__main__':
    main()
