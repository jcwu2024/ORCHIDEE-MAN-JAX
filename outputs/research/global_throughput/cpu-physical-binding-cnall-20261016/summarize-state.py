"""Recover/verify only compact text receipts; do not open scientific arrays."""
from pathlib import Path
import hashlib,json,re,tarfile

HERE=Path(__file__).resolve().parent

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    archive=HERE/'raw-evidence.tar.gz'
    assert sha(archive)=='cb1633aab49c27b0f2a589e2bd2e5f484de2ff44b37e5f9e0fdeafe019260472'
    with tarfile.open(archive) as stream:
        manifest=json.load(stream.extractfile('raw-source-manifest.json'))
        for member in stream.getmembers():
            path=(HERE/member.name).resolve(); assert HERE in path.parents and member.isfile()
        stream.extractall(HERE,filter='data')
    for item in manifest['files']:
        assert sha(HERE/item['name'])==item['sha256'],item['name']
    row=(HERE/'sacct-parent.psv').read_text().strip().split('|')
    assert row[0]=='15895364' and row[1]=='PENDING'
    status=(HERE/'job-scontrol-final.txt').read_text()
    assert 'JobState=PENDING Reason=Resources' in status
    node=(HERE/'target-node-final.txt').read_text()
    allocated=int(re.search(r'CPUAlloc=(\d+)',node)[1]); total=int(re.search(r'CPUTot=(\d+)',node)[1])
    visibility=(HERE/'occupancy-visibility-config.txt').read_text()
    assert 'PrivateData             = jobs' in visibility
    proposal=HERE/'PROPOSED_CPU4_N32_PILOT.sh'
    assert sha(proposal)=='3c638d1d37960c640494a43bab46296a007fe70601b10e56f8381def01c852cc'
    summary={'schema':'cpu_binding_cnall_single_result_v1','job_id':'15895364',
        'snapshot_utc':manifest['snapshot_utc'],'state':'PENDING','reason':'Resources','terminal':False,
        'execution_commit':'e5d4d858a7fa760b2739da47489f01222bead021',
        'proposal_sha256':'886de67a8bdf92e73425a8e1a333b95fdf35902ca8de2ffa2817d48aff19545d',
        'paid_sbatch_invocations':1,'paid_submissions_remaining':0,
        'request':{'partition':'cnall','nodelist':'ibc11b02n24','nodes':1,'tasks':1,'billable_CPUs':4,'GPUs':0,'wall_seconds':300,'exclusive':False,'no_requeue':True,'memory_reservation':None},
        'target_node_snapshot':{'CPUAlloc':allocated,'CPUTot':total,'scheduler_CPUs_remaining':total-allocated},
        'allocation_received':False,'run_root_created':False,'actual_parent_elapsed_seconds':None,
        'actual_completed_parent_charge':'not yet available; pending job has no allocation at snapshot; do not report requested CPU count as executed work',
        'allocation_step_task_cpuset_evidence':'not reached in this job',
        'physical_model_admission':{'batch':'not reached','current-cores':'not reached','unbound':'not reached','unbound-selected':'not reached'},
        'occupying_jobs_visibility':{'PrivateData':'jobs','IDs_and_end_times_visible':False,'all_visible_queue_empty':True,'release_ETA_established':False},
        'scheduler_2027_StartTime':'pending scheduling estimate only; not an actual start or credible release ETA',
        'causal_conclusion':'No new cnall allocation/topology experiment has executed. Original job15869035 task mask has3 physical keys, but allocation-vs-step-vs-task cause remains unresolved.',
        'proved_blocker':'fixed target has only3 unallocated scheduler CPUs for a4CPU request; Resources pending; no authorization to change node or create another diagnostic job',
        'raw_files_verified':len(manifest['files']),'raw_archive_sha256':sha(archive),
        'next_pilot':{'authorized':False,'submitted':False,'scope':'placement-only review candidate; production code unchanged',
            'nodelist':'ibc11b09n32','execution_commit':'bae03d9ef78726f00987737cdc58eac705a922ae','proposal_sha256':sha(proposal),
            'current_OS_topology_or_4physical_core_proof':False,'gate':'original exact package/core4 pre-JAX admission remains fatal'},
        'JAX_imported':False,'model_execution':False,'reference_arrays_opened':False,
        'no_cancellation_or_live_request_change':True,'automations_created':False,'second_scheduler_job_submitted':False}
    (HERE/'result-summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:summary[k] for k in ('job_id','state','reason','snapshot_utc','raw_files_verified','target_node_snapshot','paid_sbatch_invocations','paid_submissions_remaining')},indent=2))

if __name__=='__main__': main()
