"""Analyze saved metadata only; never load scientific arrays or import JAX."""
import csv
import datetime
from decimal import Decimal
import json
import math
from pathlib import Path
import statistics

OUT=Path(__file__).resolve().parent
RAW=OUT/'terminal-15941055'
PROTOCOL=RAW/'protocol'


def seconds(value):
    days,clock=(value.split('-',1) if '-' in value else ('0',value))
    total=Decimal(days)*86400
    parts=clock.split(':')
    total+=sum(Decimal(x)*(Decimal(60)**i) for i,x in enumerate(reversed(parts)))
    return total


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    rows=list(csv.DictReader((RAW/'sacct-all-rows.psv').read_text().splitlines(),delimiter='|'))
    parents=[r for r in rows if r['JobIDRaw']=='15941055']
    assert len(parents)==1
    parent=parents[0]
    allocation_rows=list(csv.DictReader((RAW/'sacct-parent.psv').read_text().splitlines(),delimiter='|'))
    allocation_parent=next(r for r in allocation_rows if r['JobIDRaw']=='15941055')
    assert parent['State'] not in ('PENDING','RUNNING','COMPLETING','CONFIGURING')
    assert parent['AllocCPUS']=='48' and parent['NNodes']=='12'
    assert dict(x.split('=',1) for x in parent['AllocTRES'].split(','))=={'billing':'48','cpu':'48','node':'12'}
    elapsed=Decimal(parent['ElapsedRaw']); coreh=elapsed*48/3600
    assert Decimal(parent['CPUTimeRAW'])==elapsed*48
    admissions=[read(p) for p in PROTOCOL.glob('admission-[0-9]*.json')]
    rankreports={p.parent.name:read(p) for p in PROTOCOL.glob('rank-*/report.json')}
    workers={str(p.relative_to(PROTOCOL)):read(p) for p in PROTOCOL.glob('rank-*/workers/cpu*/report.json')}
    ranks_ready=[read(p) for p in PROTOCOL.glob('ready-[0-9]*.json')]
    terminals=[read(p) for p in PROTOCOL.glob('terminal-[0-9]*.json')]
    failures={p.name:read(p) for p in PROTOCOL.glob('failure-*.json')}
    report=rankreports.get('rank-0',{})
    gates=report.get('gates',[])
    failed_gates=[g for g in gates if g.get('passed') is not True]
    finite_tolerance_only=all(g.get('role')=='GPU_exploratory' and bool(g.get('failures'))
        and all(f.get('reason')=='tolerance' for f in g['failures'])
        and math.isfinite(g.get('max_abs',float('inf'))) and math.isfinite(g.get('max_bound_ratio',float('inf'))) for g in failed_gates)
    counts={}
    for role in ('CPU_scalar_strict','GPU_exploratory','frozen_reset_strict'):
        selected=[g for g in gates if g.get('role')==role]
        ids=[g['task_id'] for g in selected]
        assert len(set(ids))==len(ids) and all(0<=i<2048 for i in ids)
        assert all(g['source_point_id']==g['task_id']%64 for g in selected)
        failed_sources=sorted({g['source_point_id'] for g in selected if g['passed'] is not True})
        observed_sources=sorted({g['source_point_id'] for g in selected})
        counts[role]={'compared_tasks':len(selected),'passed_tasks':sum(g['passed'] is True for g in selected),
          'failed_tasks':sum(g['passed'] is not True for g in selected),'compared_unique_sources':len(observed_sources),
          'failed_source_indices':failed_sources,'source_ids_whose_all_actual_compared_tasks_passed':sorted(set(observed_sources)-set(failed_sources)),
          'compared_leaves_values':sorted({g.get('compared_leaves') for g in selected},key=str),
          'complete_ordered_task_set':sorted(ids)==list(range(2048)),
          'source_pass_boundary':'all actual compared repeated-task gates; incomplete coverage is not a source-wide admission'}
    completed=report.get('measurement_status')=='complete'
    cleanup_certified=(len(terminals)==12 and all(t['status']=='complete' for t in terminals)
        and (PROTOCOL/'terminal.json').exists() and read(PROTOCOL/'terminal.json')['status']=='complete')
    if completed:
        assert all(c['complete_ordered_task_set'] and c['compared_leaves_values']==[760] for c in counts.values())
        assert counts['CPU_scalar_strict']['failed_tasks']==0 and counts['frozen_reset_strict']['failed_tasks']==0
    if parent['State']=='COMPLETED' and parent['ExitCode']=='0:0':
        assert completed and cleanup_certified
    metadata_by_pid={w['pid']:w for r in rankreports.values() for w in r.get('pool_workers',[])}
    metadata_by_pid.update({w['pid']:w for r in ranks_ready for w in r.get('workers',[])})
    metadata=list(metadata_by_pid.values())
    final=[w for r in rankreports.values() for w in r.get('worker_final_metadata',[])]
    ready_phase_count=sum(any(p.get('phase')=='pool_worker_ready' for p in w.get('phases',[])) for w in workers.values())
    worker_summaries=[{k:w.get(k) for k in ('pid','cpu','startup_wall_seconds','startup_CPU_user_system_seconds','scalar_compile_count','observed_persistent_cache_hits','timing','runtime_observations','optional_worker_RLIMIT_AS_gib')} for w in metadata]
    actual_cpu=seconds(parent['TotalCPU'])
    rounds=report.get('rounds',[])
    partial={}
    for op in ('run','wrapper'):
        values=[r['global_wall_seconds'] for r in rounds if r.get('operation')==op and r.get('timed_sample') is True]
        if values:partial[op]={'complete_group_samples':len(values),'seconds':values,'median_seconds':statistics.median(values),'complete_measurement':completed}
    arrays=[]
    file_times={}
    for line in (RAW/'run-file-metadata.psv').read_text().splitlines():
        name,byte_count,mtime=line.rsplit('|',2)
        file_times[name]=mtime
        if name.endswith('.pkl'):arrays.append({'remote_relative_path':name,'bytes':int(byte_count),'server_mtime_epoch':mtime,'downloaded':False,'rehash':False})
    result={'schema':'cpu48-startup-fixed-terminal-analysis-v1','job_id':'15941055','terminal_status':parent['State'],'exit_code':parent['ExitCode'],
      'parent_row_all_rows_authoritative':parent,'all_sacct_row_ids':[r['JobIDRaw'] for r in rows],
      'elapsed_seconds':int(elapsed),'allocated_CPUs':48,'nodes':12,'GPUs':0,'parent_allocated_core_hours':str(coreh),
      'unverified_CNY_at_0_05':str(coreh*Decimal('.05')),'unverified_CNY_at_0_07':str(coreh*Decimal('.07')),
      'parent_recorded_process_CPU_seconds':str(actual_cpu),'parent_recorded_user_CPU_seconds':str(seconds(parent['UserCPU'])),
      'parent_recorded_system_CPU_seconds':str(seconds(parent['SystemCPU'])),'full_parent_busy_core_equivalents':str(actual_cpu/elapsed),
      'full_parent_allocated_CPU_utilization_fraction':str(actual_cpu/(48*elapsed)),
      'accounting_scope':'exact whole-parent AllocCPUS x ElapsedRaw once; no .batch/.extern/srun added; all-rows parent TotalCPU authoritative; -X may omit aggregate CPU; MaxRSS blank/zero step is not physical-model memory zero',
      'admission_count':len(admissions),'distinct_admitted_hostnames':len({a['hostname'] for a in admissions}),
      'all_exact4_physical_keys':all(len({(c['package_id'],c['physical_core_id']) for c in a['topology']})==4 for a in admissions) and len(admissions)==12,
      'admission_release':read(PROTOCOL/'admission-release.json') if (PROTOCOL/'admission-release.json').exists() else None,
      'worker_report_count':len(workers),'worker_ready_phase_count':ready_phase_count,'ready_rank_count':len(ranks_ready),'ready_worker_metadata_count':len(metadata),
      'ready_release':(PROTOCOL/'ready-release.json').exists(),'ready_release_server_mtime_epoch':file_times.get('ready-release.json'),
      'file_mtime_scope':'server filesystem wall-clock metadata; timing samples remain rank0 monotonic, not cross-node timestamp differences',
      'terminal_rank_count':len(terminals),'parent_terminal_present':(PROTOCOL/'terminal.json').exists(),
      'cleanup_success_certified_by_all_rank_and_parent_terminals':cleanup_certified,
      'failures':failures,'rank_statuses':{k:{x:v.get(x) for x in ('status','message','elapsed_seconds','peak_rss_bytes','linux_ru_maxrss_peak_bytes','pool_resource_failure','pool_resource_policy')} for k,v in rankreports.items()},
      'measurement_complete':completed,'scientific_acceptance':False,'gate_counts_actual':counts,
      'failed_gates_finite_GPU_tolerance_only':finite_tolerance_only,
      'GPU_failed_task_counts_by_source':{str(i):sum(g['source_point_id']==i for g in failed_gates) for i in sorted({g['source_point_id'] for g in failed_gates})},
      'failure_stage':('none; complete measurement and cleanup' if cleanup_certified else 'after measurement; terminal cleanup incomplete') if completed else ('worker startup after exact12-rank admission' if not (PROTOCOL/'ready-release.json').exists() else 'post-ready model/reference/dispatch/validation; exact partial rounds and failure messages retained'),
      'metrics_complete_report':report.get('metrics'),'partial_complete_group_timing_samples':partial,'rounds':rounds,
      'first_core_seconds':report.get('first_core_seconds',next((r['global_wall_seconds'] for r in rounds if r['operation']=='run' and r.get('timed_sample') is False),None)),
      'first_wrapper_seconds':report.get('first_wrapper_seconds',next((r['global_wall_seconds'] for r in rounds if r['operation']=='wrapper' and r.get('timed_sample') is False),None)),
      'worker_startup_summaries':worker_summaries,'worker_final_metadata_count':len(final),
      'final_worker_persistent_cache_hits':[w.get('observed_persistent_cache_hits') for w in final],
      'model_arrays':arrays,'array_policy':'scientific arrays retained on server; metadata only collected; no download or bulk rehash',
      'submission_count':1,'remaining':0,'grant_state':'CLOSED','no_retry_resume_requeue_extension':True,
      'not_reached':[],
      'existing_GPU_same_work':{'job_id':'15671732','tasks':2048,'unique_sources':64,'repeats_per_source':32,'lane_days':28672,
        'core_median_seconds':81.772918770,'core_lane_days_per_second':350.629529,'wrapper_median_seconds':95.848153921,'wrapper_lane_days_per_second':299.139825,
        'GPU_plus_4auxCPU_unverified_CNY_per_hour':[2.40,2.48],'warm_wrapper_unverified_CNY_per_lane_day':[2.22861220984e-6,2.3028992835e-6],
        'scope':'historical FULL64 repeated B1024x2; no new GPU run; CPU wrapper additionally includes cross-node full serialization/shared-FS gather; boundaries differ'},
      'CPU48_unverified_CNY_per_hour':[2.40,3.36]}
    if not result['ready_release']:result['not_reached'].append('global48-worker ready release')
    if not any(r['operation']=='run' for r in rounds):result['not_reached'].append('first complete2048-task core group')
    if not any(r['operation']=='outputs' for r in rounds):result['not_reached'].append('first complete2048-task full-output gather')
    if not any(r['operation']=='wrapper' for r in rounds):result['not_reached'].append('first complete2048-task frozen-reset wrapper group')
    for role,c in counts.items():
        if not c['complete_ordered_task_set']:result['not_reached'].append(role+' complete2048x760')
    if not completed:result['not_reached']+=['complete5+5 warm timing measurement','accepted same-work CPU/GPU unit-cost comparison']
    if not result['cleanup_success_certified_by_all_rank_and_parent_terminals']:result['not_reached'].append('all-rank plus parent success cleanup certification')
    if completed:
        core=report['metrics']['core']['median_seconds'];wrapper=report['metrics']['wrapper']['median_seconds']
        result['same_work_observed_comparison']={'CPU_core_seconds':core,'CPU_wrapper_seconds':wrapper,'GPU_over_CPU_core_throughput_ratio':core/81.772918770,'GPU_over_CPU_wrapper_throughput_ratio':wrapper/95.848153921,
          'CPU_warm_wrapper_unverified_CNY_per_lane_day':[wrapper*rate/3600/28672 for rate in (2.4,3.36)],
          'full_parent_total_cost_separate':True,'scientific_acceptance':False,'boundary_limitations':result['existing_GPU_same_work']['scope']}
    result['allocation_only_parent_row']=allocation_parent
    if result['ready_release_server_mtime_epoch']:
        # request-start-local.txt confirms the server's +0800 wall-clock zone.
        zone=datetime.timezone(datetime.timedelta(hours=8))
        start=datetime.datetime.fromisoformat(allocation_parent['Start']).replace(tzinfo=zone).timestamp()
        ready=float(result['ready_release_server_mtime_epoch'])
        result['startup_to_global_ready_wall_seconds']=ready-start
        result['ready_release_server_utc']=datetime.datetime.fromtimestamp(ready,datetime.timezone.utc).isoformat()
    if final:
        def limits(values):return {'min':min(values),'max':max(values),'median':statistics.median(values)}
        result['cache_summary']={'workers_with_final_metadata':len(final),'scalar_compile_count_sum':sum(w['scalar_compile_count'] for w in final),
            'persistent_MISS_events':sum('PERSISTENT COMPILATION CACHE MISS' in e['message'] for w in final for e in w['cache_events']),
            'observed_persistent_hit_events':sum(len(w['observed_persistent_cache_hits']) for w in final),
            'claim':'48 independent lower/compile calls; no cross-worker persistent cache reuse demonstrated'}
        result['memory_summary']={'worker_postcompile_RSS_bytes':limits([w['runtime_observations']['post_compile']['RSS_bytes'] for w in final]),
            'worker_warm_RSS_bytes':limits([w['runtime_observations']['warm_complete']['RSS_bytes'] for w in final]),
            'worker_HWM_bytes':limits([w['peak_RSS_bytes'] for w in final]),
            'per_node_peak_sampled_controller_plus_workers_summed_RSS_bytes':limits([r['pool_resource_policy']['peak_observed_summed_RSS_bytes'] for r in rankreports.values()]),
            'scope':'instantaneous RSS and process HWM separated; conservative sampled sum counts shared pages repeatedly and can miss peaks; no Slurm memory reservation/RLIMIT_AS or OOM guarantee'}
        result['worker_startup_wall_seconds']=limits([w['startup_wall_seconds'] for w in final])
        result['worker_compile_seconds']=limits([w['timing']['pool_scalar_once_compile_seconds'] for w in final])
    result['terminal_scontrol_availability']={'exit_code':(RAW/'scontrol-one-line.exit.txt').read_text().strip(),
        'stderr':(RAW/'scontrol-one-line.stderr').read_text().strip(),
        'fallback':'terminal all-row sacct; original initial/running scontrol and runtime parent-allocation.txt retained; no terminal scontrol success claimed',
        'initial_collector_failure_preserved':True,'collection_recovery':'metadata collection only; no scheduler job action or new sbatch'}
    (OUT/'terminal-analysis.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('job_id','terminal_status','exit_code','elapsed_seconds','parent_allocated_core_hours','unverified_CNY_at_0_05','unverified_CNY_at_0_07','worker_report_count','worker_ready_phase_count','ready_rank_count','terminal_rank_count','measurement_complete','gate_counts_actual','not_reached')},indent=2))


if __name__=='__main__':main()
