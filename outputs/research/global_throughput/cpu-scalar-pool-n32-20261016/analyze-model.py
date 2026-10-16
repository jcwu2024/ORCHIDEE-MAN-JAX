"""Analyze captured model metadata only; never load or regenerate science arrays."""
from pathlib import Path
import json,statistics
e=Path(__file__).resolve().parent
run=e/'model-15897520'; r=run/'pool4'
load=lambda path:json.loads(path.read_bytes())
report=load(r/'report.json'); terminal=load(e/'model-receipts/model-terminal-receipt.json')
manifest=load(e/'model-source-manifest.json'); stages=load(r/'stage_manifest.json')['stages']
def slurm_seconds(value):
    days,clock=(value.split('-',1) if '-' in value else ('0',value))
    parts=clock.split(':')
    if len(parts)==3: hours,minutes,seconds=parts
    elif len(parts)==2: hours,minutes,seconds='0',*parts
    else: hours,minutes,seconds='0','0',parts[0]
    return int(days)*86400+int(hours)*3600+int(minutes)*60+float(seconds)
parent_cpu_seconds=slurm_seconds(terminal['TotalCPU'])
receipts=[]
for line in (run/'job.log').read_text(encoding='utf-8').splitlines():
    if line.startswith('{'):
        try: value=json.loads(line)
        except json.JSONDecodeError: continue
        if value.get('schema')=='global_cpu_child_prejax_v1': receipts.append(value)
admission=[v for v in receipts if v.get('status')=='resource_admission_passed']
def compact_compilations(values):
    return {name:{k:v.get(k) for k in ['stablehlo_sha256','cache_events','compiled_input_signature','lowered_input_signature']} for name,v in values.items()}
ready={v['cpu']:v for v in report.get('pool_workers',[])}
resources={v['cpu']:v for v in report.get('worker_resources',[])}
workers=[]
for cpu in range(4):
    path=r/f'workers/cpu{cpu}/report.json'; data=load(path) if path.exists() else {}
    metadata=resources.get(cpu,ready.get(cpu,{}))
    phases=data.get('phases',[])
    workers.append({'cpu':cpu,'started':path.exists(),'ready':cpu in ready,
        'worker_ready_event_observed':any(v['phase']=='pool_worker_ready' for v in phases),
        'phase_names':[v['phase'] for v in phases],'phases':phases,
        'status':data.get('status'),'timing':metadata.get('timing',data.get('timing',{})),
        'startup_wall_seconds':metadata.get('startup_wall_seconds'),
        'startup_CPU_user_system_seconds':metadata.get('startup_CPU_user_system_seconds'),
        'process_CPU_user_system_seconds':metadata.get('process_CPU_user_system_seconds'),
        'assigned_point_indices':metadata.get('assigned_point_indices'),
        'prepared_input_retention':metadata.get('prepared_input_retention'),
        'runtime_observations':metadata.get('runtime_observations',data.get('runtime_observations',{})),
        'peak_RSS_bytes':metadata.get('peak_RSS_bytes',data.get('linux_ru_maxrss_peak_bytes')),
        'sampled_peak_RSS_bytes':data.get('peak_rss_bytes'),
        'thread_affinity_after_compile':metadata.get('thread_affinity_after_compile'),
        'thread_affinity_after_warm':metadata.get('thread_affinity_after_warm'),
        'scalar_compile_count':metadata.get('scalar_compile_count'),
        'observed_persistent_cache_hits':metadata.get('observed_persistent_cache_hits'),
        'compilations':compact_compilations(metadata.get('compilations',data.get('compilations',{})))})
gates=report.get('gates',[])
def gate_group(fragment):
    selected=[v for v in gates if fragment in v['name']]
    return {'reached':bool(selected),'count':len(selected),'passed':sum(v.get('passed') is True for v in selected),
        'failed':sum(v.get('passed') is False for v in selected),'compared_leaves':sorted({v.get('compared_leaves',0) for v in selected}),
        'gates':selected}
timing=report.get('timing',{}); first=timing.get('B64_first_call_seconds')
core=timing.get('B64_warm_frozen_state_core'); wrapper=timing.get('B64_preprepared_wrapper_stack_transfer_materialize')
raw=[v for v in manifest['inventory'] if v['relative_path']=='pool4/raw_B64_pool_before_parity.pkl']
def metric(value):
    if value is None:return {'reached':False}
    result={'reached':True,**value}
    samples=value.get('process_CPU_samples',[])
    result['sampled_busy_core_equivalents']=[v['busy_core_equivalents'] for v in samples]
    result['sampled_parent_utilization_fraction']=[v['parent_utilization_fraction'] for v in samples]
    result['CNY_per_point_day_at_0_05']=4*value['median_seconds']/3600*.05/896
    result['CNY_per_point_day_at_0_07']=4*value['median_seconds']/3600*.07/896
    return result
analysis={'schema':'cpu_scalar_pool_n32_terminal_analysis_v1','job_id':'15897520','terminal':terminal,
    'admission_passed':bool(admission),'actual_admission_receipts':admission,
    'model_report_status':report.get('status'),'model_report_message':report.get('message'),
    'model_traceback':report.get('traceback'),'pool_resource_failure':report.get('pool_resource_failure'),
    'all_required_stages_complete':report.get('all_required_stages_complete',False),
    'persistent_pool_ready_seconds':next((v['elapsed_seconds'] for v in report.get('phases',[]) if v['phase']=='persistent_pool_ready'),None),
    'measurement_status':report.get('measurement_status'),'strict_numerical_passed':report.get('strict_numerical_passed'),
    'scientific_acceptance':False,'workers':workers,
    'pool_resource_policy':report.get('pool_resource_policy'),
    'controller_runtime_observations':report.get('runtime_observations'),
    'controller_sampled_peak_RSS_bytes':report.get('peak_rss_bytes'),
    'controller_linux_HWM_bytes':report.get('linux_ru_maxrss_peak_bytes'),
    'pool_total_process_CPU_user_system_seconds':report.get('pool_total_process_CPU_user_system_seconds'),
    'pool_CPU_total_scope':report.get('pool_CPU_total_scope'),
    'benchmark_wall_seconds':report.get('benchmark_wall_seconds'),
    'GPU_reference_gates':gate_group('GPU_reference'),
    'CPU_internal_strict':gate_group('cross_mode_server_scalar'),
    'frozen_reset':gate_group('frozen_reset_repeat'),
    'first_core_seconds':first,'first_wrapper_seconds':None,
    'first_wrapper_status':'missing: first core run then collect has no separate first-wrapper timer',
    'first_core_completed_real_points':64 if first is not None else 0,
    'first_core_completed_point_days':896 if first is not None else 0,
    'full_first_outputs_saved_remotely':bool(raw),'raw_output_files':raw,
    'warm_core':metric(core),'warm_wrapper':metric(wrapper),
    'warm_worker_execution_observed':any('warm_complete' in w['runtime_observations'] for w in workers),
    'warm_measurement_arrays_saved':core is not None and wrapper is not None,
    'stages':{name:{k:v.get(k) for k in ['status','reason','exception_type','path','sha256','measurement_status','strict_numerical_passed','checkpoint_io']} for name,v in stages.items()},
    'scientific_arrays_downloaded':False,'reference_arrays_reopened_for_analysis':False,
    'extrapolation_to_48_workers':False,'residency_48workers_192GiB':'not established',
    'workload':{'unique_real_points':64,'point_days_per_complete_run':896,'days':[[2,8],[9,15]],'halfhours_per_day':48,
        'native_output_leaves':760,'GPU_B1024_background_lane_days':28672,'same_workload_GPU_comparison':False},
    'code_changed':False,'new_jobs_submitted_by_analysis':0,
    'accounting':terminal['accounting'],'diagnostic_accounting_separate':load(e/'diagnostic-result.json')['accounting']}
analysis['full_parent_CPU_accounting']={'TotalCPU_seconds':parent_cpu_seconds,
    'average_busy_core_equivalents':parent_cpu_seconds/terminal['ElapsedRaw'],
    'allocated_CPU_utilization_fraction':parent_cpu_seconds/terminal['ElapsedRaw']/terminal['AllocCPUS'],
    'scope':'entire scheduler parent including serialized startup, compilation, validation and shutdown; not warm model utilization'}
(e/'model-result.json').write_text(json.dumps(analysis,indent=2,sort_keys=True)+'\n',encoding='utf-8')
print(json.dumps({k:analysis[k] for k in ['job_id','model_report_status','model_report_message','admission_passed','all_required_stages_complete','first_core_seconds','first_wrapper_status','accounting']},indent=2))
print('workers_ready='+str(sum(w['ready'] for w in workers)))
print('gate_summary='+json.dumps({k:{z:v[z] for z in ['reached','count','passed','failed','compared_leaves']} for k,v in analysis.items() if k in ['GPU_reference_gates','CPU_internal_strict','frozen_reset']},sort_keys=True))
