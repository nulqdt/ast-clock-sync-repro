"""Sequential, fresh-process cost measurement of the frozen scientific code.

Run only after the main computations have stopped:
    python src/benchmark_final_methods.py --check
    python src/benchmark_final_methods.py --run

The three trials reuse the same saved input in each scenario. They are timing
repetitions, not new Monte Carlo realizations. Output includes all diagnostics
allocated by the published implementation; this is not an onboard benchmark.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
import argparse,csv,ctypes,gc,json,platform,subprocess,sys,time
import numpy as np
import pandas as pd
from formal_study import ROOT,DESIGN,sha,require_freeze
from run_external_baseline_development import original_run,external_run
from coherence_history_observer import run as candidate_run

SCENARIOS=('normal','clock_jump','storm_100')
TRIALS=3
NETWORK='T0_geometry'
SOURCE=Path(__file__).resolve()


def memory_counters():
    """OS process memory, not the sum of scientific array payloads.

    Windows PeakWorkingSetSize is a lifetime high-water mark. It cannot be
    reset at the start of the timed region. Both pre/post peaks are returned.
    """
    if os.name=='nt':
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD),
                ('PeakWorkingSetSize',ctypes.c_size_t),('WorkingSetSize',ctypes.c_size_t),
                ('QuotaPeakPagedPoolUsage',ctypes.c_size_t),('QuotaPagedPoolUsage',ctypes.c_size_t),
                ('QuotaPeakNonPagedPoolUsage',ctypes.c_size_t),('QuotaNonPagedPoolUsage',ctypes.c_size_t),
                ('PagefileUsage',ctypes.c_size_t),('PeakPagefileUsage',ctypes.c_size_t)]
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        psapi=ctypes.WinDLL('psapi',use_last_error=True)
        kernel.GetCurrentProcess.argtypes=[];kernel.GetCurrentProcess.restype=wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype=wintypes.BOOL
        c=Counters();c.cb=ctypes.sizeof(c)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(c),c.cb):raise ctypes.WinError(ctypes.get_last_error())
        return dict(current_bytes=int(c.WorkingSetSize),lifetime_peak_bytes=int(c.PeakWorkingSetSize),
                    source='Windows GetProcessMemoryInfo working set')
    # Standard-library fallback preserves meaning; current RSS is unavailable
    # on some platforms and is left blank rather than inferred from the peak.
    import resource
    peak=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform!='darwin':peak*=1024
    current=None
    if sys.platform.startswith('linux'):
        stat=Path('/proc/self/statm')
        if stat.exists():current=int(stat.read_text().split()[1])*int(os.sysconf('SC_PAGE_SIZE'))
    return dict(current_bytes=current,lifetime_peak_bytes=peak,source='resource ru_maxrss; current RSS from proc when available')


def source_record(scenario):
    if scenario not in SCENARIOS:raise ValueError('Scenario outside fixed benchmark')
    relative=f'results/final_development_check/20250710_gps_{scenario}_0000.npz'
    with (ROOT/'results/final_development_check/records.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['file']==relative]
    if len(rows)!=1:raise ValueError('Expected one previously verified development record')
    path=(ROOT/relative).resolve()
    if not path.is_relative_to(ROOT) or sha(path)!=rows[0]['sha256']:raise ValueError('Changed benchmark input')
    return path,rows[0]['sha256']


def logical_payload(arrays):
    """Bytes of distinct ndarray objects, excluding object/runtime overhead."""
    unique={id(a):a for a in arrays.values() if isinstance(a,np.ndarray)}
    return sum(int(a.nbytes) for a in unique.values())


def communication_model(method,external,contacts):
    # All counts below are modeled information transfers, never measured wire
    # traffic. Unspecified observation acquisition and protocol overhead remain
    # excluded. In particular this is NOT a complete OMCO message schedule.
    candidate=method in ('chr','chr_one_round')
    filtered=method in external
    state_messages=2*contacts
    return_messages=contacts if filtered else 0
    state_bytes=4*8*contacts  # phase/drift prediction at each endpoint
    filter_bytes=2*8*contacts if filtered else 0
    release_flag_bytes=2*contacts if candidate else 0  # one byte/endpoint flag
    if filtered:
        remaining='Shared measurement, uncertainty, timestamps, IDs, framing and transport overhead excluded; no edge covariance transmitted in the declared adapter.'
    elif method=='consensus':
        remaining='Shared measurement, timestamps, IDs and framing excluded; network size is assumed known. Count is the phase/drift state exchange component.'
    else:
        remaining=('Endpoint confidence, local normalization/weighted-degree information and supervisor/control exchanges are not assigned an unimplemented packet format; '
                   'measurement acquisition, timestamps, IDs, framing and transport overhead also excluded.')
    return dict(fresh_undirected_contacts=contacts,modeled_state_exchange_messages=state_messages,
        modeled_filter_return_messages=return_messages,modeled_state_payload_bytes=state_bytes,
        modeled_filter_return_payload_bytes=filter_bytes,modeled_chr_flag_payload_bytes=release_flag_bytes,
        modeled_known_payload_bytes=state_bytes+filter_bytes+release_flag_bytes,
        modeled_total_protocol_messages=None,modeled_total_protocol_bytes=None,
        communication_scope='Partial payload model on fresh edge opportunities; additional flags may be piggybacked. Not observed network traffic.',
        communication_unquantified=remaining)


def child(scenario,trial,method):
    d=require_freeze()
    if method not in d['method_order'] or trial not in range(TRIALS):raise ValueError('Unknown fixed trial')
    path,digest=source_record(scenario)
    cfg=json.loads((ROOT/'configs/dynamic_development_protocol.json').read_text(encoding='utf-8'))['base_configuration']
    ext=json.loads((ROOT/'configs/external_baseline_development.json').read_text(encoding='utf-8'))
    chrp=json.loads((ROOT/'configs/coherence_history_development.json').read_text(encoding='utf-8'))
    with np.load(path,allow_pickle=False) as f:
        meta=json.loads(str(f['metadata_json']))
        if meta['identity']['role']!='development_check' or meta['identity']['design_sha256']!=sha(DESIGN):
            raise ValueError('Benchmark input is not the frozen development check')
        ni=meta['network_order'].index(NETWORK);mi=meta['method_order'].index(method)
        mask=f[f'network{ni}_available']
        obs=dict(ij=f['ij'],time_s=f['time_s'],available=mask,
            z=np.where(mask,f['z'],np.nan),sigma=np.where(mask,f['sigma'],np.nan),
            geom=np.zeros(mask.shape),hw=np.zeros(mask.shape))
        expected=f[f'network{ni}_method{mi}_estimate']
    expected.setflags(write=False)
    external={r['method']:r for r in d['selected_external']}
    scale=cfg['public_protocol']['reference_ns'];normalized=method not in external
    if normalized:
        for key in ('z','sigma','geom','hw'):obs[key]=obs[key]/scale
    local=deepcopy(cfg);internal=method
    if method in ('recovery_huber','quality_huber'):
        internal='no_error' if method=='recovery_huber' else 'no_recovery'
        local['algorithm']['history_rate']=0.
    if method in external:
        arm=external[method]
        invoke=lambda:external_run(obs,family=arm['family'],process_sd_ns_per_step=arm['q'],
            consensus_gain=arm['alpha'],initial_phase_sd_ns=ext['initial_phase_sd_ns'],
            initial_drift_sd_ns_per_step=ext['initial_drift_sd_ns_per_step'],nu=ext['student_t_dof'])
    elif method in d['candidate_arms']:
        arm=next(a for a in chrp['arms'] if a['name']==method)
        invoke=lambda:candidate_run(obs,local,arm['method'],release_enabled=arm['release_enabled'],hold_steps=arm['hold_steps'])
    else:invoke=lambda:original_run(obs,local,internal)
    # Loading, decompression, normalization and parameter setup are outside
    # the measured interval. No observer warm-up run is silently discarded.
    gc.collect()
    before=memory_counters();cpu_start=time.process_time_ns();wall_start=time.perf_counter_ns()
    result=invoke()
    elapsed=(time.perf_counter_ns()-wall_start)*1e-9;cpu=(time.process_time_ns()-cpu_start)*1e-9
    after=memory_counters()
    estimate=result['estimate']*scale if normalized else result['estimate']
    np.testing.assert_allclose(estimate,expected,rtol=1e-10,atol=1e-11)
    if not np.isfinite(estimate).all() or elapsed<=0 or cpu<0:raise ValueError('Invalid result or timer')
    K=len(obs['time_s']);n=int(obs['ij'].max())+1;m=obs['ij'].shape[1]
    output_payload=logical_payload(result);inputs=logical_payload(obs)
    row=dict(scenario=scenario,input_repetition=0,timing_trial=trial,method=method,network=NETWORK,
        input_file=path.relative_to(ROOT).as_posix(),input_sha256=digest,nodes=n,samples=K,potential_edges=m,
        wall_seconds=elapsed,process_cpu_seconds=cpu,wall_ms_per_node_step=elapsed*1000/(n*K),
        cpu_ms_per_node_step=cpu*1000/(n*K),working_set_before_bytes=before['current_bytes'],
        working_set_after_bytes=after['current_bytes'],lifetime_peak_before_bytes=before['lifetime_peak_bytes'],
        lifetime_peak_after_bytes=after['lifetime_peak_bytes'],
        lifetime_peak_growth_bytes=max(0,after['lifetime_peak_bytes']-before['lifetime_peak_bytes']),
        memory_counter=after['source'],input_numpy_payload_bytes=inputs,output_numpy_payload_bytes=output_payload,
        saved_estimate_match=True,**communication_model(method,external,int(obs['available'].sum())))
    print(json.dumps(row,ensure_ascii=False,allow_nan=False),flush=True)


def hardware():
    cpu=platform.processor()
    if os.name=='nt':
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
                cpu=str(winreg.QueryValueEx(key,'ProcessorNameString')[0]).strip()
        except OSError:pass
    return dict(platform=platform.platform(),machine=platform.machine(),processor=cpu,
        logical_cpus=os.cpu_count(),python=platform.python_version(),numpy=np.__version__,
        threads={k:os.environ[k] for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})


def target_folder(relative):
    requested=Path(relative)
    path=(ROOT/requested).resolve();allowed=(ROOT/'results').resolve()
    if requested.is_absolute() or not path.is_relative_to(allowed) or path==allowed:
        raise ValueError('--output must be a relative subdirectory of results')
    return path


def check_inputs():
    d=require_freeze()
    if d['development_check_date']!='2025-07-10' or len(d['method_order'])!=11:
        raise ValueError('Benchmark design mismatch')
    evidence=json.loads((ROOT/'results/final_development_check/verification.json').read_text(encoding='utf-8'))
    if evidence['status']!='PASS' or evidence['design_sha256']!=sha(DESIGN):raise ValueError('Verified development records required')
    sources={str(source_record(s)[0].relative_to(ROOT).as_posix()):source_record(s)[1] for s in SCENARIOS}
    memory_counters()
    return d,sources


def summarize(folder,frame):
    cols=['wall_seconds','process_cpu_seconds','wall_ms_per_node_step','cpu_ms_per_node_step',
          'working_set_before_bytes','working_set_after_bytes','lifetime_peak_before_bytes',
          'lifetime_peak_after_bytes','lifetime_peak_growth_bytes','output_numpy_payload_bytes']
    grouped=frame.groupby(['scenario','method'],sort=False)
    pieces=[]
    for (scenario,method),g in grouped:
        row=dict(scenario=scenario,method=method,timing_trials=len(g))
        for col in cols:
            v=pd.to_numeric(g[col],errors='coerce')
            for name,value in [('mean',v.mean()),('median',v.median()),('minimum',v.min()),('maximum',v.max())]:
                row[col+'_'+name]=value
        pieces.append(row)
    pd.DataFrame(pieces).to_csv(folder/'summary.csv',index=False,encoding='utf-8-sig',float_format='%.17g')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true',help='Inspect inputs/counters only; no observer run or result file.')
    mode.add_argument('--run',action='store_true',help='Run 99 sequential fresh-process measurements after competing work stops.')
    mode.add_argument('--child',nargs=3,metavar=('SCENARIO','TRIAL','METHOD'),help=argparse.SUPPRESS)
    ap.add_argument('--output',default='results/computational_cost',help='Relative output directory; separate hosts may use distinct results subdirectories.')
    args=ap.parse_args()
    if args.child:child(args.child[0],int(args.child[1]),args.child[2]);return
    d,sources=check_inputs()
    if args.check:
        print('BENCHMARK_INPUT_CHECK_PASS',len(sources),'inputs;',len(d['method_order']),'methods; no timing executed')
        return
    # Require completed main numeric replay to avoid accidentally benchmarking
    # concurrently with the long reserved-study job. Other system load remains
    # an execution condition, not something this script can infer from a file.
    verification=ROOT/'results/final_study/verification.json'
    final=json.loads(verification.read_text(encoding='utf-8'))
    if final['status']!='PASS' or final['outputs']!=d['reserved_outputs'] or final['design_sha256']!=sha(DESIGN):
        raise ValueError('Complete the main study and numeric replay before cost measurement')
    for key in ('metrics_sha256','records_sha256'):
        if final[key]!=sha(ROOT/'results/final_study'/key.replace('_sha256','.csv')):raise ValueError('Main replay evidence changed')
    folder=target_folder(args.output);folder.mkdir(parents=True,exist_ok=True)
    protocol=dict(scope='Fresh-process single-thread scientific implementation timing on one fixed GPS development date.',
        scenario_order=list(SCENARIOS),network=NETWORK,methods=d['method_order'],timing_trials=TRIALS,runs=99,
        input_repetition=0,input_sha256=sources,design_sha256=sha(DESIGN),source_sha256=sha(SOURCE),hardware=hardware(),
        order='Scenario blocks; cyclically rotate method order by 3*scenario_index+timing_trial to limit fixed order effects.',
        timing='Observer call only, including its internal diagnostic arrays and spectral calculations. Imports, data I/O, normalization, parameter setup, correctness comparison and output writing excluded. No warm-up observer run discarded.',
        normalization='Centralized batch time divided by node count times sample count; not latency of a parallel onboard implementation.',
        memory='Working set includes interpreter, loaded input, expected reference trajectory, scientific libraries and observer allocations. Pre/post lifetime peaks and their increase are reported; these are not a resettable observer-only peak. Array payload excludes allocator/object overhead and is not online-state memory.',
        communication='Modeled fresh-edge phase/drift exchange component; selected filters add the declared two-scalar return, CHR adds two one-byte flags. Unimplemented supervisor/normalization exchanges and observation/transport/packet overhead are unquantified. Full protocol traffic is left blank.',
        load='Run after other experiments stop. Remaining OS scheduling, thermal and background-load effects are reflected in three repeated times; no flight-processor inference.',
        repetition='The same saved observation input is reused in all three timing trials. Parameter settings are fixed; timing repetitions are not additional scientific test realizations.')
    pfile=folder/'benchmark_protocol.json';identity=folder/'benchmark_identity.json';raw=folder/'run_metrics.csv'
    if pfile.exists():
        if json.loads(pfile.read_text(encoding='utf-8'))!=protocol:raise ValueError('Benchmark protocol/host changed; choose a separate relative output directory')
    else:pfile.write_text(json.dumps(protocol,indent=2,ensure_ascii=False),encoding='utf-8')
    if identity.exists():
        previous=json.loads(identity.read_text(encoding='utf-8'))
        if previous['status']!='COMPLETE' or previous['protocol_sha256']!=sha(pfile):raise ValueError('Changed completion identity')
        if previous['metrics_sha256']!=sha(raw) or previous['summary_sha256']!=sha(folder/'summary.csv'):raise ValueError('Changed saved benchmark data')
        print('BENCHMARK_ALREADY_COMPLETE',previous['runs']);return
    rows=[]
    if raw.exists():
        frame=pd.read_csv(raw,keep_default_na=False)
        if frame.duplicated(['scenario','timing_trial','method']).any():raise ValueError('Duplicate timing row')
        rows=frame.to_dict('records')
    done={(r['scenario'],int(r['timing_trial']),r['method']) for r in rows}
    tasks=[]
    for si,scenario in enumerate(SCENARIOS):
        for trial in range(TRIALS):
            shift=(3*si+trial)%len(d['method_order']);order=d['method_order'][shift:]+d['method_order'][:shift]
            tasks.extend((scenario,trial,method) for method in order)
    if len(tasks)!=99 or not done.issubset(set(tasks)):raise ValueError('Unexpected benchmark grid')
    print('BENCHMARK_START',99,'sequential fresh-process trials;',len(done),'already stored',flush=True)
    for scenario,trial,method in tasks:
        if (scenario,trial,method) in done:continue
        result=subprocess.run([sys.executable,'-B','-X','utf8',str(SOURCE),'--child',scenario,str(trial),method],
            cwd=ROOT,check=True,capture_output=True,text=True,encoding='utf-8')
        row=json.loads(result.stdout.strip())
        if (row['scenario'],row['timing_trial'],row['method'])!=(scenario,trial,method):raise ValueError('Wrong child identity')
        rows.append(row)
        temp=raw.with_suffix('.tmp');pd.DataFrame(rows).to_csv(temp,index=False,encoding='utf-8-sig',float_format='%.17g');temp.replace(raw)
        print('BENCHMARK_PROGRESS',len(rows),'/ 99',scenario,method,flush=True)
    frame=pd.DataFrame(rows)
    if len(frame)!=99 or frame.duplicated(['scenario','timing_trial','method']).any():raise ValueError('Incomplete benchmark')
    summarize(folder,frame)
    identity.write_text(json.dumps(dict(status='COMPLETE',runs=len(rows),protocol_sha256=sha(pfile),
        metrics_sha256=sha(raw),summary_sha256=sha(folder/'summary.csv'),completed_utc=datetime.now(timezone.utc).isoformat(),
        saved_trajectories_matched=True,scope='Measured local implementation cost; timing is not numerically reproducible across hardware or executions.'),indent=2),encoding='utf-8')
    print('BENCHMARK_COMPLETE',len(rows),'measured trials',flush=True)


if __name__=='__main__':main()
