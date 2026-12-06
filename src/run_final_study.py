"""Execute or numerically replay the fixed eight-scenario study.

Use --development-check before freezing. Reserved outcomes are admitted only
after the numerical kernels, design and selection evidence are frozen.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from concurrent.futures import ProcessPoolExecutor,as_completed
from copy import deepcopy
from datetime import datetime,timezone
import argparse,csv,json,platform
import numpy as np
from formal_study import ROOT,DESIGN,FREEZE,SYSTEMS,sha,load_design,require_freeze,construct_observations
from product_observations import topology
from dynamic_link_transport import simulate_delivery
from run_dynamic_development import support_trace
from run_validation_selection import evaluate,write_or_check
from run_external_baseline_development import compare,original_run,external_run
from coherence_history_observer import run as candidate_run


def context(check):
    d=load_design() if check else require_freeze()
    if check:
        date=d['development_check_date']
        split=json.loads((ROOT/'configs/test_split.json').read_text(encoding='utf-8'))
        assert date in split['development'] and date not in d['reserved_dates']
        with (ROOT/'configs/dataset_manifest.csv').open(encoding='utf-8-sig',newline='') as f:
            row=next(r for r in csv.DictReader(f) if r['date']==date)
        entries=[dict(date=date,role='development',system=s,file=row[s+'_prepared_file'],
                      sha256=row[s+'_prepared_sha256']) for s in SYSTEMS]
        folder=ROOT/'results/final_development_check'
    else:
        with (ROOT/'configs/final_products.csv').open(encoding='utf-8-sig',newline='') as f:entries=list(csv.DictReader(f))
        assert len(entries)==12 and all(e['role']=='reserved_test' for e in entries)
        assert {(e['date'],e['system']) for e in entries}=={(day,s) for day in d['reserved_dates'] for s in SYSTEMS}
        folder=ROOT/'results/final_study'
    return d,entries,folder


def execute(task):
    entry,case,rep,check,verify=task
    d=load_design() if check else require_freeze()
    base=json.loads((ROOT/'configs/dynamic_development_protocol.json').read_text(encoding='utf-8'))
    cfg=base['base_configuration'];ext=json.loads((ROOT/'configs/external_baseline_development.json').read_text(encoding='utf-8'))
    chrp=json.loads((ROOT/'configs/coherence_history_development.json').read_text(encoding='utf-8'))
    folder=ROOT/('results/final_development_check' if check else 'results/final_study')
    day=entry['date'].replace('-','');system=entry['system'];source=(ROOT/entry['file']).resolve()
    assert source.is_relative_to(ROOT) and sha(source)==entry['sha256']
    path=folder/f'{day}_{system}_{case["name"]}_{rep:04d}.npz'
    identity=dict(design_sha256=sha(DESIGN),product=entry['file'],product_sha256=entry['sha256'],
                  role='development_check' if check else 'reserved_test')
    if not check:identity['freeze_sha256']=sha(FREEZE)
    if path.exists():
        with np.load(path,allow_pickle=False) as f:oldmeta=json.loads(str(f['metadata_json']))
        compare(identity,oldmeta['identity'],'saved identity')
        if not verify:return path.name,oldmeta['rows'],'reused'
    elif verify:raise FileNotFoundError(path)
    with np.load(source,allow_pickle=False) as f:
        assert json.loads(str(f['metadata_json']))['role']==entry['role']
        product={k:f[k] for k in ('x','time_s','positions_km','satellites')}
    seed_day=int(day)*10+SYSTEMS[system]
    raw=construct_observations(cfg,seed_day,case,rep,product)
    pairs,visible,distance=topology(product['positions_km'],cfg['public_protocol']['neighbors'],6371.)
    np.testing.assert_array_equal(pairs,raw['ij'])
    delay_rng=np.random.default_rng(np.random.SeedSequence([cfg['experiment_seed'],seed_day,rep,260]))
    delay_uniform=delay_rng.random(visible.shape)
    arrays={k:raw[k] for k in ('x','ij','time_s','satellites','z','sigma','available','beta','contamination','original_available')}
    arrays.update(distance_km=distance,delay_uniform=delay_uniform)
    scale=cfg['public_protocol']['reference_ns'];n=raw['x'].shape[1]
    common=dict(day=day,system=system,scenario=case['name'],repetition=rep,nodes=n)
    rows=[];method_order=d['method_order'];post=raw['time_s']>=cfg['fault']['epoch_s']
    for ni,(network,mode) in enumerate(base['modes'].items()):
        delivery=simulate_delivery(pairs,n,raw['time_s'],visible,distance,raw['available'],raw['z'],raw['sigma'],mode,delay_uniform)
        for key,value in delivery.items():
            if key not in ('z','sigma'):arrays[f'network{ni}_{key}']=value
        obs=dict(ij=pairs,time_s=raw['time_s'],available=delivery['available'],z=delivery['z'],sigma=delivery['sigma'],
                 geom=np.zeros_like(delivery['sigma']),hw=np.zeros_like(delivery['sigma']))
        norm=dict(obs)
        for key in ('z','sigma','geom','hw'):norm[key]=obs[key]/scale
        degrees=np.array([np.bincount(pairs[:,mask].ravel(),minlength=n) for mask in obs['available']])
        arrays[f'network{ni}_fresh_degree']=degrees.astype(np.int16)
        packet=delivery['packet_status']
        network_values=dict(fresh_support_fraction=float((degrees[post]>=3).mean()),
            captured_packets=int(delivery['capture'].sum()),fresh_packets=int((packet==1).sum()),
            late_rejected_packets=int((packet==2).sum()),expired_packets=int((packet==3).sum()),
            pending_packets=int((packet==4).sum()),acquisition_blocked_edge_epochs=int(delivery['acquisition_blocked'].sum()))

        def save(result,method,family,normalized=False):
            estimate=result['estimate']*scale if normalized else result['estimate']
            if not np.isfinite(estimate).all():raise FloatingPointError(path.name+'/'+method)
            curve,values=evaluate(estimate,raw['x'],raw['time_s'],cfg)
            prefix=f'network{ni}_method{method_order.index(method)}_'
            for key,value in result.items():arrays[prefix+key]=estimate if key=='estimate' else value
            arrays[prefix+'phase_rmse_ns']=curve
            additional=dict(detection_events=None,release_events=None,temporal_support_fraction=None,
                            legal_support_fraction=None,mean_incoming_weight=None,union_disconnected_checks=None,
                            union_checks=None,history_release_node_epochs=None)
            if 'events' in result:
                short,legal=support_trace(norm,result,cfg,n)
                arrays[prefix+'short_support']=short;arrays[prefix+'legal_support']=legal
                additional.update(detection_events=int((result['events']==1).sum()),
                    release_events=int((result['events']==2).sum()),
                    temporal_support_fraction=float((short[post]>=3).mean()),
                    legal_support_fraction=float((legal[post]>=3).mean()),
                    mean_incoming_weight=float(2*result['weights'][post].sum(axis=1).mean()/n),
                    union_disconnected_checks=int((result['spectral'][:,4]>1).sum()),
                    union_checks=len(result['spectral']))
                if 'history_release_nodes' in result:
                    additional['history_release_node_epochs']=int(result['history_release_nodes'].sum())
            rows.append(dict(common,network=network,method=method,family=family,**values,**network_values,**additional))

        for method in d['original_controls']:
            local=deepcopy(cfg);internal=method
            if method in ('recovery_huber','quality_huber'):
                internal='no_error' if method=='recovery_huber' else 'no_recovery';local['algorithm']['history_rate']=0.
            save(original_run(norm,local,internal),method,'original',True)
        for arm in chrp['arms']:
            if arm['name'] not in d['candidate_arms']:continue
            save(candidate_run(norm,cfg,arm['method'],release_enabled=arm['release_enabled'],hold_steps=arm['hold_steps']),
                 arm['name'],'fixed_candidate',True)
        for arm in d['selected_external']:
            save(external_run(obs,family=arm['family'],process_sd_ns_per_step=arm['q'],consensus_gain=arm['alpha'],
                initial_phase_sd_ns=ext['initial_phase_sd_ns'],initial_drift_sd_ns_per_step=ext['initial_drift_sd_ns_per_step'],
                nu=ext['student_t_dof']),arm['method'],arm['family'])
    assert len(rows)==55
    meta=dict(identity=identity,rows=rows,method_order=method_order,network_order=list(base['modes']),
              seed_day=seed_day,python=platform.python_version(),numpy=np.__version__,
              units='Estimates: phase ns, drift ns/30-s step. Reference x: phase ns, backward-difference drift ns/s. Other observer diagnostics retain original normalization.',
              support='Neighbor counts are support opportunities, not votes. Product anomalies without injected faults are not instrument-labelled false alarms.')
    if verify:
        with np.load(path,allow_pickle=False) as old:
            assert set(old.files)==set(arrays)|{'metadata_json'}
            for key,value in arrays.items():
                if value.dtype.kind in 'fc':np.testing.assert_allclose(value,old[key],rtol=1e-10,atol=1e-11,equal_nan=True,err_msg=key)
                else:np.testing.assert_array_equal(value,old[key],err_msg=key)
        compare(rows,oldmeta['rows'],'metric rows')
    else:
        arrays['metadata_json']=np.array(json.dumps(meta,ensure_ascii=False,allow_nan=False))
        with path.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,**arrays)
        path.with_suffix('.tmp').replace(path)
    return path.name,rows,'verified' if verify else 'computed'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--development-check',action='store_true')
    ap.add_argument('--verify',action='store_true');ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--limit',type=int);args=ap.parse_args()
    if args.workers<1 or (args.limit is not None and args.limit<1):raise ValueError('Positive counts required')
    d,entries,folder=context(args.development_check)
    tasks=[(e,c,r,args.development_check,args.verify) for e in entries for c in d['scenarios']
           for r in (range(1) if args.development_check else range(c['repetitions_per_date_system']))]
    assert len(tasks)==(24 if args.development_check else d['reserved_input_records'])
    selected=tasks if args.limit is None else tasks[:args.limit]
    if not args.verify:folder.mkdir(parents=True,exist_ok=True)
    print('FINAL_STUDY_START','DEVELOPMENT_CHECK' if args.development_check else 'RESERVED_TEST',
          len(selected),'of',len(tasks),'paired inputs;',55*len(selected),'outputs',flush=True)
    rows=[];records=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending=[pool.submit(execute,t) for t in selected]
        for index,future in enumerate(as_completed(pending),1):
            name,values,status=future.result();rows.extend(values)
            records.append(dict(file=(folder/name).relative_to(ROOT).as_posix(),sha256=sha(folder/name),outputs=len(values)))
            if index%10==0 or index==len(selected) or args.development_check:
                print('FINAL_STUDY_PROGRESS',index,'/',len(selected),name,status,flush=True)
    if len(selected)==len(tasks):
        rows.sort(key=lambda r:(r['day'],r['system'],r['scenario'],r['repetition'],r['network'],r['method']))
        records.sort(key=lambda r:r['file'])
        write_or_check(folder/'metrics.csv',rows,args.verify);write_or_check(folder/'records.csv',records,args.verify)
        if args.verify:
            evidence=dict(status='PASS',scope='ALL_REGISTERED_OUTPUTS_RECOMPUTED',
                role='development_check' if args.development_check else 'reserved_test',
                design_sha256=sha(DESIGN),input_records=len(selected),outputs=len(rows),
                metrics_sha256=sha(folder/'metrics.csv'),records_sha256=sha(folder/'records.csv'),
                completed_utc=datetime.now(timezone.utc).isoformat(),rtol=1e-10,atol=1e-11)
            (folder/'verification.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
    print('FINAL_STUDY_'+('VERIFIED' if args.verify else 'COMPLETE'),len(rows),
          'FULL' if len(selected)==len(tasks) else 'SUBSET',flush=True)


if __name__=='__main__':main()
