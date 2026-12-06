"""Exactly replay 180 existing OMCO records and extract offline phase budgets.

Uses all development records, not a selected failure subset. No observer,
threshold, disturbance or input is changed. --verify reproduces all diagnostics.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,csv,hashlib,json,sys
import numpy as np
from phase_correction_budget import center,decompose

ROOT=Path(__file__).resolve().parent.parent
BASE=ROOT/'baseline/实验'
sys.path.insert(0,str(BASE));sys.path.insert(0,str(BASE/'improvement'))
from diagnostic_observer import run
PROTOCOL=ROOT/'configs/development_mechanism_diagnostics.json'
OUT=ROOT/'results/development_mechanisms'
FEATURES=['prediction_error_ns','posterior_error_ns','prior_drift_error_ns_per_step',
          'feedback_ns','forcing_ns','bias_forcing_ns','supervisor_ns',
          'incoming_weight','mean_admitted_history','mean_admitted_huber',
          'valid_neighbors','previous_phase_error_ns','reference_step_residual_ns']
ENERGY=['error_rayleigh','energy_change_ns2','feedback_energy_cross_ns2',
        'forcing_energy_cross_ns2','reset_energy_cross_ns2','update_squared_norm_ns2']
SOURCES=['src/analyze_development_mechanisms.py','src/phase_correction_budget.py',
         'baseline/实验/improvement/diagnostic_observer.py',
         'baseline/实验/src/network_model.py','baseline/实验/src/numerics.py']


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read_records(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return {Path(r['file']).name:r for r in csv.DictReader(f)}


def node_edge_sum(pairs,values,n):
    return np.bincount(pairs[0],weights=values,minlength=n)+np.bincount(pairs[1],weights=values,minlength=n)


def execute(task):
    source,other,identities,verify=task
    path=(ROOT/source['file']).resolve();paired=(ROOT/other['file']).resolve()
    if not path.is_relative_to(ROOT) or not paired.is_relative_to(ROOT):raise ValueError('External path')
    if sha(path)!=source['sha256'] or sha(paired)!=other['sha256']:raise ValueError('Record hash mismatch')
    protocol=json.loads(PROTOCOL.read_text(encoding='utf-8'))
    basepath=ROOT/'configs/dynamic_development_protocol.json'
    base=json.loads(basepath.read_text(encoding='utf-8'));cfg=base['base_configuration']
    identity=dict(input_file=source['file'],input_sha256=source['sha256'],
                  history_intervention_file=other['file'],history_intervention_sha256=other['sha256'],
                  source_sha256=identities,protocol_sha256=sha(PROTOCOL),base_protocol_sha256=sha(basepath))
    dest=OUT/path.name
    if dest.exists() and not verify:
        with np.load(dest,allow_pickle=False) as f:
            meta=json.loads(str(f['metadata_json']))
            if meta['identity']!=identity:raise ValueError('Changed diagnostic identity')
        return dest.name,meta['rows'],meta['events'],'reused'
    if verify and not dest.exists():raise FileNotFoundError(dest)
    with np.load(path,allow_pickle=False) as f:saved={k:f[k] for k in f.files}
    with np.load(paired,allow_pickle=False) as f:
        removal=[f[f'network{mi}_arm2_phase_rmse_ns'] for mi in range(5)]
    savedmeta=json.loads(str(saved['metadata_json']))
    if savedmeta['method_order'][0]!='ea_adts':raise ValueError('Changed method order')
    scale=cfg['public_protocol']['reference_ns'];threshold=cfg['metrics']['threshold_ns']*scale
    n=len(saved['satellites']);K=len(saved['time_s']);pairs=saved['ij']
    tail=slice(K-protocol['tail_steps'],K);alpha=cfg['algorithm']['alpha']
    frac=protocol['persistent_fraction'];rows=[];events=[]
    arrays=dict(time_s=saved['time_s'],satellites=saved['satellites'])
    for mi,mode in enumerate(savedmeta['network_order']):
        prefix=f'network{mi}_method0_'
        available=saved[f'network{mi}_available']
        obs=dict(ij=pairs,time_s=saved['time_s'],available=available,
                 z=np.where(available,saved['z']/scale,np.nan),
                 sigma=np.where(available,saved['sigma']/scale,np.nan),
                 geom=np.zeros_like(saved['sigma']),hw=np.zeros_like(saved['sigma']))
        result=run(obs,cfg,'ea_adts',trace=True)
        for key in ('estimate','weights','events','states','admitted','phase_resets','history_final','spectral','quarantine_streak'):
            np.testing.assert_array_equal(result[key],saved[prefix+key],err_msg=path.name+':'+mode+':'+key)
        d=result['diagnostic'];trajectory=result['estimate']*scale
        feature=np.full((K,n,len(FEATURES)),np.nan);energy=np.zeros((K,len(ENERGY)))
        maxclosure=0.;modeevents=[]
        for k in range(K):
            prior=trajectory[k-1] if k else np.zeros((n,2))
            predicted=prior[:,0]+prior[:,1]
            true=saved['x'][k,:,0]
            prior_true=saved['x'][k-1,:,0] if k else saved['x'][0,:,0]
            prior_drift=saved['x'][k-1,:,1]*cfg['dt_s'] if k else np.zeros(n)
            delta_reference=center(prior_true+prior_drift-true)
            previous_error=center(prior[:,0]-prior_true)
            drift_error=center(prior[:,1]-prior_drift)
            reset=result['phase_resets'][k]*scale
            update=d['node_update'][k,:,0]*scale
            budget=decompose(pairs,d['final_weight'][k],predicted,true,
                saved['z'][k],d['admission'][k],saved['beta'][k],alpha,
                update,reset,result['events'][k]==2)
            actual=center(trajectory[k,:,0]-true)
            np.testing.assert_allclose(budget['posterior_error_ns'],actual,rtol=2e-10,atol=2e-10)
            np.testing.assert_allclose(budget['prediction_error_ns'],previous_error+drift_error+delta_reference,rtol=2e-10,atol=2e-10)
            maxclosure=max(maxclosure,float(np.max(np.abs(budget['posterior_error_ns']-actual))))
            count=node_edge_sum(pairs,d['admission'][k],n)
            local=dict(budget)
            local.update(prior_drift_error_ns_per_step=drift_error,
                         previous_phase_error_ns=previous_error,reference_step_residual_ns=delta_reference,
                         incoming_weight=node_edge_sum(pairs,d['final_weight'][k],n),
                         valid_neighbors=d['node_valid_neighbors'][k])
            for var,field in [('mean_admitted_history','history_before'),('mean_admitted_huber','huber')]:
                totals=node_edge_sum(pairs,d['admission'][k]*d[field][k],n)
                local[var]=np.divide(totals,count,out=np.full(n,np.nan),where=count>0)
            for col,key in enumerate(FEATURES):feature[k,:,col]=local[key]
            energy[k]=[budget[key] for key in ENERGY]
            for node in np.flatnonzero(result['events'][k]):
                increment=np.zeros(n)
                if result['events'][k,node]==2:increment[node]=reset[node]-update[node]
                without=actual-center(increment)
                incident=((pairs[0]==node)|(pairs[1]==node))&d['valid'][k]
                oriented=np.where(pairs[0,incident]==node,1.,-1.)*d['innovation_phase'][k,incident]*scale
                event=dict(input=path.name,network=mode,epoch=int(k),time_s=float(saved['time_s'][k]),
                    satellite=str(saved['satellites'][node]),event=int(result['events'][k,node]),
                    prediction_error_ns=float(budget['prediction_error_ns'][node]),
                    posterior_error_ns=float(actual[node]),normal_update_ns=float(update[node]),
                    reset_increment_ns=float(increment[node]),
                    individual_reset_energy_change_ns2=float(actual@actual-without@without),
                    valid_neighbors=int(d['node_valid_neighbors'][k,node]),
                    median_oriented_innovation_ns=float(np.median(oriented)) if len(oriented) else None,
                    product_phase_increment_ns=float(true[node]-prior_true[node]),
                    prior_drift_error_ns_per_step=float(drift_error[node]))
                modeevents.append(event)
        arrays[f'network{mi}_node_features']=feature
        arrays[f'network{mi}_energy_budget']=energy
        arrays[f'network{mi}_events']=result['events']
        e=feature[tail,:,FEATURES.index('posterior_error_ns')]
        bad=np.abs(e)>threshold;persist_node=bad.mean(axis=0)>=frac
        highweight=feature[tail,:,FEATURES.index('incoming_weight')]>=protocol['high_weight_degree']
        during_bad=np.divide((highweight&bad).sum(axis=0),bad.sum(axis=0),out=np.zeros(n),where=bad.sum(axis=0)>0)
        shortage=(saved[f'network{mi}_method0_short_support'][tail]<3).mean(axis=0)>=frac
        drift=np.abs(feature[tail,:,FEATURES.index('prior_drift_error_ns_per_step')])
        drift_flag=(drift*cfg['metrics']['hold_steps']>threshold).mean(axis=0)>=frac
        fullmean=float(saved[prefix+'phase_rmse_ns'][tail].mean())
        othermean=float(removal[mi][tail].mean());persistent=fullmean>threshold
        sensitive=persistent and othermean<=protocol['intervention_ratio']*fullmean
        exposure=bool(np.any((np.abs(saved['beta'][tail])>0)&d['admission'][tail]))
        normal='_normal_' in path.name
        harmful=sum(ev['event']==2 and ev['individual_reset_energy_change_ns2']>1e-12 for ev in modeevents)
        tokens=path.stem.split('_');scenario='_'.join(tokens[2:-1])
        row=dict(day=tokens[0],system=tokens[1],scenario=scenario,network=mode,nodes=n,
                 tail_mean_rmse_ns=fullmean,no_history_tail_mean_rmse_ns=othermean,
                 phase_threshold_ns=threshold,persistent_record=int(persistent),
                 persistent_nodes=int(persist_node.sum()),
                 F1_history_sensitive=int(sensitive),
                 F2_weighted_persistence=int(persistent and np.any(persist_node&(during_bad>=frac))),
                 F3_support_shortage=int(persistent and np.any(persist_node&shortage)),
                 F4_drift_discrepancy=int(persistent and np.any(persist_node&drift_flag)),
                 F5_bias_exposure=int(persistent and exposure),
                 F6_harmful_normal_reset=int(normal and harmful>0),
                 F7_unresolved_history_attribution=int(persistent and not sensitive),
                 tail_median_error_rayleigh=float(np.nanmedian(energy[tail,0])),
                 tail_mean_incoming_weight=float(feature[tail,:,FEATURES.index('incoming_weight')].mean()),
                 tail_feedback_energy_cross_ns2=float(energy[tail,2].mean()),
                 tail_forcing_energy_cross_ns2=float(energy[tail,3].mean()),
                 detections=int((result['events']==1).sum()),releases=int((result['events']==2).sum()),
                 individually_harmful_resets=harmful,max_phase_budget_closure_error_ns=maxclosure)
        rows.append(row);events.extend(modeevents)
    meta=dict(identity=identity,protocol=protocol,node_features=FEATURES,energy_columns=ENERGY,
              rows=rows,events=events,validation_dates_used=False,reserved_dates_used=False,
              exact_replay='All original observer trajectories, weights, events, states, spectra and resets matched exactly')
    arrays['metadata_json']=np.array(json.dumps(meta,ensure_ascii=False,allow_nan=False))
    if verify:
        with np.load(dest,allow_pickle=False) as f:
            if set(f.files)!=set(arrays):raise AssertionError('Diagnostic members differ')
            for key,value in arrays.items():
                if value.dtype.kind in 'fc':np.testing.assert_allclose(value,f[key],rtol=2e-10,atol=2e-10,equal_nan=True)
                else:np.testing.assert_array_equal(value,f[key])
    else:
        tmp=dest.with_suffix('.tmp')
        with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
        tmp.replace(dest)
    return dest.name,rows,events,'verified' if verify else 'computed'


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4)
    p.add_argument('--verify',action='store_true');p.add_argument('--limit',type=int)
    args=p.parse_args()
    originals=read_records(ROOT/'results/dynamic_development/records.csv')
    interventions=read_records(ROOT/'results/coherence_history_development/records.csv')
    if len(originals)!=36 or set(originals)!=set(interventions):raise ValueError('Expected 36 paired development records')
    policy=json.loads(PROTOCOL.read_text())
    if policy['validation_dates_used'] or policy['reserved_test_execution_allowed']:raise ValueError('Development only')
    identities={s:sha(ROOT/s) for s in SOURCES}
    tasks=[(originals[k],interventions[k],identities,args.verify) for k in sorted(originals)]
    if args.limit:tasks=tasks[:args.limit]
    if not args.verify:OUT.mkdir(exist_ok=True,parents=True)
    print('MECHANISM_BUDGET_START',len(tasks),'inputs',flush=True)
    rows=[];events=[];records=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for idx,future in enumerate(as_completed([pool.submit(execute,t) for t in tasks]),1):
            name,r,e,status=future.result();rows.extend(r);events.extend(e)
            records.append(dict(file='results/development_mechanisms/'+name,sha256=sha(OUT/name),outputs=len(r)))
            print('MECHANISM_BUDGET_PROGRESS',idx,'/',len(tasks),name,status,flush=True)
    if len(tasks)==36:
        rows.sort(key=lambda r:(r['day'],r['system'],r['scenario'],r['network']))
        events.sort(key=lambda r:(r['input'],r['network'],r['epoch'],r['satellite']))
        records.sort(key=lambda r:r['file'])
        for name,content in [('metrics.csv',rows),('events.csv',events),('records.csv',records)]:
            if not args.verify:
                with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(content[0]));w.writeheader();w.writerows(content)
            else:
                with (OUT/name).open(encoding='utf-8-sig',newline='') as f:old=list(csv.DictReader(f))
                if len(old)!=len(content):raise AssertionError('Summary length differs')
                for a,b in zip(old,content):
                    for key,value in b.items():
                        if isinstance(value,float):np.testing.assert_allclose(float(a[key]),value,rtol=2e-10,atol=2e-10)
                        elif a[key]!=('' if value is None else str(value)):raise AssertionError('Summary value differs')
    print('MECHANISM_BUDGET_'+('VERIFIED' if args.verify else 'COMPLETE'),len(rows),'observer records;',len(events),'events',flush=True)


if __name__=='__main__':main()
