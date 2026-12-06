"""Run/replay the declared development-only packet scheduling experiment.

Ordinary Python; paths resolve relative to this source. All arrays needed to
inspect the outcomes are stored together per product/scenario/realization.
Existing completed records are checked and reused; --verify recomputes them.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from pathlib import Path
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,csv,hashlib,json,platform,sys
import numpy as np
from dynamic_link_transport import simulate_delivery
from product_observations import make_raw,topology,hold_time

ROOT=Path(__file__).resolve().parent.parent
EXP=ROOT/'baseline/实验'
sys.path.insert(0,str(EXP))
from src.error_aware_observer import run

PROTOCOL=ROOT/'configs/dynamic_development_protocol.json'
OUTPUT=ROOT/'results/dynamic_development'
SYSTEMS={'gps':1,'galileo':2,'bds3':3}
SOURCES=['src/run_dynamic_development.py','src/dynamic_link_transport.py',
         'src/link_scheduler.py','src/product_observations.py',
         'baseline/实验/src/error_aware_observer.py',
         'baseline/实验/src/network_model.py','baseline/实验/src/numerics.py']

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def inside(relative):
    path=(ROOT/relative).resolve()
    if not path.is_relative_to(ROOT):raise ValueError('Path outside project')
    return path

def degree(mask,pairs,n):
    return np.bincount(pairs[:,mask].ravel(),minlength=n)

def support_trace(obs,result,cfg,n):
    pairs=obs['ij'];i,j=pairs;K=len(obs['time_s'])
    previous=np.full(len(i),-10000,int)
    quarantined=np.zeros(n,bool)
    short=np.zeros((K,n),np.int16);legal=np.zeros_like(short)
    for k in range(K):
        available=obs['available'][k]
        gap=k-previous
        valid=available&(gap>0)&(gap<=cfg['algorithm']['history_max_gap_steps'])
        short[k]=degree(valid&(gap<=2),pairs,n)
        snapshot=quarantined|(result['events'][k]==1)
        # Number of valid incident measurements from peers not quarantined in
        # the frozen current round. These are support opportunities, not votes.
        e=valid&~snapshot[j]
        legal[k]+=np.bincount(i[e],minlength=n).astype(np.int16)
        e=valid&~snapshot[i]
        legal[k]+=np.bincount(j[e],minlength=n).astype(np.int16)
        ready=result['events'][k]==2
        previous[ready[i]|ready[j]]=-10000
        previous[available]=k
        quarantined=result['states'][k]==2
    return short,legal

def execute(task):
    row,system,scenario,rep,verify,identities=task
    protocol=json.loads(PROTOCOL.read_text(encoding='utf-8'))
    cfg=protocol['base_configuration'];day=row['date'].replace('-','')
    product_path=inside(row[system+'_prepared_file'])
    input_hash=sha(product_path)
    if input_hash!=row[system+'_prepared_sha256']:raise ValueError('Input hash mismatch')
    output=OUTPUT/f'{day}_{system}_{scenario["name"]}_{rep:04d}.npz'
    expected={'protocol_sha256':sha(PROTOCOL),'source_sha256':identities,
              'product':product_path.relative_to(ROOT).as_posix(),
              'product_sha256':input_hash}
    if output.exists():
        with np.load(output,allow_pickle=False) as f:
            saved_meta=json.loads(str(f['metadata_json']))
            if saved_meta['identity']!=expected:raise ValueError('Saved identity differs: '+output.name)
            if not verify:return output.name,saved_meta['metrics'],'reused'
    elif verify:
        raise FileNotFoundError(output)
    with np.load(product_path,allow_pickle=False) as f:
        product={k:f[k] for k in ('x','time_s','positions_km','satellites')}
    seed_day=int(day)*10+SYSTEMS[system]
    raw=make_raw(cfg,seed_day,scenario,rep,product)
    pairs,visible,distance=topology(product['positions_km'],cfg['public_protocol']['neighbors'],6371.)
    np.testing.assert_array_equal(pairs,raw['ij'])
    K,n,_=raw['x'].shape
    delay_rng=np.random.default_rng(np.random.SeedSequence([cfg['experiment_seed'],seed_day,rep,260]))
    delay_uniform=delay_rng.random(visible.shape)
    arrays={k:raw[k] for k in ('x','ij','time_s','satellites','z','sigma','available',
                              'beta','contamination','original_available')}
    arrays.update(distance_km=distance,delay_uniform=delay_uniform)
    metrics=[];scale=cfg['public_protocol']['reference_ns'];dt=cfg['dt_s']
    start=int(cfg['fault']['epoch_s']/dt)
    threshold=cfg['metrics']['threshold_ns']*scale
    for mi,(mode_name,mode) in enumerate(protocol['modes'].items()):
        delivery=simulate_delivery(pairs,n,raw['time_s'],visible,distance,
                                   raw['available'],raw['z'],raw['sigma'],mode,delay_uniform)
        for key,value in delivery.items():
            if key not in ('z','sigma'):arrays[f'network{mi}_{key}']=value
        if mi==0:
            np.testing.assert_array_equal(delivery['available'],raw['available'])
            np.testing.assert_array_equal(delivery['z'][raw['available']],raw['z'][raw['available']])
        obs=dict(ij=pairs,time_s=raw['time_s'],available=delivery['available'],
                 z=delivery['z']/scale,sigma=delivery['sigma']/scale,
                 geom=np.zeros_like(delivery['sigma']),hw=np.zeros_like(delivery['sigma']))
        degrees=np.array([degree(mask,pairs,n) for mask in delivery['available']])
        arrays[f'network{mi}_fresh_degree']=degrees.astype(np.int16)
        for method_index,label in enumerate(protocol['methods']):
            local=deepcopy(cfg);method=label
            if label=='recovery_huber':
                method='no_error';local['algorithm']['history_rate']=0.
            result=run(obs,local,method)
            short,legal=support_trace(obs,result,local,n)
            arrays[f'network{mi}_method{method_index}_short_support']=short
            arrays[f'network{mi}_method{method_index}_legal_support']=legal
            for key,value in result.items():
                arrays[f'network{mi}_method{method_index}_{key}']=value
            error=raw['x'][:,:,0]-result['estimate'][:,:,0]*scale
            error-=error.mean(axis=1,keepdims=True)
            rmse=np.sqrt(np.mean(error**2,axis=1))
            arrays[f'network{mi}_method{method_index}_phase_rmse_ns']=rmse
            onset=hold_time(rmse,threshold,start,cfg['metrics']['hold_steps'],dt)
            post=raw['time_s']>=cfg['fault']['epoch_s']
            stress=post&(raw['time_s']<10800)
            weight_degree=np.zeros((K,n))
            for k in range(K):
                weight_degree[k]=np.bincount(pairs[0],result['weights'][k],minlength=n)+np.bincount(pairs[1],result['weights'][k],minlength=n)
            status=delivery['packet_status']
            row_out=dict(day=day,system=system,scenario=scenario['name'],repetition=rep,
                network=mode_name,method=label,nodes=n,
                tail_mean_rmse_ns=float(rmse[-cfg['metrics']['tail_steps']:].mean()),
                disturbance_mean_rmse_ns=float(rmse[stress].mean()),
                post_fault_rmse_p95_ns=float(np.quantile(rmse[post],.95)),
                post_fault_rmse_p99_ns=float(np.quantile(rmse[post],.99)),
                threshold_ns=threshold,offline_attained=int(np.isfinite(onset)),
                offline_onset_s=float(onset) if np.isfinite(onset) else None,
                offline_confirmation_s=float(onset+(cfg['metrics']['hold_steps']-1)*dt) if np.isfinite(onset) else None,
                detection_events=int((result['events']==1).sum()),
                release_events=int((result['events']==2).sum()),
                post_fault_quarantine_node_epochs=int((result['states'][post]==2).sum()),
                fresh_neighbor_support_fraction=float((degrees[post]>=3).mean()),
                temporal_detector_support_fraction=float((short[post]>=3).mean()),
                valid_peer_support_fraction=float((legal[post]>=3).mean()),
                effective_weight_degree_mean=float(weight_degree[post].mean()),
                effective_weight_degree_p05=float(np.quantile(weight_degree[post],.05)),
                sampled_union_disconnected_count=int((result['spectral'][:,4]>1).sum()),
                sampled_union_checks=len(result['spectral']),
                captured_packets=int(delivery['capture'].sum()),
                fresh_packets=int((status==1).sum()),delayed_rejected_packets=int((status==2).sum()),
                expired_packets=int((status==3).sum()),in_transit_at_end_packets=int((status==4).sum()),
                acquisition_blocked_edge_epochs=int(delivery['acquisition_blocked'].sum()))
            metrics.append(row_out)
    metadata={'identity':expected,'python':platform.python_version(),'numpy':np.__version__,
              'stage':protocol['status'],'method_order':protocol['methods'],
              'network_order':list(protocol['modes']),'seed_day':seed_day,'metrics':metrics,
              'units':'phase and measurement ns; observer estimates normalized; drift state per 30 s step',
              'packet_status':{'0':'not captured','1':'fresh','2':'late rejected by synchronous observer',
                               '3':'expired at delivery','4':'in transit at end'},
              'support':'Neighbor counts are necessary support opportunities, not alarm votes or convergence guarantees.'}
    if verify:
        with np.load(output,allow_pickle=False) as saved:
            if set(saved.files)!=set(arrays)|{'metadata_json'}:raise AssertionError('Saved keys differ')
            for key,value in arrays.items():
                if value.dtype.kind in 'fc':
                    np.testing.assert_allclose(value,saved[key],rtol=1e-10,atol=1e-11,equal_nan=True,err_msg=key)
                else:np.testing.assert_array_equal(value,saved[key],err_msg=key)
            for old,new in zip(saved_meta['metrics'],metrics):
                for key,value in new.items():
                    if isinstance(value,float):np.testing.assert_allclose(value,old[key],rtol=1e-10,atol=1e-11)
                    elif value!=old[key]:raise AssertionError('Metric differs: '+key)
    else:
        arrays['metadata_json']=np.array(json.dumps(metadata,ensure_ascii=False,allow_nan=False))
        temp=output.with_suffix('.tmp')
        with temp.open('wb') as f:np.savez_compressed(f,**arrays)
        temp.replace(output)
    return output.name,metrics,'verified' if verify else 'computed'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    if args.workers<1 or (args.limit is not None and args.limit<1):raise ValueError('positive counts required')
    protocol=json.loads(PROTOCOL.read_text(encoding='utf-8'))
    if protocol['reserved_test_execution_allowed']:raise ValueError('Development protocol cannot authorize reserved tests')
    with (ROOT/'configs/dataset_manifest.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['role']=='development']
    if len(rows)!=4:raise ValueError('Expected four registered development dates')
    identities={s:sha(ROOT/s) for s in SOURCES}
    tasks=[(row,system,sc,rep,args.verify,identities) for row in rows for system in SYSTEMS
           for sc in protocol['scenarios'] for rep in protocol['repetitions']]
    total=len(tasks)
    if args.limit:tasks=tasks[:args.limit]
    if not args.verify:OUTPUT.mkdir(exist_ok=True,parents=True)
    print('DYNAMIC_DEVELOPMENT_START',len(tasks),'of',total,'input records',flush=True)
    allrows=[];manifest=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(execute,t) for t in tasks]
        for number,future in enumerate(as_completed(futures),1):
            filename,records,status=future.result();allrows.extend(records)
            manifest.append(dict(file='results/dynamic_development/'+filename,sha256=sha(OUTPUT/filename),outputs=len(records)))
            print('DYNAMIC_DEVELOPMENT_PROGRESS',number,'/',len(tasks),filename,status,flush=True)
    allrows.sort(key=lambda r:(r['day'],r['system'],r['scenario'],r['network'],r['method']))
    if len(tasks)==total:
        for name,content in [('metrics.csv',allrows),('records.csv',sorted(manifest,key=lambda r:r['file']))]:
            path=OUTPUT/name
            if not args.verify:
                with path.open('w',encoding='utf-8-sig',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(content[0]));w.writeheader();w.writerows(content)
            else:
                with path.open(encoding='utf-8-sig',newline='') as f:saved=list(csv.DictReader(f))
                if len(saved)!=len(content):raise AssertionError('Summary row count differs')
                for old,new in zip(saved,content):
                    for key,value in new.items():
                        if isinstance(value,float):np.testing.assert_allclose(value,float(old[key]),rtol=1e-10,atol=1e-11)
                        elif ('' if value is None else str(value))!=old[key]:raise AssertionError('Summary differs')
    print('DYNAMIC_DEVELOPMENT_'+('VERIFIED' if args.verify else 'COMPLETE'),
          len(tasks),'inputs',len(allrows),'outputs','FULL' if len(tasks)==total else 'SUBSET',flush=True)

if __name__=='__main__':main()
