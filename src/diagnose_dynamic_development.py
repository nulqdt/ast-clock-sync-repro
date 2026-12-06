"""Replay all four Galileo no-added-fault T0 development records for diagnosis.

The subset was chosen after inspecting development results. Node selection is
offline by largest late-window error. Neither choice changes an observer run.
"""
from pathlib import Path
import argparse,csv,hashlib,json,sys
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
EXP=ROOT/'baseline/实验'
sys.path.insert(0,str(EXP))
sys.path.insert(0,str(EXP/'improvement'))
from diagnostic_observer import run

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true')
    parser.add_argument('--extend',action='store_true',help='Extend derived diagnostics after exact comparison of all existing arrays')
    args=parser.parse_args()
    protocol_path=ROOT/'configs/dynamic_development_protocol.json'
    cfg=json.loads(protocol_path.read_text(encoding='utf-8'))['base_configuration']
    scale=cfg['public_protocol']['reference_ns']
    folder=ROOT/'results/dynamic_development'
    files=sorted(folder.glob('*_galileo_normal_0000.npz'))
    if len(files)!=4:raise ValueError('Exactly four complete Galileo development cases required')
    arrays={};summaries=[]
    for case,path in enumerate(files):
        with np.load(path,allow_pickle=False) as f:saved={k:f[k] for k in f.files}
        metadata=json.loads(str(saved['metadata_json']))
        if metadata['network_order'][0]!='T0_geometry':raise ValueError('T0 index changed')
        obs={k:saved[k] for k in ('ij','time_s')}
        obs['available']=saved['network0_available']
        obs['z']=np.where(obs['available'],saved['z']/scale,np.nan)
        obs['sigma']=np.where(obs['available'],saved['sigma']/scale,np.nan)
        obs['geom']=np.zeros_like(obs['sigma']);obs['hw']=np.zeros_like(obs['sigma'])
        estimate=saved['network0_method0_estimate']*scale
        error=estimate[:,:,0]-saved['x'][:,:,0];error-=error.mean(axis=1,keepdims=True)
        node=int(np.argmax(np.mean(error[-100:]**2,axis=0)))
        arrays[f'case{case}_time_s']=saved['time_s']
        arrays[f'case{case}_satellites']=saved['satellites']
        arrays[f'case{case}_selected_node']=np.array(node)
        pairs=saved['ij'];incident=(pairs[0]==node)|(pairs[1]==node)
        for method_index,method in enumerate(('ea_adts','robust')):
            result=run(obs,cfg,method,trace=True)
            for key in ('estimate','weights','events','states','admitted','phase_resets','history_final'):
                np.testing.assert_array_equal(result[key],saved[f'network0_method{method_index}_{key}'],
                                              err_msg=path.name+':'+method+':'+key)
            d=result['diagnostic']
            estimate=result['estimate']*scale
            error=estimate[:,:,0]-saved['x'][:,:,0];error-=error.mean(axis=1,keepdims=True)
            drift=estimate[:,:,1]-saved['x'][:,:,1]*cfg['dt_s'];drift-=drift.mean(axis=1,keepdims=True)
            weights=d['final_weight'][:,incident].sum(axis=1)
            delta=error[:,pairs[0]]-error[:,pairs[1]]
            energy=np.sum(error**2,axis=1)
            rayleigh=np.divide(np.sum(d['final_weight']*delta**2,axis=1),energy,
                               out=np.full(len(error),np.nan),where=energy>0)
            arrays[f'case{case}_method{method_index}_error_rayleigh']=rayleigh
            trace=np.full((len(error),10),np.nan)
            trace[:,0]=error[:,node];trace[:,1]=drift[:,node]
            trace[:,2]=weights;trace[:,3]=d['node_update'][:,node,0]*scale
            trace[:,4]=d['node_valid_neighbors'][:,node]
            for k in range(len(error)):
                mask=incident&d['admission'][k]
                if mask.any():
                    trace[k,5]=d['huber'][k,mask].mean()
                    trace[k,6]=d['history_before'][k,mask].mean()
                    trace[k,7]=np.abs(d['innovation_phase'][k,mask]).mean()*scale
                    trace[k,8]=d['pre_normalization'][k,mask].mean()
                trace[k,9]=result['events'][k,node]
            arrays[f'case{case}_method{method_index}_node_trace']=trace
            summaries.append(dict(input_file=path.relative_to(ROOT).as_posix(),input_sha256=sha(path),
                day=path.name[:8],satellite=str(saved['satellites'][node]),method=method,
                tail_node_rmse_ns=float(np.sqrt(np.mean(error[-100:,node]**2))),
                final_phase_error_ns=float(error[-1,node]),
                tail_mean_incoming_weight=float(weights[-100:].mean()),
                tail_mean_huber=float(np.nanmean(trace[-100:,5])),
                tail_mean_history=float(np.nanmean(trace[-100:,6])),
                tail_mean_absolute_innovation_ns=float(np.nanmean(trace[-100:,7])),
                tail_median_lambda2=float(np.median(result['spectral'][-10:,1])),
                tail_minimum_lambda2=float(np.min(result['spectral'][-10:,1])),
                tail_median_error_rayleigh=float(np.nanmedian(rayleigh[-100:])),
                maximum_product_phase_increment_ns=float(np.abs(np.diff(saved['x'][:,node,0])).max()),
                initial_product_drift_ns_per_step=float(saved['x'][1,node,1]*cfg['dt_s']),
                late_product_drift_ns_per_step=float(np.mean(saved['x'][-100:,node,1])*cfg['dt_s']),
                detector_events=int((result['events'][:,node]==1).sum())))
        # One-contact graphs make local quality-history normalization an
        # identity. Check the resulting matching-graph equivalence directly.
        for mode_index in (2,4):
            for key in ('estimate','weights','events'):
                np.testing.assert_allclose(saved[f'network{mode_index}_method0_{key}'],
                                           saved[f'network{mode_index}_method1_{key}'],rtol=1e-10,atol=1e-11)
    identity={'selection':'All four Galileo no-added-fault T0 development records; outcome-selected diagnostic subset',
              'node_selection':'Largest mean squared phase error over final 100 epochs under OMCO',
              'columns':['phase_error_ns','drift_error_ns_per_step','incoming_weight_sum',
                         'phase_update_ns','valid_neighbors','mean_huber','mean_history_before',
                         'mean_absolute_phase_innovation_ns','mean_pre_normalization','event'],
              'methods':['ea_adts','robust'],'input_files':{p.name:sha(p) for p in files},
              'protocol_sha256':sha(protocol_path),'source_sha256':sha(Path(__file__)),
              'diagnostic_observer_sha256':sha(EXP/'improvement/diagnostic_observer.py'),
              'equivalence':'Exact replay of saved observer arrays; matching-graph OMCO/Huber equivalence checked'}
    output=folder/'galileo_normal_diagnosis.npz'
    arrays['metadata_json']=np.array(json.dumps(identity,ensure_ascii=False))
    if args.verify:
        with np.load(output,allow_pickle=False) as f:
            if set(f.files)!=set(arrays):raise AssertionError('Diagnostic keys differ')
            for key,value in arrays.items():
                if value.dtype.kind in 'fc':np.testing.assert_allclose(value,f[key],rtol=1e-10,atol=1e-11,equal_nan=True)
                else:np.testing.assert_array_equal(value,f[key])
    else:
        if output.exists():
            if not args.extend:raise FileExistsError('Existing diagnosis protected; use --verify')
            with np.load(output,allow_pickle=False) as old:
                for key in old.files:
                    if key!='metadata_json':np.testing.assert_array_equal(old[key],arrays[key])
                oldmeta=json.loads(str(old['metadata_json']))
                if oldmeta['input_files']!=identity['input_files']:raise AssertionError('Inputs changed')
        temp=output.with_suffix('.tmp')
        with temp.open('wb') as f:np.savez_compressed(f,**arrays)
        temp.replace(output)
        with (folder/'galileo_normal_diagnosis.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    for row in summaries:print(json.dumps(row,ensure_ascii=False),flush=True)
    print('DYNAMIC_DIAGNOSIS_'+('VERIFIED' if args.verify else 'COMPLETE'),
          '4 records; exact diagnostic replay; no observer parameter change',flush=True)

if __name__=='__main__':main()
