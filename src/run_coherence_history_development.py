"""Causal history-release development experiment on existing paired inputs."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,csv,hashlib,json,platform
import numpy as np
from coherence_history_observer import run
from run_external_baseline_development import metrics,compare

ROOT=Path(__file__).resolve().parent.parent
PROTOCOL=ROOT/'configs/coherence_history_development.json'
OUTPUT=ROOT/'results/coherence_history_development'
SOURCES=['src/coherence_history_observer.py','src/run_coherence_history_development.py',
         'src/run_external_baseline_development.py','src/external_filter_observers.py',
         'baseline/实验/src/error_aware_observer.py','baseline/实验/src/network_model.py',
         'baseline/实验/src/numerics.py']


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def execute(task):
    entry,identity,verify=task
    p=json.loads(PROTOCOL.read_text(encoding='utf-8'))
    cfg=json.loads((ROOT/'configs/dynamic_development_protocol.json').read_text(encoding='utf-8'))['base_configuration']
    source=(ROOT/entry['file']).resolve()
    assert source.is_relative_to(ROOT) and sha(source)==entry['sha256']
    expected=dict(identity,input_file=entry['file'],input_sha256=entry['sha256'])
    path=OUTPUT/source.name
    if path.exists():
        with np.load(path,allow_pickle=False) as f:oldmeta=json.loads(str(f['metadata_json']))
        compare(expected,oldmeta['identity'])
        if not verify:return path.name,oldmeta['rows'],'reused'
    elif verify:raise FileNotFoundError(path)
    with np.load(source,allow_pickle=False) as f:saved={k:f[k] for k in f.files}
    old=json.loads(str(saved['metadata_json']))
    compare(old['network_order'],p['networks'])
    base=old['metrics'][0]
    common={k:base[k] for k in ('day','system','scenario','repetition','nodes')}
    scale=cfg['public_protocol']['reference_ns']
    arrays={};rows=[]
    for ni,network in enumerate(p['networks']):
        mask=saved[f'network{ni}_available']
        obs=dict(ij=saved['ij'],time_s=saved['time_s'],available=mask,
                 z=np.where(mask,saved['z']/scale,np.nan),
                 sigma=np.where(mask,saved['sigma']/scale,np.nan),
                 geom=np.zeros(mask.shape),hw=np.zeros(mask.shape))
        for mi,method in enumerate(p['reference_methods']):
            estimate=saved[f'network{ni}_method{mi}_estimate']*scale
            _,v=metrics(estimate,saved['x'],saved['time_s'],cfg)
            rows.append(dict(common,network=network,method=method,**v,
                             released_node_epochs=0,released_edge_epochs=0,
                             provenance='existing paired control'))
        for ai,arm in enumerate(p['arms']):
            result=run(obs,cfg,arm['method'],release_enabled=arm['release_enabled'],
                       hold_steps=arm['hold_steps'])
            rmse,v=metrics(result['estimate']*scale,saved['x'],saved['time_s'],cfg)
            for key,value in result.items():arrays[f'network{ni}_arm{ai}_{key}']=value
            arrays[f'network{ni}_arm{ai}_phase_rmse_ns']=rmse
            rows.append(dict(common,network=network,method=arm['name'],**v,
                released_node_epochs=int(result['history_release_nodes'].sum()),
                released_edge_epochs=int(result['history_release_edges'].sum()),
                provenance='candidate or mechanism control'))
    metadata=dict(identity=expected,python=platform.python_version(),numpy=np.__version__,
                  rows=rows,arm_order=p['arms'],network_order=p['networks'],
                  units='Saved observer states normalized by original reference_ns; drift per epoch')
    if verify:
        with np.load(path,allow_pickle=False) as f:
            assert set(f.files)==set(arrays)|{'metadata_json'}
            for key,value in arrays.items():
                if value.dtype.kind in 'fc':
                    np.testing.assert_allclose(value,f[key],rtol=1e-10,atol=1e-11,equal_nan=True,err_msg=key)
                else:np.testing.assert_array_equal(value,f[key],err_msg=key)
        compare(rows,oldmeta['rows'])
    else:
        arrays['metadata_json']=np.array(json.dumps(metadata,ensure_ascii=False,allow_nan=False))
        temp=path.with_suffix('.tmp')
        with temp.open('wb') as f:np.savez_compressed(f,**arrays)
        temp.replace(path)
    return path.name,rows,'verified' if verify else 'computed'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--verify',action='store_true')
    ap.add_argument('--workers',type=int,default=4);ap.add_argument('--limit',type=int)
    args=ap.parse_args()
    if args.workers<1 or (args.limit is not None and args.limit<1):raise ValueError('Positive counts required')
    p=json.loads(PROTOCOL.read_text(encoding='utf-8'))
    split=json.loads((ROOT/'configs/test_split.json').read_text(encoding='utf-8'))
    assert not p['reserved_test_execution_allowed']
    manifest=ROOT/p['input_manifest']
    with manifest.open(encoding='utf-8-sig',newline='') as f:entries=list(csv.DictReader(f))
    assert len(entries)==p['input_records']
    allowed={d.replace('-','') for d in split['development']}
    assert all(Path(row['file']).name[:8] in allowed for row in entries)
    identity=dict(protocol_sha256=sha(PROTOCOL),input_manifest_sha256=sha(manifest),
                  base_protocol_sha256=sha(ROOT/'configs/dynamic_development_protocol.json'),
                  source_sha256={s:sha(ROOT/s) for s in SOURCES})
    selected=entries if args.limit is None else entries[:args.limit]
    if not args.verify:OUTPUT.mkdir(parents=True,exist_ok=True)
    rows=[];records=[]
    print('CHR_DEVELOPMENT_START',len(selected),'inputs',flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(execute,(row,identity,args.verify)) for row in selected]
        for idx,future in enumerate(as_completed(futures),1):
            name,values,status=future.result();rows.extend(values)
            records.append(dict(file='results/coherence_history_development/'+name,
                                sha256=sha(OUTPUT/name),new_outputs=15))
            print('CHR_DEVELOPMENT_PROGRESS',idx,'/',len(selected),name,status,flush=True)
    if len(selected)==len(entries):
        rows.sort(key=lambda r:(r['day'],r['system'],r['scenario'],r['network'],r['method']))
        for filename,data in [('metrics.csv',rows),('records.csv',sorted(records,key=lambda r:r['file']))]:
            path=OUTPUT/filename
            if args.verify:
                with path.open(encoding='utf-8-sig',newline='') as f:old=list(csv.DictReader(f))
                assert len(old)==len(data)
                for a,b in zip(data,old):
                    for key,v in a.items():
                        if isinstance(v,float):compare(v,float(b[key]))
                        else:assert ('' if v is None else str(v))==b[key]
            else:
                with path.open('w',encoding='utf-8-sig',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    print('CHR_DEVELOPMENT_'+('VERIFIED' if args.verify else 'COMPLETE'),
          15*len(selected),'new outputs','FULL' if len(selected)==len(entries) else 'SUBSET',flush=True)


if __name__=='__main__':main()
