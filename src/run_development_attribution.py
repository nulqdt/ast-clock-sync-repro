"""Paired fixed component removals on four existing development records."""
from pathlib import Path
import argparse,csv,hashlib,json,sys
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
EXP=ROOT/'baseline/实验'
sys.path.insert(0,str(EXP))
from src.error_aware_observer import run

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    path_protocol=ROOT/'configs/development_attribution_protocol.json'
    protocol=json.loads(path_protocol.read_text(encoding='utf-8'))
    cfg=json.loads((ROOT/'configs/dynamic_development_protocol.json').read_text(encoding='utf-8'))['base_configuration']
    scale=cfg['public_protocol']['reference_ns']
    folder=ROOT/'results/dynamic_development'
    cases=sorted(folder.glob('*_galileo_normal_0000.npz'))
    if len(cases)!=4 or protocol['reserved_test_execution_allowed']:raise ValueError('Development selection differs')
    arrays={};rows=[];references=protocol['reference_methods_already_computed']
    for ci,path in enumerate(cases):
        with np.load(path,allow_pickle=False) as f:saved={k:f[k] for k in f.files}
        obs={k:saved[k] for k in ('ij','time_s')}
        obs['available']=saved['network0_available']
        obs['z']=np.where(obs['available'],saved['z']/scale,np.nan)
        obs['sigma']=np.where(obs['available'],saved['sigma']/scale,np.nan)
        obs['geom']=np.zeros_like(obs['sigma']);obs['hw']=np.zeros_like(obs['sigma'])
        for mi,method in enumerate(references+protocol['methods']):
            if method in references:
                idx=references.index(method)
                result={key:saved[f'network0_method{idx}_{key}'] for key in
                        ('estimate','weights','events','states','spectral','phase_resets','history_final')}
            else:
                result=run(obs,cfg,method)
                for key,value in result.items():arrays[f'case{ci}_{method}_{key}']=value
            error=result['estimate'][:,:,0]*scale-saved['x'][:,:,0]
            error-=error.mean(axis=1,keepdims=True)
            rmse=np.sqrt(np.mean(error**2,axis=1))
            arrays[f'case{ci}_{method}_phase_rmse_ns']=rmse
            row=dict(day=path.name[:8],method=method,tail_mean_rmse_ns=float(rmse[-100:].mean()),
                     tail_maximum_rmse_ns=float(rmse[-100:].max()),
                     tail_median_lambda2=float(np.median(result['spectral'][-10:,1])),
                     detection_events=int((result['events']==1).sum()),source_input_sha256=sha(path))
            rows.append(row)
            print('DEVELOPMENT_ATTRIBUTION',path.name[:8],method,
                  'tail_ns',format(row['tail_mean_rmse_ns'],'.8g'),flush=True)
    metadata={'protocol':protocol,'protocol_sha256':sha(path_protocol),
              'input_sha256':{p.name:sha(p) for p in cases},
              'source_sha256':sha(Path(__file__)),
              'observer_sha256':sha(EXP/'src/error_aware_observer.py'),
              'base_configuration':cfg,'rows':rows}
    arrays['metadata_json']=np.array(json.dumps(metadata,ensure_ascii=False,allow_nan=False))
    output=folder/'galileo_component_attribution.npz'
    if args.verify:
        with np.load(output,allow_pickle=False) as saved:
            assert set(saved.files)==set(arrays)
            for key,value in arrays.items():
                if key=='metadata_json':
                    old=json.loads(str(saved[key]))
                    assert old['protocol_sha256']==metadata['protocol_sha256']
                    assert old['input_sha256']==metadata['input_sha256']
                elif value.dtype.kind in 'fc':
                    np.testing.assert_allclose(value,saved[key],rtol=1e-10,atol=1e-11,equal_nan=True,err_msg=key)
                else:np.testing.assert_array_equal(value,saved[key],err_msg=key)
    else:
        if output.exists():raise FileExistsError('Use --verify to replay existing results')
        temp=output.with_suffix('.tmp')
        with temp.open('wb') as f:np.savez_compressed(f,**arrays)
        temp.replace(output)
        with (folder/'galileo_component_attribution.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('DEVELOPMENT_ATTRIBUTION_'+('VERIFIED' if args.verify else 'COMPLETE'),
          '28 additional outputs; 12 existing reference outputs',flush=True)

if __name__=='__main__':main()
