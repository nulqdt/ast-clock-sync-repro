"""Fixed-method clock-product sensitivity on paired, previously used dates."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from concurrent.futures import ProcessPoolExecutor,as_completed
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
import argparse,csv,json
import numpy as np
import pandas as pd
from formal_study import ROOT,DESIGN,sha,require_freeze,construct_observations
from run_validation_selection import evaluate,write_or_check
from run_external_baseline_development import original_run,external_run,compare
from coherence_history_observer import run as candidate_run

PROTOCOL=ROOT/'configs/matched_center_protocol.json'
OUT=ROOT/'results/matched_centers'


def protocol():
    require_freeze();p=json.loads(PROTOCOL.read_text(encoding='utf-8'))
    assert p['formal_design_sha256']==sha(DESIGN)
    for path,digest in p['dependencies'].items():assert sha(ROOT/path)==digest
    return p


def register():
    if PROTOCOL.exists():protocol();print('MATCHED_PROTOCOL_ALREADY_REGISTERED');return
    d=require_freeze()
    with (ROOT/'configs/matched_products.csv').open(encoding='utf-8-sig',newline='') as f:products=list(csv.DictReader(f))
    assert len(products)==8
    p=dict(registered_utc=datetime.now(timezone.utc).isoformat(),role='previously_used_date_sensitivity',
        dates=sorted(set(r['date'] for r in products)),systems=['gps','galileo'],centers=['CODE','GFZ'],
        scenarios=['normal','clock_jump','storm_100'],repetitions=5,network='T0_geometry',
        original_methods=['robust','ea_adts','recovery_huber','no_history'],candidate_methods=['chr'],
        selected_external=d['selected_external'],
        method_order=['robust','ea_adts','recovery_huber','no_history','chr']+[r['method'] for r in d['selected_external']],
        paired_input_records=120,outputs=1680,formal_design_sha256=sha(DESIGN),
        objective='Compare the response to clock-product choice at fixed PRNs, CODE geometry, seeds, disturbances and observer parameters.',
        scope='Four previously used January dates; a sensitivity comparison, not independent holdout testing. Center differences do not establish clock accuracy.',
        pairing='A record contains both centers under the same shared observation-noise and availability streams. Clock truth and generated relative phase differ by center.',
        reporting='Per-center and per-date/system means, medians, upper quantiles, nonattainment and capped confirmation; report paired CODE-minus-GFZ differences and changes in method-minus-Huber contrasts.',
        dependencies={path:sha(ROOT/path) for path in ['src/run_matched_center_study.py','src/prepare_matched_products.py',
            'configs/matched_products.csv','data/raw/code_matched_prior_provenance.json']})
    assert not set(p['dates'])&set(d['reserved_dates'])
    PROTOCOL.write_text(json.dumps(p,indent=2),encoding='utf-8')
    print('MATCHED_PROTOCOL_REGISTERED',p['paired_input_records'],p['outputs'],flush=True)


def execute(task):
    entry,case,rep,verify=task;p=protocol();d=require_freeze()
    cfg=json.loads((ROOT/'configs/dynamic_development_protocol.json').read_text(encoding='utf-8'))['base_configuration']
    ext=json.loads((ROOT/'configs/external_baseline_development.json').read_text(encoding='utf-8'))
    chrp=json.loads((ROOT/'configs/coherence_history_development.json').read_text(encoding='utf-8'))
    path=OUT/f'{entry["date"].replace("-","")}_{entry["system"]}_{case["name"]}_{rep:04d}.npz'
    product_path=(ROOT/entry['file']).resolve();assert product_path.is_relative_to(ROOT)
    assert sha(product_path)==entry['sha256']
    identity=dict(protocol_sha256=sha(PROTOCOL),product=entry['file'],product_sha256=entry['sha256'])
    if path.exists():
        with np.load(path,allow_pickle=False) as f:oldmeta=json.loads(str(f['metadata_json']))
        compare(identity,oldmeta['identity'],'identity')
        if not verify:return path.name,oldmeta['rows'],'reused'
    elif verify:raise FileNotFoundError(path)
    with np.load(product_path,allow_pickle=False) as f:stored={k:f[k] for k in f.files}
    day=entry['date'].replace('-','');seed_day=int(day)*10+{'gps':1,'galileo':2}[entry['system']]
    arrays={};rows=[];scale=cfg['public_protocol']['reference_ns']
    previous=None
    for center in p['centers']:
        product=dict(x=stored[center+'_x'],time_s=stored['time_s'],positions_km=stored['positions_km'],satellites=stored['satellites'])
        raw=construct_observations(cfg,seed_day,case,rep,product)
        if previous is not None:
            for key in ('ij','sigma','available','beta','contamination','original_available'):
                np.testing.assert_array_equal(raw[key],previous[key],err_msg='Unpaired input '+key)
            i,j=raw['ij'];phase_delta=raw['x'][:,:,0]-previous['x'][:,:,0]
            np.testing.assert_allclose(raw['z']-previous['z'],phase_delta[:,i]-phase_delta[:,j],rtol=1e-10,atol=1e-10)
        previous=raw
        for key in ('x','ij','time_s','satellites','z','sigma','available','beta','contamination'):
            arrays[center+'_'+key]=raw[key]
        obs={key:raw[key] for key in ('ij','time_s','available','z','sigma','geom','hw')}
        norm=dict(obs)
        for key in ('z','sigma','geom','hw'):norm[key]=obs[key]/scale
        common=dict(day=day,system=entry['system'],scenario=case['name'],repetition=rep,center=center,nodes=len(raw['satellites']))
        def save(result,method,normalized=False):
            estimate=result['estimate']*scale if normalized else result['estimate']
            if not np.isfinite(estimate).all():raise FloatingPointError(path.name+'/'+method)
            curve,values=evaluate(estimate,raw['x'],raw['time_s'],cfg)
            prefix=center+'_method'+str(p['method_order'].index(method))+'_'
            for key,value in result.items():arrays[prefix+key]=estimate if key=='estimate' else value
            arrays[prefix+'phase_rmse_ns']=curve
            rows.append(dict(common,method=method,**values))
        for method in p['original_methods']:
            local=deepcopy(cfg);internal=method
            if method=='recovery_huber':internal='no_error';local['algorithm']['history_rate']=0.
            save(original_run(norm,local,internal),method,True)
        for arm in chrp['arms']:
            if arm['name'] in p['candidate_methods']:
                save(candidate_run(norm,cfg,arm['method'],release_enabled=arm['release_enabled'],hold_steps=arm['hold_steps']),arm['name'],True)
        for arm in p['selected_external']:
            save(external_run(obs,family=arm['family'],process_sd_ns_per_step=arm['q'],consensus_gain=arm['alpha'],
                initial_phase_sd_ns=ext['initial_phase_sd_ns'],initial_drift_sd_ns_per_step=ext['initial_drift_sd_ns_per_step'],
                nu=ext['student_t_dof']),arm['method'])
    assert len(rows)==14
    meta=dict(identity=identity,rows=rows,method_order=p['method_order'],units='Saved estimate: ns and ns/30-s step; reference x drift: ns/s.')
    if verify:
        with np.load(path,allow_pickle=False) as f:
            assert set(f.files)==set(arrays)|{'metadata_json'}
            for key,a in arrays.items():
                if a.dtype.kind in 'fc':np.testing.assert_allclose(a,f[key],rtol=1e-10,atol=1e-11,equal_nan=True)
                else:np.testing.assert_array_equal(a,f[key])
        compare(rows,oldmeta['rows'],'rows')
    else:
        arrays['metadata_json']=np.array(json.dumps(meta,ensure_ascii=False,allow_nan=False))
        with path.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,**arrays)
        path.with_suffix('.tmp').replace(path)
    return path.name,rows,'verified' if verify else 'computed'


def summarize(frame):
    frame=frame.copy();frame['not_attained']=1-frame.offline_attained
    def table(keys):
        return frame.groupby(keys,as_index=False).agg(records=('method','size'),tail_mean_ns=('tail_mean_rmse_ns','mean'),
            tail_median_ns=('tail_mean_rmse_ns','median'),tail_q95_ns=('tail_mean_rmse_ns',lambda x:x.quantile(.95)),
            nonattained=('not_attained','sum'),restricted_confirmation_s=('restricted_confirmation_s','mean'))
    table(['center','scenario','method']).to_csv(OUT/'summary.csv',index=False,encoding='utf-8-sig')
    table(['day','system','center','scenario','method']).to_csv(OUT/'by_date_system.csv',index=False,encoding='utf-8-sig')
    join=['day','system','scenario','repetition','method'];metric=['tail_mean_rmse_ns','restricted_confirmation_s','not_attained']
    pair=frame[frame.center=='CODE'][join+metric].merge(frame[frame.center=='GFZ'][join+metric],on=join,suffixes=('_CODE','_GFZ'),validate='one_to_one')
    for key in metric:pair[key+'_CODE_minus_GFZ']=pair[key+'_CODE']-pair[key+'_GFZ']
    pair.to_csv(OUT/'paired_center_differences.csv',index=False,encoding='utf-8-sig')
    join2=['day','system','scenario','repetition','center']
    effect=frame.merge(frame[frame.method=='robust'][join2+['tail_mean_rmse_ns']],on=join2,suffixes=('','_huber'),validate='many_to_one')
    effect['tail_difference_vs_huber_ns']=effect.tail_mean_rmse_ns-effect.tail_mean_rmse_ns_huber
    effect[join2+['method','tail_difference_vs_huber_ns']].to_csv(OUT/'paired_method_effects.csv',index=False,encoding='utf-8-sig')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--register',action='store_true');ap.add_argument('--verify',action='store_true')
    ap.add_argument('--workers',type=int,default=4);ap.add_argument('--limit',type=int);args=ap.parse_args()
    if args.register:register();return
    p=protocol();d=require_freeze()
    with (ROOT/'configs/matched_products.csv').open(encoding='utf-8-sig',newline='') as f:entries=list(csv.DictReader(f))
    tasks=[(e,c,r,args.verify) for e in entries for c in d['scenarios'] if c['name'] in p['scenarios'] for r in range(p['repetitions'])]
    assert len(tasks)==p['paired_input_records'];selected=tasks if args.limit is None else tasks[:args.limit]
    if args.workers<1 or not selected:raise ValueError('Positive work required')
    if not args.verify:OUT.mkdir(parents=True,exist_ok=True)
    print('MATCHED_CENTER_START',len(selected),'paired records;',14*len(selected),'outputs',flush=True)
    rows=[];records=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index,future in enumerate(as_completed([pool.submit(execute,t) for t in selected]),1):
            name,values,status=future.result();rows.extend(values)
            records.append(dict(file=(OUT/name).relative_to(ROOT).as_posix(),sha256=sha(OUT/name),outputs=len(values)))
            if index%10==0 or index==len(selected):print('MATCHED_CENTER_PROGRESS',index,'/',len(selected),status,flush=True)
    if len(selected)==len(tasks):
        rows.sort(key=lambda r:(r['day'],r['system'],r['scenario'],r['repetition'],r['center'],r['method']))
        records.sort(key=lambda r:r['file'])
        write_or_check(OUT/'metrics.csv',rows,args.verify);write_or_check(OUT/'records.csv',records,args.verify)
        if args.verify:
            evidence=dict(status='PASS',scope='ALL_REGISTERED_OUTPUTS_RECOMPUTED',outputs=len(rows),paired_records=len(records),
                protocol_sha256=sha(PROTOCOL),metrics_sha256=sha(OUT/'metrics.csv'),records_sha256=sha(OUT/'records.csv'),
                completed_utc=datetime.now(timezone.utc).isoformat(),rtol=1e-10,atol=1e-11)
            (OUT/'verification.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
        summarize(pd.DataFrame(rows))
    print('MATCHED_CENTER_'+('VERIFIED' if args.verify else 'COMPLETE'),len(rows),'FULL' if len(selected)==len(tasks) else 'SUBSET',flush=True)


if __name__=='__main__':main()
