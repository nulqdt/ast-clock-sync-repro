"""Integrity-checked summaries and prespecified paired Monte Carlo intervals."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import pandas as pd
from formal_study import ROOT,DESIGN,sha,load_design,require_freeze

KEY=['day','system','scenario','repetition','network','method']


def bootstrap_difference(frame,contrast,draws,seed):
    a=frame[(frame.scenario==contrast['scenario'])&(frame.network==contrast['network'])&(frame.method==contrast['method'])]
    b=frame[(frame.scenario==contrast['scenario'])&(frame.network==contrast.get('reference_network',contrast['network']))
            &(frame.method==contrast['comparator'])]
    metric=contrast['metric'];join=['day','system','repetition']
    pair=a[join+[metric]].merge(b[join+[metric]],on=join,suffixes=('_a','_b'),validate='one_to_one')
    assert len(pair)==len(a)==len(b) and len(pair)>0
    identity=json.dumps(contrast,sort_keys=True)
    digest=int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8],'little')
    rng=np.random.default_rng(np.random.SeedSequence([seed,digest]))
    samples=np.zeros(draws);means=[]
    for _,block in pair.groupby(['day','system'],sort=True):
        delta=(block[metric+'_a']-block[metric+'_b']).to_numpy()
        assert np.isfinite(delta).all()
        means.append(float(delta.mean()))
        samples+=delta[rng.integers(0,len(delta),size=(draws,len(delta)))].mean(axis=1)
    assert len(means)==12
    samples/=len(means)
    lo,hi=np.quantile(samples,[.025,.975])
    return dict(**contrast,paired_records=len(pair),fixed_date_system_strata=len(means),
                mean_difference=float(np.mean(means)),ci_low=float(lo),ci_high=float(hi),
                bootstrap_draws=draws,degenerate_interval=bool(lo==hi),
                interpretation='Paired Monte Carlo percentile interval conditional on the 12 fixed date-system trajectories; not orbital-population uncertainty.')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--development-check',action='store_true');args=ap.parse_args()
    d=load_design() if args.development_check else require_freeze()
    folder=ROOT/('results/final_development_check' if args.development_check else 'results/final_study')
    frame=pd.read_csv(folder/'metrics.csv');records=pd.read_csv(folder/'records.csv')
    expected=24 if args.development_check else d['reserved_input_records']
    assert len(records)==expected and len(frame)==expected*55 and not frame.duplicated(KEY).any()
    dates=[int(d['development_check_date'].replace('-',''))] if args.development_check else [int(x.replace('-','')) for x in d['reserved_dates']]
    keys={(day,s,c['name'],rep,n,m) for day in dates for s in d['systems'] for c in d['scenarios']
          for rep in (range(1) if args.development_check else range(c['repetitions_per_date_system']))
          for n in d['networks'] for m in d['method_order']}
    assert set(frame[KEY].itertuples(index=False,name=None))==keys
    for row in records.itertuples():
        path=(ROOT/row.file).resolve()
        assert path.is_relative_to(ROOT) and sha(path)==row.sha256
        with np.load(path,allow_pickle=False) as f:meta=json.loads(str(f['metadata_json']))
        assert meta['identity']['design_sha256']==sha(DESIGN) and len(meta['rows'])==55
        sample=meta['rows'][0]
        actual=frame[(frame.day==int(sample['day']))&(frame.system==sample['system'])
                     &(frame.scenario==sample['scenario'])&(frame.repetition==sample['repetition'])]
        stored=pd.DataFrame(meta['rows']);stored['day']=stored['day'].astype(int)
        pd.testing.assert_frame_equal(actual.sort_values(KEY).reset_index(drop=True),
            stored.sort_values(KEY).reset_index(drop=True),check_dtype=False,rtol=1e-10,atol=1e-11)
    frame['not_attained']=1-frame.offline_attained
    grouping=['scenario','network','method']
    def aggregation(keys):
        out=frame.groupby(keys,as_index=False).agg(records=('method','size'),
            tail_mean_ns=('tail_mean_rmse_ns','mean'),tail_sd_ns=('tail_mean_rmse_ns','std'),
            tail_median_ns=('tail_mean_rmse_ns','median'),tail_q95_ns=('tail_mean_rmse_ns',lambda x:x.quantile(.95)),
            tail_max_ns=('tail_mean_rmse_ns','max'),post_mean_ns=('post_fault_mean_rmse_ns','mean'),
            disturbance_mean_ns=('disturbance_mean_rmse_ns','mean'),post_p95_mean_ns=('post_fault_rmse_p95_ns','mean'),
            post_p99_mean_ns=('post_fault_rmse_p99_ns','mean'),not_attained=('not_attained','sum'),
            restricted_confirmation_s=('restricted_confirmation_s','mean'),
            fresh_support_fraction=('fresh_support_fraction','mean'),legal_support_fraction=('legal_support_fraction','mean'),
            detection_events_mean=('detection_events','mean'),release_events_mean=('release_events','mean'))
        out['nonattainment_fraction']=out.not_attained/out.records
        return out
    aggregation(grouping).to_csv(folder/'summary.csv',index=False,encoding='utf-8-sig')
    aggregation(['day','system']+grouping).to_csv(folder/'by_date_system.csv',index=False,encoding='utf-8-sig')
    aggregation(['system']+grouping).to_csv(folder/'by_system.csv',index=False,encoding='utf-8-sig')
    if not args.development_check:
        ci=[bootstrap_difference(frame,c,d['statistics']['bootstrap_draws'],d['statistics']['bootstrap_seed'])
            for c in d['statistics']['primary_contrasts']]
        pd.DataFrame(ci).to_csv(folder/'primary_paired_intervals.csv',index=False,encoding='utf-8-sig')
    evidence_path=folder/'verification.json'
    evidence=json.loads(evidence_path.read_text(encoding='utf-8')) if evidence_path.exists() else None
    verified=bool(evidence and evidence['status']=='PASS' and evidence['metrics_sha256']==sha(folder/'metrics.csv')
                  and evidence['records_sha256']==sha(folder/'records.csv') and evidence['design_sha256']==sha(DESIGN))
    state=dict(status='COMPLETE',role='development_check' if args.development_check else 'reserved_test',
               input_records=expected,outputs=len(frame),design_sha256=sha(DESIGN),
               full_numeric_replay_pass=verified,metrics_sha256=sha(folder/'metrics.csv'),records_sha256=sha(folder/'records.csv'),
               statistics=d['statistics'])
    (folder/'summary_identity.json').write_text(json.dumps(state,indent=2),encoding='utf-8')
    print('FINAL_SUMMARY_COMPLETE',len(frame),'outputs; full numeric replay',verified,flush=True)


if __name__=='__main__':main()
