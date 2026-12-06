"""Match existing CODE/GFZ dates, satellite membership and reference gauge.

Common CODE geometry isolates clock-product sensitivity. Both native orbit
products are retained for input comparison; neither center is treated as truth.
"""
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import argparse,csv,gzip,json
import numpy as np
from scipy.interpolate import CubicSpline
from formal_study import ROOT,sha
from prepare_development_products import seconds


def read_products(clk,orb,date,center):
    origin=datetime.fromisoformat(date);clocks=defaultdict(dict);positions=defaultdict(dict)
    ch=[];oh=[];inside=True;epoch=None
    with gzip.open(clk,'rt',encoding='ascii') as f:
        for line in f:
            if inside:
                ch.append(line.rstrip())
                if 'END OF HEADER' in line:inside=False
            elif line.startswith(('AS G','AS E')):
                p=line.split();t=seconds(p[2:8],origin);v=float(p[9])*1e9
                if np.isfinite(v):
                    if t in clocks[p[1]]:raise ValueError('Duplicate clock epoch')
                    clocks[p[1]][t]=v
    tids=[line[:60].strip() for line in ch if 'TIME SYSTEM ID' in line]
    if center=='CODE':assert tids==['GPS']
    elif center=='GFZ':
        assert tids in ([],['GPS'])
        assert any('Clocks are re-aligned to broadcast GPS time' in line for line in ch)
    else:raise ValueError(center)
    with gzip.open(orb,'rt',encoding='ascii') as f:
        for line in f:
            if line.startswith('* '):epoch=seconds(line.split()[1:7],origin)
            elif epoch is None:oh.append(line.rstrip())
            elif line.startswith(('PG','PE')):
                xyz=np.array([float(line[j:j+14]) for j in (4,18,32)])
                if np.isfinite(xyz).all() and 6000<np.linalg.norm(xyz)<100000:
                    sat=line[1:4]
                    if epoch in positions[sat]:raise ValueError('Duplicate position epoch')
                    positions[sat][epoch]=xyz
    assert any(line.startswith('%c') and 'GPS' in line.split() for line in oh)
    frame=next(line for line in oh if line.startswith('#') and not line.startswith('##')).split()[-3]
    assert frame in ('IGS20','IGb20')
    return clocks,positions,dict(center=center,clock_reference=[s.strip() for s in ch if 'ANALYSIS CLK REF' in s],
        time_system_evidence=tids if tids else ['GFZ header: clocks re-aligned to broadcast GPS time'],frame=frame,
        input_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in (clk,orb)})


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--verify',action='store_true');args=ap.parse_args()
    provenance=json.loads((ROOT/'data/raw/code_matched_prior_provenance.json').read_text(encoding='utf-8'))
    with (ROOT/'results/matched_center_availability.csv').open(encoding='utf-8-sig',newline='') as f:
        membership={(r['date'],r['system']):r['satellites'].split(';') for r in csv.DictReader(f)}
    folder=ROOT/'data/processed/matched_centers';manifest=ROOT/'configs/matched_products.csv'
    if not args.verify:folder.mkdir(parents=True,exist_ok=True)
    if args.verify:
        with manifest.open(encoding='utf-8-sig',newline='') as f:previous=list(csv.DictReader(f))
    times=np.arange(43200.,57600.,30.);knots=set(np.arange(43200.,57601.,300.));records=[]
    for date in sorted(set(r['date'] for r in provenance)):
        subset=[r for r in provenance if r['date']==date]
        assert len(subset)==2
        for r in subset:assert r['status']=='DOWNLOADED_CHECKSUM_OK' and sha(ROOT/r['file'])==r['sha256']
        code={suffix:next(ROOT/r['file'] for r in subset if r['file'].endswith(suffix)) for suffix in ('CLK.gz','SP3.gz')}
        doy=datetime.fromisoformat(date).timetuple().tm_yday
        gfz=ROOT/'baseline/实验/data/downloads'
        products=dict(CODE=read_products(code['CLK.gz'],code['SP3.gz'],date,'CODE'),
            GFZ=read_products(gfz/f'GFZ0OPSFIN_2025{doy:03d}0000_01D_30S_CLK.CLK.gz',
                              gfz/f'GFZ0OPSFIN_2025{doy:03d}0000_01D_15M_ORB.SP3.gz',date,'GFZ'))
        for prefix,system in [('G','gps'),('E','galileo')]:
            complete=[]
            for c,p,_ in products.values():
                complete.append({s for s in set(c)&set(p) if s.startswith(prefix) and set(times).issubset(c[s]) and knots.issubset(p[s])})
            sats=sorted(set.intersection(*complete));assert sats==membership[(date,prefix)] and len(sats)>=3
            arrays=dict(time_s=times-times[0],gps_seconds_of_day=times,satellites=np.array(sats));meta={}
            for center,(clock,pos,source) in products.items():
                raw=np.array([[clock[s][t] for s in sats] for t in times])
                aligned=raw-raw[0];aligned-=aligned.mean(axis=1,keepdims=True)
                drift=np.zeros_like(aligned);drift[1:]=np.diff(aligned,axis=0)/30.
                xyz=[]
                for sat in sats:
                    t=np.array(sorted(pos[sat]));v=np.array([pos[sat][x] for x in t])
                    assert t[0]<=times[0] and t[-1]>=times[-1]
                    xyz.append(CubicSpline(t,v,axis=0,bc_type='not-a-knot',extrapolate=False)(times))
                arrays[center+'_clock_product_ns']=raw
                arrays[center+'_x']=np.stack((aligned,drift),axis=2)
                arrays[center+'_native_positions_km']=np.stack(xyz,axis=1);meta[center]=source
            arrays['positions_km']=arrays['CODE_native_positions_km']
            delta=arrays['CODE_x'][:,:,0]-arrays['GFZ_x'][:,:,0]
            pdiff=(arrays['CODE_native_positions_km']-arrays['GFZ_native_positions_km'])*1000
            summary=dict(relative_clock_difference_rms_ns=float(np.sqrt(np.mean(delta**2))),
                relative_clock_difference_max_ns=float(np.abs(delta).max()),
                orbit_difference_rms_m=float(np.sqrt(np.mean(np.sum(pdiff**2,axis=2)))))
            meta.update(date=date,system=system,role='previously_used_date_sensitivity',
                gauge='Each center: subtract initial per-satellite clock then constellation mean each epoch.',
                shared_geometry='CODE geometry for both centers; common PRNs; no cross-system links.',
                clock_scope='Estimated clock products; differences are center sensitivity, not absolute accuracy.',
                source_sha256=sha(Path(__file__)),summary=summary)
            arrays['metadata_json']=np.array(json.dumps(meta,sort_keys=True,ensure_ascii=False))
            assert all(np.isfinite(a).all() for a in arrays.values() if a.dtype.kind in 'fc')
            path=folder/f'{date.replace("-","")}_{system}.npz'
            if path.exists():
                with np.load(path,allow_pickle=False) as old:
                    assert set(old.files)==set(arrays)
                    for k,a in arrays.items():
                        if a.dtype.kind in 'fc':np.testing.assert_allclose(a,old[k],rtol=1e-12,atol=1e-11)
                        else:np.testing.assert_array_equal(a,old[k])
            elif args.verify:raise FileNotFoundError(path)
            else:np.savez_compressed(path,**arrays)
            records.append(dict(date=date,system=system,nodes=len(sats),file=path.relative_to(ROOT).as_posix(),
                                sha256=sha(path),**summary))
        print('MATCHED_PRODUCTS',date,'GPS/Galileo',flush=True)
    assert len(records)==8
    if args.verify:
        assert len(previous)==len(records)
        for a,b in zip(previous,records):assert a=={k:str(v) for k,v in b.items()}
    else:
        with manifest.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    print('MATCHED_PRODUCTS_'+('VERIFIED' if args.verify else 'PREPARED'),len(records),flush=True)


if __name__=='__main__':main()
