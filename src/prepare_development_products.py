"""Prepare separate GPS, Galileo and BDS-3 development input windows.

Standard Python/NumPy/SciPy. This is product preprocessing, not an observer
experiment. Only dates assigned to development are read. --verify recomputes
arrays and compares saved inputs without overwriting them. Product clocks use
the GPS time convention declared in the CODE headers for all three systems.
"""
from pathlib import Path
from collections import defaultdict
from datetime import datetime,timedelta
import argparse,csv,gzip,hashlib,json
import numpy as np
from scipy.interpolate import CubicSpline

ROOT=Path(__file__).resolve().parent.parent
MANIFEST=ROOT/'configs/dataset_manifest.csv'
META=ROOT/'data/raw/code_mgex_qc_sample/igs_satellite_metadata.snx'
SYSTEMS={'G':('GPS','gps'),'E':('Galileo','galileo'),'C':('BDS-3','bds3')}

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def metadata():
    identities={};assignments=[];block=None
    for line in META.read_text(encoding='ascii').splitlines():
        if line.startswith('+'):block=line[1:].strip();continue
        if line.startswith('-'):block=None;continue
        if not line.strip() or line.lstrip().startswith('*'):continue
        p=line.split()
        if block=='SATELLITE/IDENTIFIER':identities[p[0]]=p[3]
        if block=='SATELLITE/PRN':assignments.append(tuple(p[:4]))
    return identities,assignments

def seconds(parts,day):
    stamp=datetime(*map(int,parts[:3]))+timedelta(hours=int(parts[3]),minutes=int(parts[4]),seconds=float(parts[5]))
    return (stamp-day).total_seconds()

def products(clk,sp3,day):
    clocks=defaultdict(dict);positions=defaultdict(dict);ch=[];sh=[];inside=True;epoch=None
    with gzip.open(clk,'rt',encoding='ascii') as f:
        for line in f:
            if inside:
                ch.append(line.rstrip())
                if 'END OF HEADER' in line:inside=False
            elif line.startswith(('AS G','AS E','AS C')):
                p=line.split();t=seconds(p[2:8],day);value=float(p[9])*1e9
                if np.isfinite(value):
                    if t in clocks[p[1]]:raise ValueError('Duplicate clock sample')
                    clocks[p[1]][t]=value
    with gzip.open(sp3,'rt',encoding='ascii') as f:
        for line in f:
            if line.startswith('* '):epoch=seconds(line.split()[1:7],day)
            elif line.startswith(('PG','PE','PC')) and epoch is not None:
                sat=line[1:4];xyz=np.array([float(line[j:j+14]) for j in (4,18,32)])
                if np.isfinite(xyz).all() and 6000<np.linalg.norm(xyz)<100000:
                    if epoch in positions[sat]:raise ValueError('Duplicate orbit epoch')
                    positions[sat][epoch]=xyz
            elif epoch is None:sh.append(line.rstrip())
    timeids=[line[:60].strip() for line in ch if 'TIME SYSTEM ID' in line]
    if timeids!=['GPS']:raise ValueError('CLK does not explicitly declare GPS time')
    if not any(line.startswith('%c') and 'GPS' in line.split() for line in sh):raise ValueError('SP3 GPS time identifier missing')
    first=next(line for line in sh if line.startswith('#') and not line.startswith('##'))
    frame=first.split()[-3]
    if frame not in ('IGS20','IGb20'):raise ValueError('Coordinate frame requires review: '+frame)
    return clocks,positions,frame,ch

def prepare(row,identities,assignments,source_hash):
    day=datetime.fromisoformat(row['date'])
    files=[ROOT/row['file_1'],ROOT/row['file_2']]
    for i,path in enumerate(files,1):
        if sha(path)!=row['sha256_'+str(i)]:raise ValueError('Raw product hash mismatch')
    clk=next(p for p in files if p.name.endswith('CLK.gz'));orb=next(p for p in files if p.name.endswith('SP3.gz'))
    clock,pos,frame,ch=products(clk,orb,day)
    times=np.arange(43200.,57600.,30.);knots=set(np.arange(43200.,57601.,300.))
    dd=f'{day.year}:{day.timetuple().tm_yday:03d}'
    t0,t1=dd+':43200',dd+':57600'
    def is_bds3(prn):
        active=[svn for svn,a,b,p in assignments if p==prn and a<=t0 and (b=='0000:000:00000' or b>=t1)]
        return len(active)==1 and identities.get(active[0],'').startswith('BDS-3')
    outputs={}
    for prefix,(label,key) in SYSTEMS.items():
        sats=sorted(s for s in set(clock)&set(pos) if s.startswith(prefix)
                    and (prefix!='C' or is_bds3(s)) and set(times).issubset(clock[s]) and knots.issubset(pos[s]))
        if len(sats)!=int(row[key+'_eligible']):raise ValueError('Prepared membership differs from QC: '+label)
        raw=np.array([[clock[s][t] for s in sats] for t in times])
        xyz=[]
        for sat in sats:
            t=np.array(sorted(pos[sat]));v=np.array([pos[sat][x] for x in t])
            if times[0]<t[0] or times[-1]>t[-1]:raise ValueError('Orbit extrapolation forbidden')
            xyz.append(CubicSpline(t,v,axis=0,bc_type='not-a-knot',extrapolate=False)(times))
        xyz=np.stack(xyz,axis=1)
        aligned=raw-raw[0];aligned-=aligned.mean(axis=1,keepdims=True)
        drift=np.zeros_like(aligned);drift[1:]=np.diff(aligned,axis=0)/30.
        provenance={'date':row['date'],'role':'development','constellation':label,'center':'CODE',
                    'time_system':'GPS as declared in both product headers','frame':frame,
                    'clock_source':'30-second product samples; provider carrier-phase interpolation',
                    'reference_clock':[line.strip() for line in ch if 'ANALYSIS CLK REF' in line],
                    'gauge':'subtract initial clock value, then constellation mean at each epoch',
                    'drift_unit':'ns/s; backward difference; first value zero',
                    'positions_unit':'km; not-a-knot cubic spline over native SP3 knots; no extrapolation',
                    'interface':'offline product-derived reference trajectories, not measured ISL timestamps',
                    'inter_system_offset':'no inter-system links; constellation common modes removed separately',
                    'inputs':{p.relative_to(ROOT).as_posix():sha(p) for p in files},
                    'satellite_metadata_sha256':sha(META),'preparation_source_sha256':source_hash}
        outputs[key]={'time_s':times-times[0],'gps_seconds_of_day':times,'satellites':np.array(sats),
                      'clock_product_ns':raw,'x':np.stack((aligned,drift),axis=2),'positions_km':xyz,
                      'metadata_json':np.array(json.dumps(provenance,sort_keys=True,ensure_ascii=False))}
        if not np.isfinite(xyz).all() or not np.isfinite(outputs[key]['x']).all():raise ValueError('Non-finite prepared trajectory')
    return outputs

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true');args=parser.parse_args()
    rows=list(csv.DictReader(MANIFEST.open(encoding='utf-8-sig')))
    fields=list(rows[0]);identities,assignments=metadata();source_hash=sha(Path(__file__))
    folder=ROOT/'data/processed/code_development'
    if not args.verify:folder.mkdir(parents=True,exist_ok=True)
    count=0
    for row in rows:
        if row['role']!='development':continue
        for key,arrays in prepare(row,identities,assignments,source_hash).items():
            path=folder/f"{row['date'].replace('-','')}_{key}.npz"
            if args.verify:
                if row.get(key+'_prepared_sha256')!=sha(path):raise ValueError('Prepared archive hash mismatch')
                with np.load(path,allow_pickle=False) as stored:
                    if set(stored.files)!=set(arrays):raise ValueError('Prepared member mismatch')
                    for name,value in arrays.items():
                        if value.dtype.kind in 'fc':np.testing.assert_allclose(value,stored[name],rtol=1e-12,atol=1e-11,err_msg=name)
                        else:np.testing.assert_array_equal(value,stored[name],err_msg=name)
            else:
                if path.exists():raise FileExistsError('Use --verify; refusing overwrite: '+str(path))
                np.savez_compressed(path,**arrays)
                row[key+'_prepared_file']=path.relative_to(ROOT).as_posix();row[key+'_prepared_sha256']=sha(path)
            count+=1
        print('DEVELOPMENT_PRODUCT_WINDOWS',row['date'],'GPS/Galileo/BDS-3',flush=True)
    if count!=12:raise ValueError('Expected four development dates and three separate constellations')
    if not args.verify:
        for _,key in SYSTEMS.values():fields += [key+'_prepared_file',key+'_prepared_sha256']
        fields=list(dict.fromkeys(fields))
        with MANIFEST.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    print('DEVELOPMENT_PREPARATION_VERIFIED' if args.verify else 'DEVELOPMENT_PREPARATION_COMPLETE',count,'input archives; no observer outputs',flush=True)

if __name__=='__main__':main()
