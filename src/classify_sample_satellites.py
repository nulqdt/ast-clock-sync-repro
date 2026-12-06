"""Classify exploratory sample BeiDou PRNs using dated IGS SVN metadata."""
from pathlib import Path
from urllib.request import Request, urlopen
import csv
import hashlib
import json

ROOT=Path(__file__).resolve().parent.parent
URL='https://files.igs.org/pub/station/general/igs_satellite_metadata.snx'
PATH=ROOT/'data/raw/code_mgex_qc_sample/igs_satellite_metadata.snx'
with urlopen(Request(URL,headers={'User-Agent':'SatelliteClockStudy/1.0'}),timeout=120) as response:
    payload=response.read()
if not payload.startswith(b'%=SNX'):
    raise ValueError('IGS response is not SINEX metadata')
if PATH.exists() and PATH.read_bytes()!=payload:
    raise FileExistsError('Metadata version changed; keep previous file and review before replacing it')
PATH.write_bytes(payload)
sha=hashlib.sha256(payload).hexdigest()
ident={}; assignments=[]; block=None
for line in payload.decode('ascii',errors='replace').splitlines():
    if line.startswith('+'):
        block=line[1:].strip(); continue
    if line.startswith('-'):
        block=None;continue
    if not line.strip() or line.lstrip().startswith('*'):
        continue
    p=line.split()
    if block=='SATELLITE/IDENTIFIER' and len(p)>=4:
        ident[p[0]]=p[3]
    if block=='SATELLITE/PRN' and len(p)>=4:
        assignments.append((p[0],p[1],p[2],p[3]))
start='2025:205:43200'; end='2025:205:57600'
with (ROOT/'results/code_mgex_sample_availability.csv').open(encoding='utf-8-sig',newline='') as f:
    row=next(r for r in csv.DictReader(f) if r['system']=='C')
prns=row['common_satellites'].split(';')
rows=[]
for prn in prns:
    matches=[(svn,a,b) for svn,a,b,p in assignments if p==prn and a<=start and (b=='0000:000:00000' or b>=end)]
    if len(matches)!=1:
        rows.append({'prn':prn,'svn':'','igs_satellite_block':'','classification':'AMBIGUOUS OR UNRESOLVED'});continue
    svn,_,_=matches[0];kind=ident.get(svn,'')
    rows.append({'prn':prn,'svn':svn,'igs_satellite_block':kind,
                 'classification':'BDS-3' if kind.startswith('BDS-3') else ('BDS-2' if kind.startswith('BDS-2') else 'OTHER OR UNRESOLVED')})
out=ROOT/'results/code_mgex_sample_beidou_classification.csv'
with out.open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
print('IGS_METADATA_SHA256',sha)
for group in ('BDS-3','BDS-2','OTHER OR UNRESOLVED','AMBIGUOUS OR UNRESOLVED'):
    print(group,sum(r['classification']==group for r in rows))
print('SATELLITE_CLASSIFICATION_COMPLETE',len(rows))
