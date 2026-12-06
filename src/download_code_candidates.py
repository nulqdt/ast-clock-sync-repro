"""Collect a fixed set of CODE candidate days for availability/QC only.

Dates are fixed before outcome analysis. No candidate is assigned to the test
set here. A candidate becomes eligible only after quality and metadata checks.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from urllib.request import Request, urlopen
import csv, gzip, hashlib, json, re, time

ROOT=Path(__file__).resolve().parent.parent
RAW=ROOT/'data/raw/code_mgex_candidates'
QC=ROOT/'data/raw/code_mgex_qc_sample'
BASE='https://www.aiub.unibe.ch/download/CODE_MGEX/CODE/2025/'
DAYS=tuple(date(2025,m,d) for m in range(7,13) for d in (10,24))
SUFFIXES=('05M_ORB.SP3.gz','30S_CLK.CLK.gz')

def task(day,suffix):
    name=f"COD0MGXFIN_{day:%Y}{day.timetuple().tm_yday:03d}0000_01D_{suffix}"
    path=(QC if day==date(2025,7,24) else RAW)/name
    source=BASE+name
    last=None
    for attempt in range(3):
        try:
            with urlopen(Request(source,headers={'User-Agent':'SatelliteClockStudy/1.0'}),timeout=120) as r:
                expected=(r.headers.get('ETag') or '').strip('"')
                final_url=r.geturl()
                if not re.fullmatch('[a-fA-F0-9]{32}',expected):
                    raise ValueError('Provider response does not contain a simple MD5 ETag')
                if path.exists():
                    data=path.read_bytes()
                    if hashlib.md5(data).hexdigest()!=expected.lower():
                        raise ValueError('Existing file differs from provider ETag')
                else:
                    data=r.read()
            if hashlib.md5(data).hexdigest()!=expected.lower():
                raise ValueError('Provider ETag / downloaded file MD5 mismatch')
            gzip.decompress(data)
            path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists():path.write_bytes(data)
            return {'date':day.isoformat(),'file':path.relative_to(ROOT).as_posix(),
                    'url':source,'resolved_url':final_url,'provider_etag_md5':expected.lower(),
                    'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data),
                    'status':'DOWNLOADED_CHECKSUM_OK','purpose':'candidate quality control; not yet assigned to a dataset split'}
        except Exception as exc:
            last=f'{type(exc).__name__}: {exc}'
            time.sleep(2*(attempt+1))
    return {'date':day.isoformat(),'file':path.relative_to(ROOT).as_posix(),
            'url':source,'resolved_url':'','provider_etag_md5':'','sha256':'','bytes':0,
            'status':'DOWNLOAD_FAILED','purpose':last}

def main():
    RAW.mkdir(parents=True,exist_ok=True)
    config=ROOT/'configs/code_candidate_dates.csv'
    with config.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['date','selection','split'])
        for day in DAYS:w.writerow([day.isoformat(),'fixed calendar candidate for availability and QC','unassigned'])
    jobs=[(day,suffix) for day in DAYS for suffix in SUFFIXES]
    records=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        fs=[pool.submit(task,*job) for job in jobs]
        for future in as_completed(fs):
            row=future.result(); records.append(row)
            print('CODE_CANDIDATE',len(records),'/',len(jobs),row['date'],row['status'],flush=True)
    records.sort(key=lambda x:(x['date'],x['file']))
    output=ROOT/'data/raw/code_candidate_provenance.json'
    output.write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    failed=[r for r in records if r['status']!='DOWNLOADED_CHECKSUM_OK']
    print('CODE_CANDIDATES_DONE',len(records)-len(failed),'/',len(records),'downloaded',flush=True)
    if failed:raise SystemExit(1)

if __name__=='__main__':main()
