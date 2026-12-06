"""Download CODE products for the original GFZ dates, for center sensitivity.

These dates were already used in the baseline and are not independent tests.
"""
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import date
from pathlib import Path
import json
from download_code_candidates import task,SUFFIXES

ROOT=Path(__file__).resolve().parent.parent
DAYS=[date(2025,1,d) for d in (1,2,3,4)]
jobs=[(d,s) for d in DAYS for s in SUFFIXES]
rows=[]
with ThreadPoolExecutor(max_workers=3) as pool:
    futures=[pool.submit(task,*job) for job in jobs]
    for future in as_completed(futures):
        row=future.result()
        row['purpose']='matched prior GFZ date for cross-center sensitivity; not an independent test date'
        rows.append(row)
        print('CODE_MATCHED',len(rows),'/',len(jobs),row['date'],row['status'],flush=True)
rows.sort(key=lambda x:(x['date'],x['file']))
out=ROOT/'data/raw/code_matched_prior_provenance.json'
if out.exists():raise FileExistsError('Refusing to overwrite existing matched product provenance')
out.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
if any(r['status']!='DOWNLOADED_CHECKSUM_OK' for r in rows):raise SystemExit(1)
print('CODE_MATCHED_DOWNLOAD_COMPLETE',len(rows),flush=True)
