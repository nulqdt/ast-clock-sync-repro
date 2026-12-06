"""Download one explicitly exploratory CODE MGEX product day for data QC."""
from pathlib import Path
import gzip
import hashlib
import json
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'data' / 'raw' / 'code_mgex_qc_sample'
BASE = 'https://www.aiub.unibe.ch/download/CODE_MGEX/CODE/2025/'
FILES = {
    'COD0MGXFIN_20252050000_01D_05M_ORB.SP3.gz': 'b35ea269490c0ece788a75f2af0cc2ba',
    'COD0MGXFIN_20252050000_01D_30S_CLK.CLK.gz': '1481201a550de3bb3a17bd4f9b162df1',
}

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for name, expected_md5 in FILES.items():
        request = Request(BASE + name, headers={'User-Agent': 'SatelliteClockStudy/1.0'})
        with urlopen(request, timeout=120) as response:
            data = response.read()
            final_url = response.geturl()
        md5 = hashlib.md5(data).hexdigest()
        if md5 != expected_md5:
            raise ValueError(f'Official listing checksum mismatch: {name}: {md5}')
        gzip.decompress(data)
        path = OUT / name
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f'Existing different file will not be overwritten: {path}')
        path.write_bytes(data)
        records.append({'path':path.relative_to(ROOT).as_posix(), 'provider_url':BASE + name,
                        'resolved_url':final_url, 'provider_listing_md5':expected_md5,
                        'sha256':hashlib.sha256(data).hexdigest(), 'bytes':len(data),
                        'role':'exploratory quality check only; not an unseen test day'})
        print('CODE_SAMPLE_DOWNLOADED', name, len(data), flush=True)
    (OUT / 'provider_metadata.json').write_text(json.dumps(records,indent=2), encoding='utf-8')
    print('CODE_SAMPLE_COMPLETE',len(records),flush=True)

if __name__ == '__main__':
    main()
