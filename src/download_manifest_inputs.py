"""Acquire exact official products listed in the released data manifest."""
from pathlib import Path
import argparse,csv,hashlib,time
from urllib.request import Request,urlopen
ROOT=Path(__file__).resolve().parent.parent

# Explicit versioned retrieval override for the frozen 2025 IGS satellite metadata
# (release 2441), whose unversioned manifest URL now serves a newer release.
HISTORICAL_URL_OVERRIDES={
    (
        'data/raw/code_mgex_qc_sample/igs_satellite_metadata.snx',
        'ac93d053eac7d8b08ce129b6af98667e1867296e1685417d38c081cd046558ae',
    ): 'https://files.igs.org/pub/station/general/old_sat_meta/igs_satellite_metadata_2441.snx',
}

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def resolve_source_url(row):
    return HISTORICAL_URL_OVERRIDES.get((row['file'],row['sha256']),row['source'])

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--scope',choices=('formal','all'),default='formal')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--metadata-only',action='store_true',help='Restrict to the frozen 2025 IGS satellite metadata entry (release 2441).')
    parser.add_argument('--dest-root',type=Path,default=ROOT,help='Optional target base directory (default: package root).')
    args=parser.parse_args()
    dest_root=(args.dest_root if args.dest_root.is_absolute() else (ROOT/args.dest_root)).resolve()
    with (ROOT/'reports/Data_Manifest.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    count=0
    for row in rows:
        if not row['source'].startswith(('http://','https://','ftp://')):
            continue
        if args.metadata_only and row['role']!='satellite_identification':
            continue
        if args.scope=='formal' and row['role'] not in ('reserved_test','satellite_identification'):
            continue
        target=(dest_root/row['file']).resolve()
        if not target.is_relative_to(dest_root):
            raise ValueError('Manifest path escapes destination root')
        source_url=resolve_source_url(row)
        if not target.exists():
            if args.check:
                raise FileNotFoundError(row['file'])
            target.parent.mkdir(parents=True,exist_ok=True)
            temporary=target.with_suffix(target.suffix+'.part')
            for attempt in range(3):
                try:
                    with urlopen(Request(source_url,headers={'User-Agent':'AST-reproduction/1.0'}),timeout=120) as response, temporary.open('wb') as output:
                        while chunk:=response.read(1024*1024):
                            output.write(chunk)
                    if digest(temporary)!=row['sha256']:
                        raise ValueError('Official response differs from frozen source: '+row['file'])
                    temporary.replace(target)
                    break
                except (OSError,ValueError):
                    if attempt==2:
                        raise
                    time.sleep(2*(attempt+1))
                finally:
                    if temporary.exists():
                        temporary.unlink()
        if digest(target)!=row['sha256']:
            raise ValueError('Source checksum mismatch: '+row['file'])
        count+=1
        print('SOURCE_VERIFIED',row['file'],flush=True)
    if count==0:
        raise ValueError('No source rows selected')
    print('INPUT_SOURCES_COMPLETE',count,flush=True)

if __name__=='__main__':
    main()
