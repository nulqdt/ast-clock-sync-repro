"""Download strictly pre-selected 2026 CODE MGEX and GFZ Final products for external validation.

Predefined calendar rule (fixed before inspecting any 2026 outcomes):
  - Primary external 2026 set (20 dates): 10th and 24th of Jan-Oct 2026 (10 months).
  - Cross-center GFZ sensitivity subset (6 dates): 10th of Jan, Mar, May, Jul, Sep, Oct 2026.
  - Updated 2026 IGS SINEX satellite metadata for exact BDS-3 PRN assignment.

All files are verified via gzip decompression, SHA-256 checksum, and (where provided by
AIUB/Switch S3) provider MD5 ETag, and saved under `data/raw/external_2026/` inside this
reproducibility package (configurable via `--raw-dir`).
Original 25 SHA-256 locked baseline files remain untouched.

Usage:
  python -B src/download_external_2026_products.py --check [--raw-dir PATH]
  python -B src/download_external_2026_products.py --check-partial [--raw-dir PATH]
  python -B src/download_external_2026_products.py [--raw-dir PATH] [--dates YYYY-MM-DD ...] [--skip-gfz] [--provenance-out PATH]

Versioned IGS metadata source:
  The frozen 2026 campaign uses IGS satellite metadata release 2446
  (SHA-256: 189274f65f8a512f5ccca9a7e86966d1e727bb3645fe9247d8e03244f255b96c),
  saved locally as `igs_satellite_metadata_2026.snx`. This script retrieves the
  official versioned file directly from:
    1) https://files.igs.org/pub/station/general/igs_satellite_metadata_2446.snx
    2) https://files.igs.org/pub/station/general/old_sat_meta/igs_satellite_metadata_2446.snx
  (official permanent IGS archive for prior versioned releases) and verifies the
  exact frozen SHA-256 rather than relying on the periodically overwritten
  unversioned `igs_satellite_metadata.snx` link.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path
from urllib.request import Request, urlopen
import argparse
import csv
import gzip
import hashlib
import json
import re
import time

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_2026 = ROOT / 'data/raw/external_2026'

CODE_BASE = 'https://download.aiub.unibe.ch/CODE_MGEX/CODE/2026/'
GFZ_BASE = 'https://isdc-data.gfz.de/gnss/products/final/'
IGS_META_RELEASE = '2446'
IGS_META_SHA256 = '189274f65f8a512f5ccca9a7e86966d1e727bb3645fe9247d8e03244f255b96c'
IGS_META_URLS = (
    f'https://files.igs.org/pub/station/general/igs_satellite_metadata_{IGS_META_RELEASE}.snx',
    f'https://files.igs.org/pub/station/general/old_sat_meta/igs_satellite_metadata_{IGS_META_RELEASE}.snx',
)

PRIMARY_DATES = tuple(date(2026, m, d) for m in range(1, 11) for d in (10, 24))
GFZ_DATES = tuple(date(2026, m, 10) for m in (1, 3, 5, 7, 9, 10))
CODE_SUFFIXES = ('05M_ORB.SP3.gz', '30S_CLK.CLK.gz')
GFZ_SUFFIXES = ('15M_ORB.SP3.gz', '30S_CLK.CLK.gz')
GPS_EPOCH = date(1980, 1, 6)


def gps_week(day: date) -> int:
    return (day - GPS_EPOCH).days // 7


def download_one(urls, dest: Path, expected_md5_required: bool, meta_info: dict, expected_sha256: str | None = None):
    url_list = (urls,) if isinstance(urls, str) else tuple(urls)
    primary_url = url_list[0]
    last_err = None
    for url in url_list:
        for attempt in range(3):
            try:
                if dest.exists() and dest.stat().st_size > 1000:
                    data = dest.read_bytes()
                    if dest.name.endswith('.gz'):
                        gzip.decompress(data)
                    sha_hex = hashlib.sha256(data).hexdigest()
                    if expected_sha256 and sha_hex != expected_sha256:
                        raise ValueError(f'Existing file SHA-256 {sha_hex} != expected {expected_sha256}')
                    with urlopen(Request(url, method='HEAD', headers={'User-Agent': 'AST-External2026/1.0'}), timeout=60) as r:
                        etag = (r.headers.get('ETag') or '').strip('"').lower()
                        resolved = r.geturl()
                    md5_hex = hashlib.md5(data).hexdigest()
                    if expected_md5_required and re.fullmatch(r'[0-9a-f]{32}', etag) and md5_hex != etag:
                        raise ValueError(f'Existing file MD5 {md5_hex} != ETag {etag}')
                    return {
                        **meta_info,
                        'url': url,
                        'resolved_url': resolved,
                        'provider_etag_md5': etag if re.fullmatch(r'[0-9a-f]{32}', etag) else '',
                        'md5': md5_hex,
                        'sha256': sha_hex,
                        'bytes': len(data),
                        'status': 'DOWNLOADED_CHECKSUM_OK',
                    }
                with urlopen(Request(url, headers={'User-Agent': 'AST-External2026/1.0'}), timeout=120) as r:
                    etag = (r.headers.get('ETag') or '').strip('"').lower()
                    resolved = r.geturl()
                    data = r.read()
                if dest.name.endswith('.gz'):
                    gzip.decompress(data)
                sha_hex = hashlib.sha256(data).hexdigest()
                if expected_sha256 and sha_hex != expected_sha256:
                    raise ValueError(f'Downloaded SHA-256 {sha_hex} != expected {expected_sha256}')
                md5_hex = hashlib.md5(data).hexdigest()
                if expected_md5_required:
                    if not re.fullmatch(r'[0-9a-f]{32}', etag):
                        raise ValueError('Missing simple MD5 ETag from CODE provider')
                    if md5_hex != etag:
                        raise ValueError(f'Downloaded MD5 {md5_hex} != ETag {etag}')
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(dest.suffix + '.tmp')
                tmp.write_bytes(data)
                tmp.replace(dest)
                return {
                    **meta_info,
                    'url': url,
                    'resolved_url': resolved,
                    'provider_etag_md5': etag if re.fullmatch(r'[0-9a-f]{32}', etag) else '',
                    'md5': md5_hex,
                    'sha256': sha_hex,
                    'bytes': len(data),
                    'status': 'DOWNLOADED_CHECKSUM_OK',
                }
            except Exception as exc:
                last_err = f'{type(exc).__name__}: {exc}'
                time.sleep(1 * (attempt + 1))
    return {
        **meta_info,
        'url': primary_url,
        'resolved_url': '',
        'provider_etag_md5': '',
        'md5': '',
        'sha256': '',
        'bytes': 0,
        'status': f'FAILED: {last_err}',
    }


def check_existing_products(raw_dir: Path, allow_partial: bool = False):
    """Offline SHA-256 verification against configs/external_2026_provenance.json without network access.

    Distinguishes:
      - COMPLETE: all expected files present and all SHA-256 digests match.
      - INCOMPLETE (missing files): non-zero exit under strict --check; labeled PARTIAL under --check-partial.
      - MISMATCH (checksum mismatch): always exits non-zero (including if upstream igs_satellite_metadata.snx changed).
    """
    prov_ref = ROOT / 'configs/external_2026_provenance.json'
    expected = json.loads(prov_ref.read_text(encoding='utf-8'))
    present = 0
    missing = []
    mismatches = []
    for rec in expected:
        fp = raw_dir / rec['file']
        if not fp.exists():
            missing.append(rec['file'])
            continue
        present += 1
        h = hashlib.sha256(fp.read_bytes()).hexdigest()
        if h != rec['sha256']:
            mismatches.append((rec['file'], rec['sha256'][:12], h[:12]))

    total = len(expected)
    if mismatches:
        print(
            f'[FAIL] CHECKSUM_MISMATCH raw_dir={raw_dir}: '
            f'present={present}/{total}, missing={len(missing)}, sha256_mismatches={len(mismatches)}',
            flush=True,
        )
        for fn, exp_h, got_h in mismatches[:10]:
            print(f'  MISMATCH {fn}: expected={exp_h}... got={got_h}...', flush=True)
        if any(fn == 'igs_satellite_metadata_2026.snx' for fn, _, _ in mismatches):
            print(
                f'  NOTE: Exact reproduction requires official IGS versioned release {IGS_META_RELEASE} '
                f'(igs_satellite_metadata_{IGS_META_RELEASE}.snx from files.igs.org/pub/station/general/ or old_sat_meta/), '
                f'matching SHA-256 {IGS_META_SHA256[:16]}... in configs/external_2026_provenance.json.',
                flush=True,
            )
        raise SystemExit(1)

    if missing:
        sample = ', '.join(missing[:5]) + (' ...' if len(missing) > 5 else '')
        if allow_partial:
            print(
                f'[PARTIAL] Incomplete raw_dir={raw_dir}: '
                f'checked_present={present}/{total}, missing={len(missing)}, sha256_mismatches=0 '
                f'(PARTIAL check only — NOT a complete-input pass; missing e.g.: {sample})',
                flush=True,
            )
            return
        print(
            f'[FAIL] INCOMPLETE raw_dir={raw_dir}: '
            f'present={present}/{total}, missing={len(missing)}, sha256_mismatches=0 '
            f'(missing e.g.: {sample})',
            flush=True,
        )
        raise SystemExit(1)

    print(
        f'[PASS] COMPLETE raw_dir={raw_dir}: '
        f'present={present}/{total}, missing=0, sha256_mismatches=0',
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(
        description='Download or verify the 53 pre-selected 2026 CODE MGEX, GFZ Final, and IGS SINEX metadata inputs.'
    )
    ap.add_argument('--raw-dir', type=Path, default=DEFAULT_RAW_2026, help='Target raw 2026 directory (default: data/raw/external_2026).')
    ap.add_argument('--provenance-out', type=Path, default=ROOT / 'configs/external_2026_provenance_local.json',
                    help='Output provenance JSON path (default keeps archived provenance intact).')
    ap.add_argument('--check', action='store_true',
                    help='Strict offline completeness & SHA-256 check (requires all 53 files present and matching; exits non-zero if any file is missing or mismatched).')
    ap.add_argument('--check-partial', action='store_true',
                    help='Explicit partial offline SHA-256 check on whichever files are present (fails on mismatches; labels missing files as PARTIAL, not complete).')
    ap.add_argument('--dates', nargs='+', default=None,
                    help='Optional subset of ISO dates (e.g. 2026-01-10) to download alongside versioned IGS metadata release 2446 (default: all 20 CODE + 6 GFZ dates).')
    ap.add_argument('--skip-gfz', action='store_true',
                    help='Skip GFZ matched-center downloads (useful for minimal CODE-only single-date smoke checks).')
    args = ap.parse_args()

    raw_dir = args.raw_dir if args.raw_dir.is_absolute() else (ROOT / args.raw_dir)
    if args.check and args.check_partial:
        ap.error('Specify at most one of --check or --check-partial.')
    if args.check:
        check_existing_products(raw_dir, allow_partial=False)
        return
    if args.check_partial:
        check_existing_products(raw_dir, allow_partial=True)
        return

    expected_map = {
        rec['file']: rec['sha256']
        for rec in json.loads((ROOT / 'configs/external_2026_provenance.json').read_text(encoding='utf-8'))
    }
    if args.dates:
        wanted_dates = set(date.fromisoformat(d) for d in args.dates)
        unknown = wanted_dates - set(PRIMARY_DATES)
        if unknown:
            ap.error(f'Requested date(s) not in frozen 2026 set: {sorted(d.isoformat() for d in unknown)}')
        code_dates = tuple(d for d in PRIMARY_DATES if d in wanted_dates)
        gfz_dates = () if args.skip_gfz else tuple(d for d in GFZ_DATES if d in wanted_dates)
    else:
        code_dates = PRIMARY_DATES
        gfz_dates = () if args.skip_gfz else GFZ_DATES

    raw_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    # 1. Official versioned IGS metadata release 2446 (general/ with permanent old_sat_meta/ fallback)
    jobs.append((
        IGS_META_URLS,
        raw_dir / 'igs_satellite_metadata_2026.snx',
        False,
        {'date': '', 'center': 'IGS', 'kind': 'metadata', 'file': 'igs_satellite_metadata_2026.snx'},
        IGS_META_SHA256,
    ))
    # 2. CODE dates
    for day in code_dates:
        doy = day.timetuple().tm_yday
        for suf in CODE_SUFFIXES:
            name = f'COD0MGXFIN_{day:%Y}{doy:03d}0000_01D_{suf}'
            jobs.append((
                CODE_BASE + name,
                raw_dir / name,
                True,
                {'date': day.isoformat(), 'center': 'CODE', 'kind': 'ORB' if 'ORB' in suf else 'CLK', 'file': name},
                expected_map.get(name),
            ))
    # 3. GFZ matched dates
    for day in gfz_dates:
        doy = day.timetuple().tm_yday
        wk = gps_week(day)
        for suf in GFZ_SUFFIXES:
            name = f'GFZ0OPSFIN_{day:%Y}{doy:03d}0000_01D_{suf}'
            jobs.append((
                f'{GFZ_BASE}w{wk}/{name}',
                raw_dir / name,
                False,
                {'date': day.isoformat(), 'center': 'GFZ', 'kind': 'ORB' if 'ORB' in suf else 'CLK', 'file': name},
                expected_map.get(name),
            ))

    records = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(download_one, *j) for j in jobs]
        for fut in as_completed(futs):
            rec = fut.result()
            records.append(rec)
            print(f"EXT2026_DL {len(records):2d}/{len(jobs):2d} {rec['center']:4s} {rec['date']:10s} {rec['kind']:8s} {rec['status']}", flush=True)

    records.sort(key=lambda r: (r['center'], r['date'], r['file']))
    prov_path = args.provenance_out if args.provenance_out.is_absolute() else (ROOT / args.provenance_out)
    prov_path.write_text(json.dumps(records, indent=2), encoding='utf-8')
    failed = [r for r in records if r['status'] != 'DOWNLOADED_CHECKSUM_OK']
    print(f'DOWNLOAD_COMPLETE ok={len(records)-len(failed)}/{len(records)} failed={len(failed)} prov={prov_path}', flush=True)
    if failed:
        for f in failed:
            print('FAILED_ROW:', f, flush=True)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
