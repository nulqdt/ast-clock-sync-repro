"""Preprocess 2026 external CODE MGEX and matched GFZ products under the exact locked gauge.

Derived portable version using standalone package-relative paths (`data/raw/external_2026`,
`data/processed/`) with ordinary CLI overrides (`--raw-dir`, `--proc-dir`, `--manifest-out`).
The byte-identical historical 2026-12-03 frozen copy is preserved in:
  src/frozen_historical/prepare_external_2026_products_frozen_20261203.py
Original 25 locked files remain untouched.
"""
import argparse
import os
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import csv
import gzip
import json
import numpy as np
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from prepare_development_products import sha, seconds, SYSTEMS


def read_products_2026(clk_path: Path, sp3_path: Path, origin: datetime, center: str, allowed_frames=('IGS20', 'IGb20', 'IGc20')):
    clocks = defaultdict(dict)
    positions = defaultdict(dict)
    ch, sh = [], []
    inside = True
    epoch = None
    with gzip.open(clk_path, 'rt', encoding='ascii') as f:
        for line in f:
            if inside:
                ch.append(line.rstrip())
                if 'END OF HEADER' in line:
                    inside = False
            elif line.startswith(('AS G', 'AS E', 'AS C')):
                p = line.split()
                t = seconds(p[2:8], origin)
                val = float(p[9]) * 1e9
                if np.isfinite(val):
                    if t in clocks[p[1]]:
                        raise ValueError('Duplicate clock sample')
                    clocks[p[1]][t] = val
    tids = [line[:60].strip() for line in ch if 'TIME SYSTEM ID' in line]
    if center == 'CODE':
        assert tids == ['GPS'], f'Unexpected CODE time system: {tids}'
    elif center == 'GFZ':
        assert tids in ([], ['GPS'])
        assert any('Clocks are re-aligned to broadcast GPS time' in line for line in ch)
    with gzip.open(sp3_path, 'rt', encoding='ascii') as f:
        for line in f:
            if line.startswith('* '):
                epoch = seconds(line.split()[1:7], origin)
            elif line.startswith(('PG', 'PE', 'PC')) and epoch is not None:
                sat = line[1:4]
                xyz = np.array([float(line[j:j + 14]) for j in (4, 18, 32)])
                if np.isfinite(xyz).all() and 6000 < np.linalg.norm(xyz) < 100000:
                    if epoch in positions[sat]:
                        raise ValueError('Duplicate orbit epoch')
                    positions[sat][epoch] = xyz
            elif epoch is None:
                sh.append(line.rstrip())
    assert any(line.startswith('%c') and 'GPS' in line.split() for line in sh)
    frame = next(line for line in sh if line.startswith('#') and not line.startswith('##')).split()[-3]
    if frame not in allowed_frames:
        raise ValueError('Coordinate frame requires review: ' + frame)
    return clocks, positions, frame, ch

DEFAULT_RAW_2026 = ROOT / 'data/raw/external_2026'
DEFAULT_PROC_ROOT = ROOT / 'data/processed'


def load_meta_2026(meta_path: Path):
    identities = {}
    assignments = []
    block = None
    for line in meta_path.read_text(encoding='ascii', errors='ignore').splitlines():
        if line.startswith('+'):
            block = line[1:].strip()
            continue
        if line.startswith('-'):
            block = None
            continue
        if not line.strip() or line.lstrip().startswith('*'):
            continue
        p = line.split()
        if block == 'SATELLITE/IDENTIFIER':
            identities[p[0]] = p[3]
        elif block == 'SATELLITE/PRN':
            assignments.append(tuple(p[:4]))
    return identities, assignments


def prepare_window(date_str: str, clk_path: Path, sp3_path: Path, identities, assignments,
                   meta_sha: str, times: np.ndarray, knots: set, role: str, min_nodes=15):
    day = datetime.fromisoformat(date_str)
    clock, pos, frame, ch = read_products_2026(clk_path, sp3_path, day, 'CODE')
    dd = f'{day.year}:{day.timetuple().tm_yday:03d}'
    sec0 = int(times[0])
    sec1 = int(times[-1])
    t0, t1 = f'{dd}:{sec0:05d}', f'{dd}:{sec1:05d}'

    def is_bds3(prn):
        active = [svn for svn, a, b, p in assignments if p == prn and a <= t0 and (b == '0000:000:00000' or b >= t1)]
        return len(active) == 1 and identities.get(active[0], '').startswith('BDS-3')

    outputs = {}
    for prefix, (label, key) in SYSTEMS.items():
        sats = sorted(
            s for s in set(clock) & set(pos)
            if s.startswith(prefix)
            and (prefix != 'C' or is_bds3(s))
            and set(times).issubset(clock[s])
            and knots.issubset(pos[s])
        )
        if len(sats) < min_nodes:
            raise ValueError(f'{date_str} {label}: insufficient eligible satellites ({len(sats)} < {min_nodes})')
        raw = np.array([[clock[s][t] for s in sats] for t in times], dtype=float)
        xyz = []
        for sat in sats:
            t_orb = np.array(sorted(pos[sat]), dtype=float)
            v_orb = np.array([pos[sat][x] for x in t_orb], dtype=float)
            if times[0] < t_orb[0] or times[-1] > t_orb[-1]:
                raise ValueError(f'{date_str} {sat}: orbit extrapolation forbidden')
            xyz.append(CubicSpline(t_orb, v_orb, axis=0, bc_type='not-a-knot', extrapolate=False)(times))
        xyz = np.stack(xyz, axis=1)
        aligned = raw - raw[0]
        aligned -= aligned.mean(axis=1, keepdims=True)
        drift = np.zeros_like(aligned)
        drift[1:] = np.diff(aligned, axis=0) / 30.0
        provenance = {
            'date': date_str, 'role': role, 'constellation': label, 'center': 'CODE',
            'time_system': 'GPS', 'frame': frame,
            'window_s': [float(times[0]), float(times[-1])], 'epochs': int(len(times)),
            'inputs': {clk_path.name: sha(clk_path), sp3_path.name: sha(sp3_path)},
            'metadata_2026_sha256': meta_sha,
        }
        outputs[key] = {
            'time_s': times - times[0],
            'gps_seconds_of_day': times,
            'satellites': np.array(sats),
            'clock_product_ns': raw,
            'x': np.stack((aligned, drift), axis=2),
            'positions_km': xyz,
            'metadata_json': np.array(json.dumps(provenance, sort_keys=True, ensure_ascii=False)),
        }
        assert np.isfinite(xyz).all() and np.isfinite(outputs[key]['x']).all()
    return outputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw-dir', type=Path, default=DEFAULT_RAW_2026, help='Raw 2026 directory (default: data/raw/external_2026).')
    ap.add_argument('--proc-dir', type=Path, default=DEFAULT_PROC_ROOT, help='Processed output directory (default: data/processed).')
    ap.add_argument('--provenance', type=Path, default=ROOT / 'configs/external_2026_provenance.json', help='Provenance JSON listing CODE/GFZ files.')
    ap.add_argument('--manifest-out', type=Path, default=ROOT / 'configs/external_2026_products_local.csv',
                    help='Output product manifest path (default keeps archived external_2026_products.csv intact).')
    ap.add_argument('--dates', nargs='+', default=None,
                    help='Optional subset of ISO dates (e.g. 2026-01-10) to prepare (default: all dates in provenance).')
    ap.add_argument('--only-4h', action='store_true',
                    help='Prepare only 4h CODE windows (skips 24h and matched CODE/GFZ preparation; useful for minimal smoke replay).')
    args = ap.parse_args()

    raw_dir = args.raw_dir if args.raw_dir.is_absolute() else (ROOT / args.raw_dir)
    proc_root = args.proc_dir if args.proc_dir.is_absolute() else (ROOT / args.proc_dir)
    prov_path = args.provenance if args.provenance.is_absolute() else (ROOT / args.provenance)
    manifest_out = args.manifest_out if args.manifest_out.is_absolute() else (ROOT / args.manifest_out)
    meta_path = raw_dir / 'igs_satellite_metadata_2026.snx'

    prov = json.loads(prov_path.read_text(encoding='utf-8'))
    code_dates = sorted({r['date'] for r in prov if r['center'] == 'CODE' and r['status'] == 'DOWNLOADED_CHECKSUM_OK'})
    gfz_dates = sorted({r['date'] for r in prov if r['center'] == 'GFZ' and r['status'] == 'DOWNLOADED_CHECKSUM_OK'})
    if args.dates:
        wanted = set(args.dates)
        unknown = wanted - set(code_dates)
        if unknown:
            ap.error(f'Requested date(s) not in provenance: {sorted(unknown)}')
        code_dates = [d for d in code_dates if d in wanted]
        gfz_dates = [d for d in gfz_dates if d in wanted]
    if args.only_4h:
        gfz_dates = []
    identities, assignments = load_meta_2026(meta_path)
    meta_sha = sha(meta_path)

    dir_4h = proc_root / 'external_2026_4h'; dir_4h.mkdir(parents=True, exist_ok=True)
    dir_24h = proc_root / 'external_2026_24h'; dir_24h.mkdir(parents=True, exist_ok=True)
    dir_match = proc_root / 'external_2026_matched'; dir_match.mkdir(parents=True, exist_ok=True)

    times_4h = np.arange(43200.0, 57600.0, 30.0)
    knots_4h = set(np.arange(43200.0, 57601.0, 300.0))
    times_24h = np.arange(0.0, 86400.0, 30.0)
    knots_24h = set(np.arange(0.0, 86401.0, 300.0))

    def _rel_str(p: Path) -> str:
        return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.as_posix()

    manifest_rows = []
    # 1. All 20 CODE 4-h windows
    for d in code_dates:
        f_clk = next(raw_dir / r['file'] for r in prov if r['center'] == 'CODE' and r['date'] == d and r['kind'] == 'CLK')
        f_orb = next(raw_dir / r['file'] for r in prov if r['center'] == 'CODE' and r['date'] == d and r['kind'] == 'ORB')
        outs = prepare_window(d, f_clk, f_orb, identities, assignments, meta_sha, times_4h, knots_4h, 'external_2026_4h')
        for sys_name, arrs in outs.items():
            out_p = dir_4h / f"{d.replace('-', '')}_{sys_name}.npz"
            np.savez_compressed(out_p, **arrs)
            manifest_rows.append(dict(date=d, window='4h', system=sys_name, nodes=int(arrs['x'].shape[1]),
                                      file=_rel_str(out_p), sha256=sha(out_p)))
        print(f'PREPARED 4h {d}: G={outs["gps"]["x"].shape[1]} E={outs["galileo"]["x"].shape[1]} C={outs["bds3"]["x"].shape[1]}', flush=True)

    # 2. 6 bimonthly CODE 24-h windows + CODE/GFZ 4-h matched pairs
    for d in gfz_dates:
        c_clk = next(raw_dir / r['file'] for r in prov if r['center'] == 'CODE' and r['date'] == d and r['kind'] == 'CLK')
        c_orb = next(raw_dir / r['file'] for r in prov if r['center'] == 'CODE' and r['date'] == d and r['kind'] == 'ORB')
        outs24 = prepare_window(d, c_clk, c_orb, identities, assignments, meta_sha, times_24h, knots_24h, 'external_2026_24h')
        for sys_name, arrs in outs24.items():
            out_p = dir_24h / f"{d.replace('-', '')}_{sys_name}.npz"
            np.savez_compressed(out_p, **arrs)
            manifest_rows.append(dict(date=d, window='24h', system=sys_name, nodes=int(arrs['x'].shape[1]),
                                      file=_rel_str(out_p), sha256=sha(out_p)))
        print(f'PREPARED 24h {d}: G={outs24["gps"]["x"].shape[1]} E={outs24["galileo"]["x"].shape[1]} C={outs24["bds3"]["x"].shape[1]}', flush=True)

        g_clk = next(raw_dir / r['file'] for r in prov if r['center'] == 'GFZ' and r['date'] == d and r['kind'] == 'CLK')
        g_orb = next(raw_dir / r['file'] for r in prov if r['center'] == 'GFZ' and r['date'] == d and r['kind'] == 'ORB')
        prod_pair = dict(
            CODE=read_products_2026(c_clk, c_orb, datetime.fromisoformat(d), 'CODE')[:3],
            GFZ=read_products_2026(g_clk, g_orb, datetime.fromisoformat(d), 'GFZ')[:3],
        )
        for prefix, sys_name in (('G', 'gps'), ('E', 'galileo')):
            complete = [
                {s for s in set(c) & set(p) if s.startswith(prefix) and set(times_4h).issubset(c[s]) and knots_4h.issubset(p[s])}
                for c, p, _ in prod_pair.values()
            ]
            sats = sorted(set.intersection(*complete))
            assert len(sats) >= 15
            arrays = dict(time_s=times_4h - times_4h[0], gps_seconds_of_day=times_4h, satellites=np.array(sats))
            for center, (clock, pos, _) in prod_pair.items():
                raw = np.array([[clock[s][t] for s in sats] for t in times_4h], dtype=float)
                aligned = raw - raw[0]
                aligned -= aligned.mean(axis=1, keepdims=True)
                drift = np.zeros_like(aligned)
                drift[1:] = np.diff(aligned, axis=0) / 30.0
                xyz = np.stack([
                    CubicSpline(np.array(sorted(pos[sat])), np.array([pos[sat][x] for x in sorted(pos[sat])]),
                                axis=0, bc_type='not-a-knot', extrapolate=False)(times_4h)
                    for sat in sats
                ], axis=1)
                arrays[center + '_x'] = np.stack((aligned, drift), axis=2)
                arrays[center + '_native_positions_km'] = xyz
            arrays['positions_km'] = arrays['CODE_native_positions_km']
            out_m = dir_match / f"{d.replace('-', '')}_{sys_name}.npz"
            np.savez_compressed(out_m, **arrays)
            manifest_rows.append(dict(date=d, window='matched_4h', system=sys_name, nodes=len(sats),
                                      file=_rel_str(out_m), sha256=sha(out_m)))
        print(f'PREPARED matched CODE/GFZ 4h {d}', flush=True)

    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    with manifest_out.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0]))
        w.writeheader()
        w.writerows(manifest_rows)
    print(f'EXTERNAL_2026_PRODUCTS_READY total_files={len(manifest_rows)} manifest={manifest_out}', flush=True)


if __name__ == '__main__':
    main()
