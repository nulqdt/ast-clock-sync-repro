"""Preprocess 2026 external CODE MGEX and matched GFZ products under the exact locked gauge.

Produces:
  1. Standard 4-h windows (12:00-16:00 GPS time, 480 epochs, 30 s) for 20 CODE dates x 3 systems
     under 03_Internal_Working_Archive/raw_products/data/processed/external_2026_4h/
  2. Full 24-h continuous windows (00:00-24:00 GPS time, 2880 epochs, 30 s) for 6 bimonthly CODE dates x 3 systems
     under 03_Internal_Working_Archive/raw_products/data/processed/external_2026_24h/
  3. Matched CODE vs GFZ 4-h windows for 6 bimonthly dates x 2 systems (GPS, Galileo)
     under 03_Internal_Working_Archive/raw_products/data/processed/external_2026_matched/

Uses 2026 IGS SINEX metadata for BDS-3 PRN assignment; original 25 locked files untouched.
"""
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
WORKSPACE = ROOT.parent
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

RAW_2026 = WORKSPACE / '03_Internal_Working_Archive/raw_products/data/raw/external_2026'
PROC_ROOT = WORKSPACE / '03_Internal_Working_Archive/raw_products/data/processed'
META_2026 = RAW_2026 / 'igs_satellite_metadata_2026.snx'


def load_meta_2026():
    identities = {}
    assignments = []
    block = None
    for line in META_2026.read_text(encoding='ascii', errors='ignore').splitlines():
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
                   times: np.ndarray, knots: set, role: str, min_nodes=15):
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
            'metadata_2026_sha256': sha(META_2026),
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
    prov = json.loads((ROOT / 'configs/external_2026_provenance.json').read_text(encoding='utf-8'))
    code_dates = sorted({r['date'] for r in prov if r['center'] == 'CODE' and r['status'] == 'DOWNLOADED_CHECKSUM_OK'})
    gfz_dates = sorted({r['date'] for r in prov if r['center'] == 'GFZ' and r['status'] == 'DOWNLOADED_CHECKSUM_OK'})
    identities, assignments = load_meta_2026()

    dir_4h = PROC_ROOT / 'external_2026_4h'; dir_4h.mkdir(parents=True, exist_ok=True)
    dir_24h = PROC_ROOT / 'external_2026_24h'; dir_24h.mkdir(parents=True, exist_ok=True)
    dir_match = PROC_ROOT / 'external_2026_matched'; dir_match.mkdir(parents=True, exist_ok=True)

    times_4h = np.arange(43200.0, 57600.0, 30.0)
    knots_4h = set(np.arange(43200.0, 57601.0, 300.0))
    times_24h = np.arange(0.0, 86400.0, 30.0)
    knots_24h = set(np.arange(0.0, 86401.0, 300.0))

    manifest_rows = []
    # 1. All 20 CODE 4-h windows
    for d in code_dates:
        f_clk = next(RAW_2026 / r['file'] for r in prov if r['center'] == 'CODE' and r['date'] == d and r['kind'] == 'CLK')
        f_orb = next(RAW_2026 / r['file'] for r in prov if r['center'] == 'CODE' and r['date'] == d and r['kind'] == 'ORB')
        outs = prepare_window(d, f_clk, f_orb, identities, assignments, times_4h, knots_4h, 'external_2026_4h')
        for sys_name, arrs in outs.items():
            out_p = dir_4h / f"{d.replace('-', '')}_{sys_name}.npz"
            np.savez_compressed(out_p, **arrs)
            manifest_rows.append(dict(date=d, window='4h', system=sys_name, nodes=int(arrs['x'].shape[1]),
                                      file=out_p.relative_to(WORKSPACE).as_posix(), sha256=sha(out_p)))
        print(f'PREPARED 4h {d}: G={outs["gps"]["x"].shape[1]} E={outs["galileo"]["x"].shape[1]} C={outs["bds3"]["x"].shape[1]}', flush=True)

    # 2. 6 bimonthly CODE 24-h windows + CODE/GFZ 4-h matched pairs
    for d in gfz_dates:
        c_clk = next(RAW_2026 / r['file'] for r in prov if r['center'] == 'CODE' and r['date'] == d and r['kind'] == 'CLK')
        c_orb = next(RAW_2026 / r['file'] for r in prov if r['center'] == 'CODE' and r['date'] == d and r['kind'] == 'ORB')
        outs24 = prepare_window(d, c_clk, c_orb, identities, assignments, times_24h, knots_24h, 'external_2026_24h')
        for sys_name, arrs in outs24.items():
            out_p = dir_24h / f"{d.replace('-', '')}_{sys_name}.npz"
            np.savez_compressed(out_p, **arrs)
            manifest_rows.append(dict(date=d, window='24h', system=sys_name, nodes=int(arrs['x'].shape[1]),
                                      file=out_p.relative_to(WORKSPACE).as_posix(), sha256=sha(out_p)))
        print(f'PREPARED 24h {d}: G={outs24["gps"]["x"].shape[1]} E={outs24["galileo"]["x"].shape[1]} C={outs24["bds3"]["x"].shape[1]}', flush=True)

        g_clk = next(RAW_2026 / r['file'] for r in prov if r['center'] == 'GFZ' and r['date'] == d and r['kind'] == 'CLK')
        g_orb = next(RAW_2026 / r['file'] for r in prov if r['center'] == 'GFZ' and r['date'] == d and r['kind'] == 'ORB')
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
                                      file=out_m.relative_to(WORKSPACE).as_posix(), sha256=sha(out_m)))
        print(f'PREPARED matched CODE/GFZ 4h {d}', flush=True)

    with (ROOT / 'configs/external_2026_products.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0]))
        w.writeheader()
        w.writerows(manifest_rows)
    print(f'EXTERNAL_2026_PRODUCTS_READY total_files={len(manifest_rows)}', flush=True)


if __name__ == '__main__':
    main()
