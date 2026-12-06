"""Prepare the registered validation dates with the unchanged product parser.

No observer is executed. Original development files and manifest are unchanged.
"""
from pathlib import Path
import argparse, csv, json
import numpy as np
from prepare_development_products import prepare, metadata, sha, META

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT/'data/processed/code_validation'
MANIFEST = ROOT/'configs/validation_products.csv'
PROTOCOL = ROOT/'configs/validation_selection_protocol.json'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--verify', action='store_true')
    args = ap.parse_args()
    protocol = json.loads(PROTOCOL.read_text(encoding='utf-8'))
    split = json.loads((ROOT/'configs/test_split.json').read_text(encoding='utf-8'))
    assert protocol['dates'] == split['validation']
    assert not set(protocol['dates']) & set(split['development']+split['reserved_test'])
    with (ROOT/'configs/dataset_manifest.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['date'] in protocol['dates']]
    assert len(rows) == 4 and all(r['role'] == 'validation' for r in rows)
    identities, assignments = metadata()
    dependency = 'src/prepare_development_products.py'
    source_hash = sha(ROOT/dependency)
    wrapper_hash = sha(Path(__file__))
    if args.verify:
        with MANIFEST.open(encoding='utf-8-sig', newline='') as f:
            old_records = {r['file']: r for r in csv.DictReader(f)}
    else:
        OUTPUT.mkdir(parents=True, exist_ok=True)
    records = []
    for row in rows:
        outputs = prepare(row, identities, assignments, source_hash)
        for system, arrays in outputs.items():
            provenance = json.loads(str(arrays['metadata_json']))
            provenance.update(role='validation', preparation_wrapper_sha256=wrapper_hash,
                              validation_protocol_sha256=sha(PROTOCOL))
            arrays['metadata_json'] = np.array(json.dumps(provenance, sort_keys=True, ensure_ascii=False))
            path = OUTPUT/f"{row['date'].replace('-', '')}_{system}.npz"
            relative = path.relative_to(ROOT).as_posix()
            if path.exists():
                if args.verify and sha(path) != old_records[relative]['sha256']:
                    raise ValueError('Saved product checksum mismatch: '+relative)
                with np.load(path, allow_pickle=False) as old:
                    assert set(old.files) == set(arrays)
                    for key, value in arrays.items():
                        if value.dtype.kind in 'fc':
                            np.testing.assert_allclose(value, old[key], rtol=1e-12, atol=1e-11)
                        else:
                            np.testing.assert_array_equal(value, old[key])
            elif args.verify:
                raise FileNotFoundError(path)
            else:
                with path.with_suffix('.tmp').open('wb') as f:
                    np.savez_compressed(f, **arrays)
                path.with_suffix('.tmp').replace(path)
            records.append(dict(date=row['date'], role='validation', system=system,
                                nodes=arrays['x'].shape[1], file=relative, sha256=sha(path)))
        print('VALIDATION_PRODUCT', row['date'], 'GPS/Galileo/BDS-3', flush=True)
    records.sort(key=lambda r: (r['date'], r['system']))
    assert len(records) == 12
    if args.verify:
        assert len(old_records) == len(records)
        for row in records:
            assert {k: str(v) for k, v in row.items()} == old_records[row['file']]
    else:
        with MANIFEST.open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader(); writer.writerows(records)
    print('VALIDATION_PREPARATION_VERIFIED' if args.verify else 'VALIDATION_PREPARATION_COMPLETE',
          12, 'products; no reserved dates', flush=True)


if __name__ == '__main__':
    main()
