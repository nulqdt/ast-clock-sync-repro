"""Prepare only frozen reserved product windows, without executing observers."""
import argparse,csv,json
import numpy as np
from formal_study import ROOT,DESIGN,sha,require_freeze
from prepare_development_products import prepare,metadata


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--verify',action='store_true');args=ap.parse_args()
    d=require_freeze();folder=ROOT/'data/processed/code_reserved';manifest=ROOT/'configs/final_products.csv'
    with (ROOT/'configs/dataset_manifest.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['date'] in d['reserved_dates']]
    assert len(rows)==4 and all(r['role']=='reserved_test' for r in rows)
    ids,assign=metadata();source_hash=sha(ROOT/'src/prepare_development_products.py')
    if args.verify:
        with manifest.open(encoding='utf-8-sig',newline='') as f:oldrecords={r['file']:r for r in csv.DictReader(f)}
    else:folder.mkdir(parents=True,exist_ok=True)
    records=[]
    for row in rows:
        for system,arrays in prepare(row,ids,assign,source_hash).items():
            meta=json.loads(str(arrays['metadata_json']))
            meta.update(role='reserved_test',preparation_wrapper_sha256=sha(ROOT/'src/prepare_final_products.py'),
                        final_design_sha256=sha(DESIGN))
            arrays['metadata_json']=np.array(json.dumps(meta,sort_keys=True,ensure_ascii=False))
            path=folder/f"{row['date'].replace('-','')}_{system}.npz";rel=path.relative_to(ROOT).as_posix()
            if path.exists():
                if args.verify:assert sha(path)==oldrecords[rel]['sha256']
                with np.load(path,allow_pickle=False) as old:
                    assert set(old.files)==set(arrays)
                    for key,value in arrays.items():
                        if value.dtype.kind in 'fc':np.testing.assert_allclose(value,old[key],rtol=1e-12,atol=1e-11)
                        else:np.testing.assert_array_equal(value,old[key])
            elif args.verify:raise FileNotFoundError(path)
            else:
                with path.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,**arrays)
                path.with_suffix('.tmp').replace(path)
            records.append(dict(date=row['date'],role='reserved_test',system=system,
                                nodes=arrays['x'].shape[1],file=rel,sha256=sha(path)))
        print('FINAL_PRODUCT',row['date'],'three constellations',flush=True)
    records.sort(key=lambda r:(r['date'],r['system']))
    assert len(records)==12
    if args.verify:
        assert len(oldrecords)==len(records)
        for row in records:assert {k:str(v) for k,v in row.items()}==oldrecords[row['file']]
    else:
        with manifest.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    print('FINAL_PRODUCTS_'+('VERIFIED' if args.verify else 'PREPARED'),12,flush=True)


if __name__=='__main__':main()
