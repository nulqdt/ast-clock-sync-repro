"""Resume fixed computations, fully replay them, and build their summaries.

Ordinary Python orchestration; no service, plugin, special interpreter or
machine-specific path. Scientific programs retain all outputs and stop on any
failed check. Console output is sufficient; no progress log is written.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,subprocess,sys

ROOT=Path(__file__).resolve().parent.parent


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=8);args=ap.parse_args()
    if args.workers<1:raise ValueError('Positive worker count required')
    stages=[
        ['run_final_study.py','--workers',str(args.workers)],
        ['run_final_study.py','--verify','--workers',str(args.workers)],
        ['summarize_final_study.py'],
        ['prepare_matched_products.py','--verify'],
        ['run_matched_center_study.py','--workers',str(args.workers)],
        ['run_matched_center_study.py','--verify','--workers',str(args.workers)]]
    for stage in stages:
        command=[sys.executable,'-B','-X','utf8',str(ROOT/'src'/stage[0]),*stage[1:]]
        print('REGISTERED_STAGE',*stage,flush=True)
        result=subprocess.run(command,cwd=ROOT,text=True,encoding='utf-8',errors='replace',
                              stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        print(result.stdout,flush=True)
        if result.returncode:
            # Retain only an actual failed scientific execution, not a routine
            # operation log. The failed stage and diagnostics prevent a false PASS.
            failure=dict(status='FAIL',stage=stage,returncode=result.returncode,
                         stderr=result.stderr,stdout_tail=result.stdout[-4000:],
                         utc=datetime.now(timezone.utc).isoformat())
            (ROOT/'results/registered_study_failure.json').write_text(json.dumps(failure,indent=2),encoding='utf-8')
            raise SystemExit(result.returncode)
    print('REGISTERED_STUDIES_COMPLETE',flush=True)


if __name__=='__main__':main()
