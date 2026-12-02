#!/usr/bin/env python3
"""Run the packaged CPU example: software fixtures and frozen-summary replay."""
from pathlib import Path
import argparse,json,subprocess,sys,time
ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data-root',type=Path,required=True)
parser.add_argument('--outdir',type=Path,required=True)
args=parser.parse_args();data=args.data_root.resolve();out=args.outdir.resolve()
assert not out.exists(), 'Choose a new output directory'
out.mkdir(parents=True)
commands=[('public_tests',[sys.executable,'-m','unittest','discover','-s','tests','-v']),
 ('summary_replay',[sys.executable,'tools/verify_summary_derivations.py','--figshare-root',str(data),'--report',str(out/'summary_replay.json')]),
 ('manuscript_results',[sys.executable,'tools/verify_manuscript_results.py','--figshare-root',str(data),'--manuscript-supplement',str(data/'manuscript_reference/supplement.tex'),'--report',str(out/'manuscript_results.json')])]
checks=[]
for label,cmd in commands:
 start=time.perf_counter()
 with (out/(label+'.log')).open('w') as log:
  result=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
 checks.append({'check':label,'exit_code':result.returncode,'seconds':time.perf_counter()-start})
 if result.returncode:raise SystemExit((out/(label+'.log')).read_text())
(out/'demo_report.json').write_text(json.dumps({'status':'PASS','scope':'CPU fixtures and frozen-output aggregation; no encoder or raw-array experiments','checks':checks},indent=2))
print(json.dumps({'status':'PASS','checks':checks},indent=2))
