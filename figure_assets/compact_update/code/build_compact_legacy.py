#!/usr/bin/env python3
"""Rebuild the five revised figure pages from the self-contained frozen assets."""
from pathlib import Path
import argparse
import json
import shutil
import subprocess
import sys

def main():
    assets=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root',type=Path,default=assets/'sources')
    parser.add_argument('--output-root',type=Path,default=assets)
    parser.add_argument('--manuscript-root',type=Path,default=assets.parent)
    args=parser.parse_args()
    subprocess.run([sys.executable,str(assets/'code'/'draw_compact_insight.py'),'--results-root',str(args.results_root),'--output-root',str(args.output_root)],check=True)
    subprocess.run([sys.executable,str(assets/'code'/'assemble_legacy.py'),'--input-root',str(assets/'input'),'--output-root',str(args.output_root)],check=True)
    for figure,branch in [('Figure_2','main'),('Figure_S3','supplement'),('Figure_S4','supplement'),('Figure_S5','supplement'),('Figure_S6','supplement')]:
        dest=args.manuscript_root/branch/'figures'; dest.mkdir(parents=True,exist_ok=True)
        shutil.copy2(args.output_root/'figures'/f'{figure}.pdf',dest/f'{figure}.pdf')
    print(json.dumps({'status':'PASS','revised_figure_pages':5,'preserved_pages':'Figure1/S1/S2 are not read or modified','output_root':str(args.output_root.resolve())},ensure_ascii=False))

if __name__=='__main__': main()
