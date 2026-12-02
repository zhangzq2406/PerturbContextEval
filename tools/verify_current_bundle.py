#!/usr/bin/env python3
"""Verify current package integrity, figure/source maps and companion documents."""
from __future__ import annotations
import argparse,csv,hashlib,json
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def verify_manifest(root):
    with (root/'FILE_MANIFEST.tsv').open() as f:rows=list(csv.DictReader(f,delimiter='\t'))
    assert len({r['path'] for r in rows})==len(rows),'Duplicate manifest entry'
    for r in rows:
        p=root/r['path'];assert p.is_file() and p.stat().st_size==int(r['size_bytes']) and sha(p)==r['sha256'],str(p)
    sums=(root/'SHA256SUMS.txt').read_text().splitlines()
    assert len(sums)==len(rows)+1
    for line in sums:
        h,rel=line.split('  ',1);assert sha(root/rel)==h,rel
    return len(rows)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figshare-root',type=Path,required=True)
    args=parser.parse_args();github=Path(__file__).resolve().parents[1];figshare=args.figshare_root.resolve()
    a=verify_manifest(github);b=verify_manifest(figshare)
    names=['Figure_1','Figure_2']+[f'Figure_S{i}' for i in range(1,6)]
    assert {p.stem for p in (figshare/'figures').glob('*.pdf')}==set(names)
    for name in names:
        assert sha(github/'figure_assets/frozen'/f'{name}.pdf')==sha(figshare/'figures'/f'{name}.pdf'),name
        for suffix in ['.png','.svg']:assert (figshare/'figures'/(name+suffix)).is_file()
    with (github/'manifests/FIGURE_SOURCE_MAP.tsv').open() as f:rows=list(csv.DictReader(f,delimiter='\t'))
    assert len(rows)==30 and sum(r['status']=='SCHEMATIC' for r in rows)==1
    expected={'Figure_1'}
    for r in rows:
        panel=r['panel'];stem='Figure_'+panel[3:]
        expected.add(stem)
        for key,root in [('source_tables_in_Figshare',figshare),('analysis_paths_in_GitHub',github)]:
            for rel in r[key].split(';'):
                if rel.strip() and rel.strip().lower()!='none':assert (root/rel.strip()).exists(),rel
    panels={p.parent.name for p in (figshare/'panels').glob('*/*.pdf')}
    assert panels==expected,(panels^expected)
    for stem in expected:
        for suffix in ['.pdf','.png','.svg']:assert (figshare/'panels'/stem/(stem+suffix)).is_file()
    assert sha(github/'manifests/FIGURE_SOURCE_MAP.tsv')==sha(figshare/'manifests/FIGURE_SOURCE_MAP.tsv')
    for language in ['CN','EN']:
        for part in ['main','supplement']:
            assert (figshare/'manuscript'/f'PerturbContextAlign_{part}_{language}.pdf').is_file()
        assert (figshare/'manuscript'/f'PerturbContextAlign_{language}_full.pdf').is_file()
    print(json.dumps({'status':'PASS_CURRENT_BUNDLE','github_file_count':a,'figshare_file_count':b,'full_figures':7,'lettered_panels':29,'whole_schematic':1,'display_units':30,'source_map_rows':30,'validation_scope':'Checksums, map targets, artwork identity and manuscript presence; numerical and implementation audits are reported separately.'},indent=2))
if __name__=='__main__':main()
