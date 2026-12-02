"""Set S4c/d axis spines, tick marks and tick labels to pure black.

Python PDF stream editing only: the two existing vector plot forms retain
their scientific marks, geometry, text, fonts, and all source image streams.
The default target is the current Chinese edition.
"""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import re
import pymupdf as fitz

ROOT = Path(__file__).resolve().parents[1]
TICK = (0x43 / 255, 0x51 / 255, 0x54 / 255)
SPINE = (0x9B / 255, 0xA8 / 255, 0xA6 / 255)
COLOR = re.compile(rb'(?<![\w.])([-+]?[\d.]+)\s+([-+]?[\d.]+)\s+([-+]?[\d.]+)\s+(rg|RG)\b')

def image_hashes(doc):
    return sorted(hashlib.sha256(doc.xref_stream(x)).hexdigest()
                  for x in range(1, doc.xref_length())
                  if doc.xref_get_key(x, 'Subtype')[1] == '/Image')

def spans(page):
    return [s for b in page.get_text('dict')['blocks']
            for l in b.get('lines', []) for s in l.get('spans', [])]

def geometry(page):
    return [(d['items'], d['rect'], d['width'], d['type'], d['dashes'],
             d['lineCap'], d['lineJoin']) for d in page.get_drawings()]

def blacken_s4_axes(path=None, qa_dir=None):
    path = Path(path) if path else ROOT / 'Chinese/supplement/figures/Figure_S4.pdf'
    qa_dir = Path(qa_dir) if qa_dir else ROOT / 'figure_sources/qa/S4_black_axes'
    qa_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(path)
    assert len(doc) == 1 and abs(doc[0].rect.width - 511) < .01
    old_images, old_text, old_geometry = image_hashes(doc), spans(doc[0]), geometry(doc[0])
    spine_shapes = [(d['rect'],d['items']) for d in doc[0].get_drawings()
                    if d['rect'].y0 > 310 and d['color'] is not None
                    and all(abs(a-b) < 1e-6 for a,b in zip(d['color'],SPINE))]
    if not spine_shapes:
        # Permit an idempotent rerun of this fixed source figure.
        positions = [(97.4,325.98,97.4,420.41),(97.4,420.41,242.6,420.41),
                     (294.18,346.56,294.18,403.68),(294.18,403.68,502.46,403.68)]
        spine_shapes = [(d['rect'],d['items']) for d in doc[0].get_drawings()
                        if d['color'] == (0,0,0) and len(d['items']) == 1
                        and any(all(abs(a-b) < .01 for a,b in zip(d['rect'],rect))
                                for rect in positions)]
    assert len(spine_shapes) == 4
    regions = {
        'a_b': fitz.Rect(0, 0, 511, 310),
        'c_plot_interior': fitz.Rect(100, 329, 240, 418),
        'd_plot_interior': fitz.Rect(297, 349, 500, 401),
    }
    old_pixels = {name: doc[0].get_pixmap(matrix=fitz.Matrix(3, 3), clip=rect,
                                         alpha=False).samples
                  for name, rect in regions.items()}
    forms = sorted({x[0] for x in doc.get_page_xobjects(0) if x[1] == 'fullpage'})
    assert len(forms) == 2, 'Expected the existing S4c and S4d vector overlay forms'
    counts = Counter()
    for xref in forms:
        source = doc.xref_stream(xref)
        def replace(match):
            values = tuple(float(match.group(i)) for i in range(1, 4))
            if any(all(abs(a-b) < 1e-8 for a,b in zip(values,target))
                   for target in (TICK,SPINE)):
                counts['tick' if abs(values[0]-TICK[0]) < 1e-8 else 'spine'] += 1
                return b'0 0 0 ' + match.group(4)
            return match.group(0)
        edited = COLOR.sub(replace, source)
        if edited != source:
            doc.update_stream(xref, edited)
    assert image_hashes(doc) == old_images
    assert geometry(doc[0]) == old_geometry
    new_text = spans(doc[0])
    assert len(old_text) == len(new_text)
    for old,new in zip(old_text,new_text):
        for key in ('text','bbox','size','font','origin'):
            assert old[key] == new[key], (key,old,new)
        if old['bbox'][1] > 310:
            assert new['color'] == 0, (new['text'],hex(new['color']))
        else:
            assert old['color'] == new['color']
    pixel_changes = {}
    for name,rect in regions.items():
        new = doc[0].get_pixmap(matrix=fitz.Matrix(3,3),clip=rect,alpha=False).samples
        pixel_changes[name] = sum(a != b for a,b in zip(old_pixels[name],new))
        assert len(old_pixels[name]) == len(new) and pixel_changes[name] == 0, name
    spines = [d for d in doc[0].get_drawings()
              if (d['rect'],d['items']) in spine_shapes]
    assert len(spines) == 4 and all(d['color'] == (0,0,0) for d in spines)
    temp = path.with_suffix('.black-axes.tmp.pdf')
    doc.save(temp,garbage=4,deflate=True)
    doc.close()
    with fitz.open(temp) as check:
        check[0].get_pixmap(dpi=150).save(qa_dir/'Figure_S4_black_axes.png')
        assert image_hashes(check) == old_images
    temp.replace(path)
    report = {
        'target':str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name,
        'edited_forms':forms,
        'changed_color_operators':dict(counts), 'axis_text_rgb':[0,0,0],
        'axis_spine_rgb':[0,0,0], 'verified_spines':4,
        'all_text_and_path_geometry_unchanged':True,
        'all_image_stream_hashes_unchanged':True,
        'pixel_channel_changes_in_protected_regions':pixel_changes,
        'data_colors_and_gridlines_preserved':True,
    }
    (qa_dir/'black_axes_integrity.json').write_text(json.dumps(report,indent=2)+'\n')
    print(path)
    return report

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdf',type=Path)
    parser.add_argument('--qa-dir',type=Path)
    args=parser.parse_args()
    blacken_s4_axes(args.pdf,args.qa_dir)
