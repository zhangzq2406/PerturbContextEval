"""Normalize existing panel letters without redrawing scientific content.

The bundle uses Python PDF composition.  Only isolated, known panel-letter
text objects are removed; scientific image streams, paths, clipping geometry,
and all other text objects are retained.  Existing white masks are not added to
or enlarged.  Original archive PDFs are read only for SHA256 verification.

Run with the same LaTeX figure scales as the current bilingual editions.  The
inserted DejaVu Sans Bold font is embedded and measures 10 PDF points in those
compiled manuscripts.  Re-running this script replaces its own labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from shutil import copy2

import pymupdf as fitz


ROOT = Path(__file__).resolve().parents[1]
FONT_FILE = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')
FONT_NAME = 'PCAPanelBold'
BT_BLOCK = re.compile(rb'\bBT\b.*?\bET\b', re.DOTALL)
SINGLE_HEX = re.compile(
    rb'(?:<([0-9A-Fa-f]+)>\s*Tj|\[\s*<([0-9A-Fa-f]+)>\s*\]\s*TJ)'
)

# The scales are measured from the existing compiled English and Chinese PDFs.
# Their current LaTeX inclusion dimensions are identical in both languages.
# Coordinates below are top-left anchors of the label text boxes in source PDF
# points.  Columns and rows share anchors; no scientific panel is repositioned.
FIGURES = {
    'Figure_2': {
        'part': 'main', 'scale': 0.9429000020,
        'anchors': [('a', 9, 4), ('b', 9, 181),
                    ('c', 9, 338), ('d', 283, 338)],
    },
    'Figure_S1': {
        'part': 'supplement', 'scale': 0.9659100175,
        'anchors': [('a', 7, 3), ('b', 266, 3), ('c', 396, 3),
                    ('d', 7, 191), ('e', 7, 376)],
    },
    'Figure_S2': {
        'part': 'supplement', 'scale': 1.0128599803,
        'anchors': [('a', 7.4, 2.6), ('b', 228.5, 2.6), ('c', 381.6, 2.6),
                    ('d', 7.4, 166.98), ('e', 7.4, 393.83), ('f', 268.2, 393.83)],
    },
    'Figure_S3': {
        'part': 'supplement', 'scale': 0.8412600160,
        'anchors': [('a', 6, 4), ('b', 6, 206),
                    ('c', 6, 491), ('d', 317, 491)],
    },
    'Figure_S4': {
        'part': 'supplement', 'scale': 1.0207699669,
        'anchors': [('a', 7.45, 2.66), ('b', 7.45, 167.03),
                    ('c', 7.45, 311.73), ('d', 251, 311.73)],
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive_hashes() -> dict[str, str]:
    return {p.name: sha256(p) for p in sorted((ROOT / 'original_figure_archive').glob('*.pdf'))}


def image_hashes(document: fitz.Document) -> list[str]:
    return sorted(hashlib.sha256(document.xref_stream(x)).hexdigest()
                  for x in range(1, document.xref_length())
                  if document.xref_get_key(x, 'Subtype')[1] == '/Image')


def letter_block(block: bytes) -> bool:
    """Recognize only the known standalone source/composite label syntax."""
    if len(block) > 260:
        return False
    shows = SINGLE_HEX.findall(block)
    if len(shows) != 1:
        return False
    encoded = next(s for s in shows[0] if s).upper()
    original_arial = (
        re.search(rb'/FT\d+\s+360\s+Tf', block)
        and re.search(rb'0\.05\s+0\s+0\s+-0\.05\s+', block)
        and encoded in {b'0044', b'0045', b'0046', b'0047', b'0048', b'0049', b'004A'}
    )
    original_composite = (
        re.search(rb'/(?:hebo|helv)\s+(?:16|17)(?:\.0+)?\s+Tf', block)
        and encoded in {b'61', b'62', b'63', b'64', b'65', b'66', b'67'}
    )
    own_previous_label = re.search(rb'/PCAPanelBold\s+[0-9.]+\s+Tf', block)
    return bool(original_arial or original_composite or own_previous_label)


def remove_letters(document: fitz.Document) -> list[dict]:
    removed = []
    for xref in range(1, document.xref_length()):
        if not document.xref_is_stream(xref):
            continue
        if document.xref_get_key(xref, 'Subtype')[1] == '/Image':
            continue
        source = document.xref_stream(xref)

        def replace(match):
            block = match.group()
            if not letter_block(block):
                return block
            removed.append({'xref': xref, 'text_object': block.decode('latin1')})
            return b''

        revised = BT_BLOCK.sub(replace, source)
        if revised != source:
            document.update_stream(xref, revised)
    return removed


def normalize(stem: str, spec: dict, qa_dir: Path, final_pt: float) -> dict:
    path = ROOT / 'English' / spec['part'] / 'figures' / f'{stem}.pdf'
    before_hash = sha256(path)
    doc = fitz.open(path)
    assert doc.page_count == 1, (stem, doc.page_count)
    original_images = image_hashes(doc)
    removed = remove_letters(doc)
    assert removed, f'No known old letters found: {stem}'
    # Source CID label maps are explicitly encoded by the source producer:
    # 0044 -> 0061 (a) through 004A -> 0067 (g).  Their standalone operators
    # above are deleted rather than covered with rectangles or redacted.
    page = doc[0]
    font = fitz.Font(fontfile=str(FONT_FILE))
    page.insert_font(fontname=FONT_NAME, fontfile=str(FONT_FILE))
    source_pt = final_pt / spec['scale']
    for letter, x, y in spec['anchors']:
        page.insert_text((x, y + font.ascender * source_pt), letter,
                         fontname=FONT_NAME, fontsize=source_pt,
                         color=(0, 0, 0), overlay=True)
    assert image_hashes(doc) == original_images, f'Image stream change: {stem}'
    temp = path.with_suffix('.labels.tmp.pdf')
    doc.save(temp, garbage=4, deflate=True)
    doc.close()
    check = fitz.open(temp)
    spans = [s for b in check[0].get_text('dict')['blocks']
             for line in b.get('lines', []) for s in line.get('spans', [])]
    letters = [s for s in spans if s['font'] == 'DejaVuSans-Bold'
               and s['text'] in set('abcdefg')]
    assert [s['text'] for s in letters] == [a[0] for a in spec['anchors']]
    assert all(abs(s['size'] * spec['scale'] - final_pt) < 0.001 for s in letters)
    assert image_hashes(check) == original_images
    check[0].get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False).save(qa_dir / f'{stem}.png')
    check.close()
    temp.replace(path)
    chinese = ROOT / 'Chinese' / spec['part'] / 'figures' / path.name
    copy2(path, chinese)
    assert sha256(path) == sha256(chinese)
    record = {
        'figure': stem, 'input_sha256': before_hash, 'output_sha256': sha256(path),
        'final_font_pt': final_pt, 'latex_scale': spec['scale'],
        'source_font_pt': source_pt, 'embedded_font': 'DejaVuSans-Bold',
        'anchors_source_pt': spec['anchors'],
        'removed_text_objects': removed,
        'image_stream_sha256_unchanged': original_images,
        'labels': [{k: s[k] for k in ('text', 'font', 'size', 'bbox')} for s in letters],
    }
    (qa_dir / f'{stem}.labels.json').write_text(json.dumps(record, indent=2) + '\n')
    print(f'{stem}: {len(removed)} isolated old text objects removed; '
          f'{len(letters)} embedded labels, final {final_pt:g} pt')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qa-dir', type=Path, required=True)
    parser.add_argument('--final-pt', type=float, default=10.0)
    args = parser.parse_args()
    args.qa_dir.mkdir(parents=True, exist_ok=True)
    archives_before = archive_hashes()
    records = [normalize(stem, spec, args.qa_dir, args.final_pt)
               for stem, spec in FIGURES.items()]
    assert archive_hashes() == archives_before, 'Original archive changed'
    manifest = {'archive_sha256_unchanged': archives_before, 'figures': records}
    (args.qa_dir / 'panel_label_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    # Retain the approved axis colors in the current Chinese edition.
    from blacken_s4_axes import blacken_s4_axes
    blacken_s4_axes()


if __name__ == '__main__':
    main()
