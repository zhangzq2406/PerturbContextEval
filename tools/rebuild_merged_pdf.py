#!/usr/bin/env python3
"""Combine the manuscript and supplement while preserving internal links."""
from pathlib import Path
import fitz


def merge(project: Path):
    inputs = [fitz.open(project / 'main/main.pdf'),
              fitz.open(project / 'supplement/supplement.pdf')]
    merged = fitz.open()
    offset = 0
    original_links = 0
    for source in inputs:
        names = source.resolve_names()
        merged.insert_pdf(source, links=True)
        for page_index, page in enumerate(source):
            links = page.get_links()
            original_links += len(links)
            for link in links:
                # insert_pdf preserves URI and explicit GoTo links. Named
                # destinations must be resolved separately to avoid collisions
                # between the two documents' identically named anchors.
                if link['kind'] != fitz.LINK_NAMED:
                    continue
                target = names[link['nameddest']]
                target_page = target['page']
                assert 0 <= target_page < len(source)
                point = fitz.Point(target['to']) * source[target_page].transformation_matrix
                merged[offset + page_index].insert_link({
                    'kind': fitz.LINK_GOTO,
                    'from': link['from'],
                    'page': offset + target_page,
                    'to': point,
                    'zoom': target.get('zoom', 0),
                })
        offset += len(source)
    merged.set_toc([[1, '中文正文', 1], [1, '补充材料', len(inputs[0]) + 1]])
    merged.set_metadata({'title': 'PerturbContextAlign · 中文正文与补充材料'})
    output = project / 'PerturbContextAlign_CN_full.pdf'
    merged.save(output, garbage=4, deflate=True)
    final = fitz.open(output)
    assert len(final) == sum(len(d) for d in inputs)
    final_links = sum(len(p.get_links()) for p in final)
    assert final_links == original_links, (final_links, original_links)
    for page in final:
        for link in page.get_links():
            if link['kind'] == fitz.LINK_GOTO:
                assert 0 <= link['page'] < len(final)
    return {'pages': len(final), 'input_link_count': original_links,
            'output_link_count': final_links}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manuscript-root', type=Path, required=True,
                        help='Directory containing main/main.pdf and supplement/supplement.pdf')
    print(merge(parser.parse_args().manuscript_root.resolve()))
