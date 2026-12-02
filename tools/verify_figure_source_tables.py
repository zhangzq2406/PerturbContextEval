#!/usr/bin/env python3
"""Check the compact 43-table figure-source deposit using the standard library.

This checks release integrity, paths and current figure-source coverage. It
does not recompute a scientific result or run the historical full-data demo.
"""
from pathlib import Path, PurePosixPath
import argparse
import csv
import hashlib
import json
import re
import sys

EXPECTED_TABLES = 43
EXPECTED_PANELS = {'Fig1'} | {
    f'{figure}{letter}'
    for figure, letters in [('Fig2', 'abcde'), ('FigS1', 'abcde'),
                           ('FigS2', 'abcdef'), ('FigS3', 'abcd'),
                           ('FigS4', 'abc'), ('FigS5', 'abcdef')]
    for letter in letters
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def rows(path, required_fields):
    with path.open(encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        require(reader.fieldnames is not None and
                set(required_fields).issubset(reader.fieldnames),
                f'{path.name}: required fields are {required_fields}')
        return list(reader)


def safe_path(root, relative, allow_directory=False):
    path = PurePosixPath(relative)
    require(not path.is_absolute() and '..' not in path.parts and
            str(path) == relative and bool(path.parts),
            f'Unsafe or noncanonical relative path: {relative!r}')
    target = root.joinpath(*path.parts)
    require(target.resolve().is_relative_to(root.resolve()),
            f'Path escapes release root: {relative}')
    require(target.is_file() or (allow_directory and target.is_dir()),
            f'Missing {"producer path" if allow_directory else "file"}: {relative}')
    return target


def verify(data_root):
    root = data_root.resolve()
    code_root = Path(__file__).resolve().parents[1]
    catalog_path = root / 'manifests/TABLE_CATALOG.tsv'
    map_path = root / 'manifests/FIGURE_SOURCE_MAP.tsv'
    catalog = rows(catalog_path, ['path', 'size_bytes', 'sha256'])
    mapping = rows(map_path, ['panel', 'source_tables_in_Figshare',
                              'analysis_paths_in_GitHub'])
    require(len(catalog) == EXPECTED_TABLES,
            f'Expected {EXPECTED_TABLES} catalog rows; found {len(catalog)}')
    catalog_paths = [entry['path'] for entry in catalog]
    require(len(set(catalog_paths)) == EXPECTED_TABLES,
            'Catalog paths must be unique')
    require(len(mapping) == len(EXPECTED_PANELS) and
            {entry['panel'] for entry in mapping} == EXPECTED_PANELS,
            'Source map must contain the current 30 unique display units')
    require(sha(map_path) == sha(code_root / 'manifests/FIGURE_SOURCE_MAP.tsv'),
            'Data and code figure-source maps differ')

    source_paths = set()
    producer_paths = set()
    for entry in mapping:
        field = entry['source_tables_in_Figshare'].strip()
        if field != 'none':
            for name in field.split(';'):
                name = name.strip()
                require(name.startswith('source_data/'),
                        f'{entry["panel"]}: source is outside source_data/')
                safe_path(root, name)
                source_paths.add(name)
        for name in entry['analysis_paths_in_GitHub'].split(';'):
            name = name.strip()
            # A source-map producer may name a file or a code collection.
            safe_path(code_root, name, allow_directory=True)
            producer_paths.add(name)
    require(source_paths == set(catalog_paths),
            'Catalog must equal the unique current figure-source paths')
    actual_sources = {
        path.relative_to(root).as_posix()
        for path in (root / 'source_data').rglob('*') if path.is_file()
    }
    require(actual_sources == source_paths,
            'source_data/ must contain exactly the 43 cataloged figure-source files')

    total_bytes = 0
    for entry in catalog:
        path = safe_path(root, entry['path'])
        require(re.fullmatch(r'[0-9a-f]{64}', entry['sha256']) is not None,
                f'Invalid SHA256: {entry["path"]}')
        size = int(entry['size_bytes'])
        require(size >= 0 and path.stat().st_size == size,
                f'Size differs: {entry["path"]}')
        require(sha(path) == entry['sha256'], f'SHA256 differs: {entry["path"]}')
        total_bytes += size
    return {'status': 'PASS', 'release': '2026.11.28-v11-compact',
            'scope': 'File integrity and current figure-source coverage only',
            'source_files': len(catalog), 'source_bytes': total_bytes,
            'display_units': len(mapping), 'lettered_panels': 29,
            'analysis_paths_existing': len(producer_paths),
            'data_code_source_maps_identical': True,
            'all_catalog_hashes_and_sizes_match': True,
            'full_214_identity_demo_run': False,
            'summary_replay_run': False, 'scientific_result_recomputed': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--json-out', type=Path)
    args = parser.parse_args()
    try:
        report = verify(args.data_root)
    except (OSError, ValueError, KeyError) as error:
        report = {'status': 'FAIL', 'error': str(error),
                  'scope': 'Compact figure-source release integrity'}
    output = json.dumps(report, indent=2) + '\n'
    print(output, end='')
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(output)
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
