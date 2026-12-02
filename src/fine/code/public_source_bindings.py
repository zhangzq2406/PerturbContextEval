"""Authenticate public path/import adapters without relabelling historical hashes.

Frozen array/output hashes remain exact. This helper applies only to the listed
lightweight source/config files. Returned SHA256 always identifies actual bytes.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT/'provenance/public_source_bindings.json'
MANIFEST_SHA256 = '664e675f0f708ab71b4cd47c91d0538b440371618e70c301fd3d57955fb90942'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _bindings():
    if digest(MANIFEST) != MANIFEST_SHA256:
        raise ValueError('Public-source binding manifest changed')
    return json.loads(MANIFEST.read_text())['files']


def _get(value, pointer):
    for key in pointer:
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def _set(value, pointer, replacement):
    for key in pointer[:-1]:
        value = value[int(key)] if isinstance(value, list) else value[key]
    key = int(pointer[-1]) if isinstance(value, list) else pointer[-1]
    value[key] = replacement


def _path_matches(template, actual, variables):
    if not isinstance(actual, str):
        return False
    if actual == template:
        return True
    parts = re.split(r'(\$\{[A-Z_][A-Z_0-9]*\})', template)
    names, pattern = [], ''
    for part in parts:
        if re.fullmatch(r'\$\{[A-Z_][A-Z_0-9]*\}', part):
            name = part[2:-1]
            if name in names:
                pattern += f'(?P={name})'
            else:
                pattern += f'(?P<{name}>.+?)'
                names.append(name)
        else:
            pattern += re.escape(part)
    match = re.fullmatch(pattern, actual)
    if not match or not names:
        return False
    for name in names:
        root = match[name]
        if not Path(root).is_absolute() or (name in variables and variables[name] != root):
            return False
        variables[name] = root
    return True


def _same_json_value(first, second):
    """Compare parsed JSON recursively without Python's numeric type coercion."""
    if type(first) is not type(second):
        return False
    if isinstance(first, dict):
        return (first.keys() == second.keys()
                and all(_same_json_value(first[key], second[key]) for key in first))
    if isinstance(first, list):
        return (len(first) == len(second)
                and all(_same_json_value(a, b) for a, b in zip(first, second)))
    return first == second


def verify_bound_file(path, native_sha256):
    """Verify native bytes or one declared, independently pinned public adapter.

    Config resolution may expand only declared path-token values; every other
    JSON value, key, numeric parameter and identity must match the public file.
    Original cache audit hashes continue to refer to native sources.
    """
    path = Path(path)
    if not path.is_file():
        raise ValueError('Missing bound source/config: '+str(path))
    actual = digest(path)
    matches = [r for r in _bindings() if r['native_sha256'] == native_sha256
               and path.name in {Path(r['public_path']).name, r['native_name']}]
    if not matches:
        raise ValueError('Unknown native source/config hash: '+str(path))
    row = matches[0]
    reference = ROOT/row['public_path']
    if digest(reference) != row['public_sha256']:
        raise ValueError('Pinned public source/config changed: '+str(reference))
    if 'native_snapshot' in row and digest(ROOT/row['native_snapshot']) != native_sha256:
        raise ValueError('Native source snapshot changed')
    kind = 'EXACT_NATIVE_BYTES'
    if actual != native_sha256:
        kind = 'PINNED_PUBLIC_ADAPTER'
        if actual != row['public_sha256']:
            if row['kind'] != 'config':
                raise ValueError('Unknown public helper bytes: '+str(path))
            expected, candidate = json.loads(reference.read_text()), json.loads(path.read_text())
            variables = {}
            try:
                for pointer in row['token_path_fields']:
                    template, value = _get(expected, pointer), _get(candidate, pointer)
                    if not _path_matches(template, value, variables):
                        raise ValueError('Undeclared path change')
                    _set(candidate, pointer, template)
            except (KeyError, IndexError, TypeError) as exc:
                raise ValueError('Public config shape changed') from exc
            if not _same_json_value(candidate, expected):
                raise ValueError('Non-path config parameter/identity changed')
            kind = 'PUBLIC_CONFIG_PATHS_RESOLVED'
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': actual,
            'native_source_sha256': native_sha256,
            'public_reference_sha256': row['public_sha256'], 'source_binding': kind}
