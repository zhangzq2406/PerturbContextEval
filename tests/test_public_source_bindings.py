"""Native/public source authentication remains strict across path-only adapters."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('source_bindings', ROOT/'src/fine/code/public_source_bindings.py')
bindings = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bindings)
manifest = json.loads((ROOT/'provenance/public_source_bindings.json').read_text())


def row(kind):
    return next(value for value in manifest['files'] if value['kind'] == kind)


class PublicSourceBindings(unittest.TestCase):
    def test_exact_native_helper_snapshot_is_authenticated(self):
        entry = row('helper')
        result = bindings.verify_bound_file(ROOT/entry['native_snapshot'], entry['native_sha256'])
        self.assertEqual(result['source_binding'], 'EXACT_NATIVE_BYTES')
        self.assertEqual(result['sha256'], entry['native_sha256'])

    def test_known_public_helper_reports_its_own_bytes(self):
        entry = row('helper')
        result = bindings.verify_bound_file(ROOT/entry['public_path'], entry['native_sha256'])
        self.assertEqual(result['source_binding'], 'PINNED_PUBLIC_ADAPTER')
        self.assertEqual(result['sha256'], entry['public_sha256'])
        self.assertNotEqual(result['sha256'], result['native_source_sha256'])

    def test_unknown_native_helper_hash_is_rejected(self):
        entry = row('helper')
        with self.assertRaisesRegex(ValueError, 'Unknown native'):
            bindings.verify_bound_file(ROOT/entry['public_path'], 'f'*64)

    def test_any_changed_helper_code_is_rejected(self):
        entry = row('helper')
        with tempfile.TemporaryDirectory() as folder:
            changed = Path(folder)/Path(entry['public_path']).name
            code = (ROOT/entry['public_path']).read_text()
            changed_code = code.replace('1e-12', '1e-3', 1)
            self.assertNotEqual(changed_code, code)
            changed.write_text(changed_code)
            with self.assertRaisesRegex(ValueError, 'Unknown public helper bytes'):
                bindings.verify_bound_file(changed, entry['native_sha256'])

    def test_declared_resolved_config_paths_are_accepted(self):
        entry = row('config')
        config = json.loads((ROOT/entry['public_path']).read_text())
        for pointer in entry['token_path_fields']:
            value = bindings._get(config, pointer)
            value = value.replace('${PCA_DEEP_ROOT}', '/study/deep').replace('${PCA_DATA_ROOT}', '/study')
            bindings._set(config, pointer, value)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/Path(entry['public_path']).name
            path.write_text(json.dumps(config))
            result = bindings.verify_bound_file(path, entry['native_sha256'])
            self.assertEqual(result['source_binding'], 'PUBLIC_CONFIG_PATHS_RESOLVED')
            self.assertEqual(result['sha256'], bindings.digest(path))

    def test_numeric_config_change_is_rejected(self):
        entry = row('config')
        config = json.loads((ROOT/entry['public_path']).read_text())
        config['batch_size'] += 1
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/Path(entry['public_path']).name
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'Non-path config'):
                bindings.verify_bound_file(path, entry['native_sha256'])

    def _assert_type_substitution_rejected(self, public_name, field, replacement):
        entry = next(value for value in manifest['files']
                     if value['kind'] == 'config'
                     and Path(value['public_path']).name == public_name)
        config = json.loads((ROOT/entry['public_path']).read_text())
        self.assertIsNot(type(config[field]), type(replacement))
        config[field] = replacement
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/public_name
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'Non-path config'):
                bindings.verify_bound_file(path, entry['native_sha256'])

    def test_primary_integer_max_length_to_float_is_rejected(self):
        self._assert_type_substitution_rejected('encoding.json', 'max_length', 512.0)

    def test_primary_boolean_normalization_to_integer_is_rejected(self):
        self._assert_type_substitution_rejected('encoding.json', 'l2_normalize', 1)

    def test_additional_integer_max_length_to_float_is_rejected(self):
        self._assert_type_substitution_rejected('encoding_additional_four.json', 'max_length', 512.0)

    def test_additional_boolean_normalization_to_integer_is_rejected(self):
        self._assert_type_substitution_rejected('encoding_additional_four.json', 'l2_normalize', 1)

    def test_unlisted_path_suffix_change_is_rejected(self):
        entry = row('config')
        config = json.loads((ROOT/entry['public_path']).read_text())
        pointer = entry['token_path_fields'][0]
        bindings._set(config, pointer, '/study/wrong_dataset')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/Path(entry['public_path']).name
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'Undeclared path'):
                bindings.verify_bound_file(path, entry['native_sha256'])


if __name__ == '__main__':
    unittest.main()
