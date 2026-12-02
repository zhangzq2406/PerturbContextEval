"""Regression checks for public path-token expansion and immutable helper pins."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('public_configure', ROOT/'tools/configure.py')
configure = importlib.util.module_from_spec(spec)
spec.loader.exec_module(configure)


class PublicConfigContracts(unittest.TestCase):
    def test_path_tokens_expand_in_dictionary_keys_and_values(self):
        original = {'immutable_helpers': {'${PCA_DEEP_ROOT}/code/helper.py': 'abc'},
                    'path': '${PCA_DEEP_ROOT}/data', 'nested': ['${PCA_DEEP_ROOT}/model']}
        actual = configure.expand(original, {'PCA_DEEP_ROOT': '/study'})
        self.assertEqual(actual['immutable_helpers'], {'/study/code/helper.py': 'abc'})
        self.assertEqual(actual['path'], '/study/data')
        self.assertEqual(actual['nested'], ['/study/model'])
        self.assertIn('${PCA_DEEP_ROOT}/code/helper.py', original['immutable_helpers'])

    def test_path_key_missing_variable_fails(self):
        with self.assertRaisesRegex(ValueError, 'Missing path variable'):
            configure.expand({'${ABSENT}/x': 'hash'}, {})

    def test_resolved_key_collision_fails(self):
        with self.assertRaisesRegex(ValueError, 'duplicate key'):
            configure.expand({'${DIR}/x': 1, '/study/x': 2}, {'DIR': '/study'})

    def test_sha256_values_in_public_json_are_well_formed(self):
        invalid = []
        def visit(value, location):
            if isinstance(value, dict):
                for key, item in value.items():
                    if (key == 'sha256' or key.endswith('_sha256')) and isinstance(item, str) and item:
                        if not re.fullmatch('[0-9a-f]{64}', item): invalid.append((location, key, item))
                    visit(item, location+'.'+key)
            elif isinstance(value, list):
                for index, item in enumerate(value): visit(item, location+f'[{index}]')
        for path in ROOT.rglob('*.json'):
            visit(json.loads(path.read_text()), str(path.relative_to(ROOT)))
        self.assertEqual(invalid, [])

    def test_runtime_helper_pins_match_shipped_bytes(self):
        decoder = hashlib.sha256((ROOT/'src/fine/code/landmark_decoder.py').read_bytes()).hexdigest()
        scorer = hashlib.sha256((ROOT/'src/fine/code/prediction_metrics.py').read_bytes()).hexdigest()
        for name in ['kaggle_prediction.json', 'anonymous_e01_e02.json']:
            config = json.loads((ROOT/'src/fine/configs'/name).read_text())
            for path, pinned in config.get('immutable_helpers', config.get('source_locked_hashes', {})).items():
                if path.endswith('/landmark_decoder.py'): self.assertEqual(pinned, decoder)
                if path.endswith('/prediction_metrics.py'): self.assertEqual(pinned, scorer)
        for rel in ['src/fine/experiments/matched_prediction/config.json',
                    'provenance/matched_prediction/frozen_config_public.json']:
            self.assertEqual(json.loads((ROOT/rel).read_text())['decoder_sha256'], decoder)

    def test_runtime_review_binding_exists(self):
        fine = ROOT/'src/fine'
        config = json.loads((fine/'experiments/matched_prediction/config.json').read_text())
        actual = hashlib.sha256((fine/config['review_path']).read_bytes()).hexdigest()
        self.assertEqual(actual, config['review_sha256'])


if __name__ == '__main__':
    unittest.main()
