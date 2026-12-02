"""Synthetic E08 adapter tests: no checkpoints, tokenizer, GPU or effects."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
import encode_knowledge_views as e


def make_texts(prompts):
    rows = []
    for i, prompt in enumerate(prompts):
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        rows.append(dict(text_row=str(i), text_id="text:"+digest, prompt_sha256=digest,
                         prompt_text=prompt, views="", variants=e.VARIANT))
    return pd.DataFrame(rows)


def fixture():
    texts = make_texts(["Drug A; cell line: A. Target: kinase α.", "Drug A; cell line: B. Target: kinase α.", "Target: kinase α."])
    mapping = []
    for atomic, complete in [("a", 0), ("b", 1)]:
        for view, row in zip(e.VIEWS, [complete, 2]):
            mapping.append(dict(atomic_id=atomic, source_entity_key="drug_a", view=view, variant=e.VARIANT,
                                text_id=texts.text_id.iloc[row], text_row=str(row)))
    mapping = pd.DataFrame(mapping)
    annotations = mapping.groupby("text_id").view.agg(lambda x: "|".join(sorted(set(x))))
    texts["views"] = texts.text_id.map(annotations)
    config = dict(configuration_status="FROZEN", views=list(e.VIEWS), variant=e.VARIANT,
                  metadata_independent_status="PASS_INDEPENDENT_KNOWLEDGE_INPUTS", expected_text_count=3,
                  expected_rowmap_count=4, **e.POLICY)
    return texts, mapping, config


class RegistryTests(unittest.TestCase):
    def test_final_bytes_and_many_atoms_shared_text_preserved(self):
        texts, mapping, cfg = fixture()
        first, second = e.validate_registry(texts, mapping, cfg)
        pd.testing.assert_frame_equal(first, texts)
        pd.testing.assert_frame_equal(second, mapping)
        self.assertEqual(second[second.view.eq("knowledge_only")].text_id.nunique(), 1)

    def test_whitespace_case_or_unicode_change_rejected_without_new_hash(self):
        for suffix in [" ", "α", "\n"]:
            texts, mapping, cfg = fixture(); texts.loc[0, "prompt_text"] += suffix
            with self.subTest(suffix=suffix), self.assertRaisesRegex(ValueError, "bytes/hash"):
                e.validate_registry(texts, mapping, cfg)

    def test_frozen_counts_enforced(self):
        texts, mapping, cfg = fixture(); cfg["expected_text_count"] = 4
        with self.assertRaisesRegex(ValueError, "counts"):
            e.validate_registry(texts, mapping, cfg)

    def test_duplicate_atom_view_and_missing_view_rejected(self):
        texts, mapping, cfg = fixture()
        changed = mapping.copy(); changed.loc[1] = changed.loc[0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            e.validate_registry(texts, changed, cfg)
        changed = mapping.iloc[:-1]; cfg["expected_rowmap_count"] = 3
        with self.assertRaisesRegex(ValueError, "incomplete"):
            e.validate_registry(texts, changed, cfg)

    def test_row_and_entity_identity_rejected(self):
        texts, mapping, cfg = fixture()
        changed = mapping.copy(); changed.loc[0, "text_row"] = "1"
        with self.assertRaisesRegex(ValueError, "text_row"):
            e.validate_registry(texts, changed, cfg)
        changed = mapping.copy(); changed.loc[0, "source_entity_key"] = "other"
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            e.validate_registry(texts, changed, cfg)

    def test_wrong_variant_and_unexpected_views(self):
        texts, mapping, cfg = fixture()
        for col, value in [("variant", "source_name"), ("view", "entity")]:
            changed = mapping.copy(); changed.loc[0, col] = value
            with self.subTest(col=col), self.assertRaises(ValueError):
                e.validate_registry(texts, changed, cfg)

    def test_no_implicit_sort_or_unreferenced_text(self):
        texts, mapping, cfg = fixture()
        with self.assertRaisesRegex(ValueError, "frozen file order"):
            e.validate_registry(texts.iloc[::-1], mapping, cfg)
        extra = make_texts(["unused"]); extra["text_row"] = "3"
        changed = pd.concat([texts, extra], ignore_index=True); cfg["expected_text_count"] = 4
        with self.assertRaisesRegex(ValueError, "unreferenced"):
            e.validate_registry(changed, mapping, cfg)

    def test_annotations_must_match_actual_views(self):
        texts, mapping, cfg = fixture(); texts.loc[0, "views"] = "knowledge_only"
        with self.assertRaisesRegex(ValueError, "annotation"):
            e.validate_registry(texts, mapping, cfg)


class GateTests(unittest.TestCase):
    def make_gate(self, directory):
        texts, mapping, cfg = fixture()
        root = Path(directory)/"metadata"; root.mkdir()
        e.write_tsv(root/"unique_texts.tsv", texts); e.write_tsv(root/"rowmap.tsv", mapping)
        files = [dict(path=p.name, bytes=p.stat().st_size, sha256=e.sha256(p)) for p in sorted(root.iterdir())]
        e.write_json(root/"output_manifest.json", dict(files=files))
        digest = e.sha256(root/"output_manifest.json")
        audit = Path(directory)/"independent.json"
        e.write_json(audit, dict(status="PASS_INDEPENDENT_KNOWLEDGE_INPUTS", producer_output_manifest_sha256=digest))
        cfg.update(metadata_root=str(root), metadata_output_manifest_sha256=digest,
                   metadata_independent_audit=str(audit), metadata_independent_audit_sha256=e.sha256(audit))
        return root, audit, cfg

    def test_independent_gate_binds_both_text_files(self):
        with tempfile.TemporaryDirectory() as temp:
            _, _, cfg = self.make_gate(temp)
            with patch.object(e, "authenticate_six_models", side_effect=AssertionError("no models")):
                texts, mapping, sources = e.verify_independent_inputs(cfg)
            self.assertEqual((len(texts), len(mapping), len(sources)), (3, 4, 4))

    def test_pass_status_alone_does_not_admit(self):
        with tempfile.TemporaryDirectory() as temp:
            _, audit, cfg = self.make_gate(temp)
            audit.write_text(json.dumps(dict(status="PASS_INDEPENDENT_KNOWLEDGE_INPUTS", producer_output_manifest_sha256="wrong")))
            cfg["metadata_independent_audit_sha256"] = e.sha256(audit)
            with self.assertRaisesRegex(ValueError, "not bound"):
                e.verify_independent_inputs(cfg)

    def test_wrong_status_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            _, audit, cfg = self.make_gate(temp)
            value = json.loads(audit.read_text()); value["status"] = "PASS"
            audit.write_text(json.dumps(value)); cfg["metadata_independent_audit_sha256"] = e.sha256(audit)
            with self.assertRaisesRegex(ValueError, "not PASS"):
                e.verify_independent_inputs(cfg)

    def test_tampered_text_hash_fails_before_read(self):
        with tempfile.TemporaryDirectory() as temp:
            root, _, cfg = self.make_gate(temp)
            with (root/"unique_texts.tsv").open("a") as f:
                f.write("tampered")
            with self.assertRaises(ValueError):
                e.verify_independent_inputs(cfg)

    def test_manifest_requires_text_and_rowmap(self):
        with tempfile.TemporaryDirectory() as temp:
            root, audit, cfg = self.make_gate(temp)
            manifest = root/"output_manifest.json"
            manifest.write_text(json.dumps(dict(files=[])))
            cfg["metadata_output_manifest_sha256"] = e.sha256(manifest)
            audit.write_text(json.dumps(dict(status="PASS_INDEPENDENT_KNOWLEDGE_INPUTS", producer_output_manifest_sha256=e.sha256(manifest))))
            cfg["metadata_independent_audit_sha256"] = e.sha256(audit)
            with self.assertRaisesRegex(ValueError, "manifest-bound"):
                e.verify_independent_inputs(cfg)

    def test_unsafe_path_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            root, audit, cfg = self.make_gate(temp)
            manifest = root/"output_manifest.json"
            manifest.write_text(json.dumps(dict(files=[dict(path="../escape.tsv", sha256="x")])) )
            cfg["metadata_output_manifest_sha256"] = e.sha256(manifest)
            audit.write_text(json.dumps(dict(status="PASS_INDEPENDENT_KNOWLEDGE_INPUTS", producer_output_manifest_sha256=e.sha256(manifest))))
            cfg["metadata_independent_audit_sha256"] = e.sha256(audit)
            with self.assertRaisesRegex(ValueError, "unsafe"):
                e.verify_independent_inputs(cfg)

    def test_template_and_missing_counts_are_not_production(self):
        template = json.loads((e.ROOT/"configs/knowledge_encoding.json").read_text())
        template["configuration_status"] = "TEMPLATE_NOT_RUNNABLE"
        with self.assertRaisesRegex(ValueError, "not runnable"):
            e.validate_config(template)
        _, _, cfg = fixture(); cfg["expected_text_count"] = None
        with self.assertRaisesRegex(ValueError, "positive frozen count"):
            e.validate_config(cfg)

    def test_frozen_policy_rejects_truncation_or_precision_change(self):
        for field, value in [("max_length", 1024), ("dtype", "float16"), ("batch_size", 32),
                             ("smoke_full_absolute_tolerance", .001), ("instruction_prompt", "query")]:
            _, _, cfg = fixture(); cfg[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "policy changed"):
                e.validate_config(cfg)


class CacheAndSmokeTests(unittest.TestCase):
    def cache(self, frame):
        return dict(texts=frame[["text_id", "prompt_sha256", "prompt_text"]], X=np.tile(np.array([[1., -0.]], dtype=np.float32), (len(frame), 1)), path="old.npz", sha256="fixed")

    def models(self):
        return [dict(model_key=k, model_id=k, revision="locked", pooling="mean", pooling_semantics=dict(effective_pooling="mean")) for k in ["m1", "m2"]]

    def test_exact_cache_zero_partial_and_all_hits(self):
        texts, _, _ = fixture()
        for old, expected in [(make_texts(["other"]), 0), (texts.iloc[:1], 1), (texts, 3)]:
            caches = {m["model_key"]: self.cache(old) for m in self.models()}
            lineage, hits = e.plan_exact_cache(texts, self.models(), caches)
            self.assertEqual(len(hits), expected)
            self.assertEqual(len(lineage), len(texts)*2)
            self.assertEqual(lineage.cache_hit.sum(), expected*2)

    def test_exact_id_collision_is_not_reused(self):
        texts, _, _ = fixture()
        changed = texts.copy(); changed.loc[0, "prompt_text"] += " "
        caches = {m["model_key"]: self.cache(changed) for m in self.models()}
        with self.assertRaisesRegex(ValueError, "collision"):
            e.plan_exact_cache(texts, self.models(), caches)

    def test_model_specific_hit_membership_rejected(self):
        texts, _, _ = fixture()
        with self.assertRaisesRegex(ValueError, "model-specific"):
            e.plan_exact_cache(texts, self.models(), {"m1": self.cache(texts), "m2": self.cache(texts.iloc[:1])})

    def test_cache_copy_preserves_signed_zero_bits(self):
        texts, _, _ = fixture(); cache = self.cache(texts.iloc[:1])
        selected = texts.iloc[1:]
        new = np.tile(np.array([[0., 1.]], dtype=np.float32), (2, 1))
        merged, hits = e.assemble_full(texts, selected, new, cache)
        self.assertEqual(hits, 1)
        np.testing.assert_array_equal(merged[0].view(np.uint32), cache["X"][0].view(np.uint32))
        np.testing.assert_array_equal(merged[1:], new)

    def test_full_all_cache_and_no_cache_partitions(self):
        texts, _, _ = fixture()
        actual, hits = e.assemble_full(texts, texts.iloc[:0], np.empty((0, 2), dtype=np.float32), self.cache(texts))
        self.assertEqual(hits, 3)
        actual, hits = e.assemble_full(texts, texts, self.cache(texts)["X"], self.cache(make_texts(["other"])))
        self.assertEqual(hits, 0)

    def test_missing_new_encoding_row_fails(self):
        texts, _, _ = fixture()
        with self.assertRaisesRegex(ValueError, "partition"):
            e.assemble_full(texts, texts.iloc[1:2], np.ones((1, 2), dtype=np.float32), self.cache(texts.iloc[:1]))

    def test_smoke_longest3_each_view_plus_lexical3_cache(self):
        texts = make_texts(["a"*i for i in range(1, 9)])
        rowmap = pd.DataFrame(dict(view=[e.VIEWS[0]]*4+[e.VIEWS[1]]*4, text_id=texts.text_id))
        old = make_texts(["control1", "control2", "control3", "control4"])
        smoke = e.smoke_selection(texts, rowmap, old)
        expected = set(texts.iloc[[1, 2, 3, 5, 6, 7]].text_id)
        self.assertEqual(set(smoke.loc[smoke.is_knowledge_input, "text_id"]), expected)
        self.assertEqual(set(smoke.loc[smoke.is_legacy_reencode_control, "text_id"]), set(sorted(old.text_id)[:3]))
        self.assertTrue(smoke.text_id.is_unique)

    def test_smoke_overlapping_control_only_encoded_once(self):
        texts, mapping, _ = fixture()
        smoke = e.smoke_selection(texts, mapping, texts)
        self.assertEqual(len(smoke), 3)
        self.assertTrue(smoke.is_knowledge_input.all() and smoke.is_legacy_reencode_control.all())

    def test_token_length_exact_boundary(self):
        texts, _, _ = fixture()
        frame = e.check_token_lengths(texts, "synthetic", [1, 512, 10])
        self.assertEqual(frame.n_tokens.max(), 512)
        for lengths in [[1, 513, 10], [1, 0, 10], [1, 5]]:
            with self.subTest(lengths=lengths), self.assertRaises(ValueError):
                e.check_token_lengths(texts, "synthetic", lengths)

    def test_exact_six_model_helper_routing(self):
        for key in e.MODELS:
            self.assertIs(e.encoder_for_model(key), e.v1.encode if key in ["bge_m3", "sapbert"] else e.v2.encode)
        with self.assertRaises(ValueError):
            e.encoder_for_model("new_model")

    def test_stage_inventory_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            e.write_json(root/"audit.json", dict(status="PASS", config_sha256="c", script_sha256="s"))
            e.output_manifest(root)
            self.assertEqual(e.verify_stage(root, "c", "s")["status"], "PASS")
            with self.assertRaises(FileExistsError):
                e.output_manifest(root)
            (root/"unexpected.txt").write_text("new")
            with self.assertRaisesRegex(ValueError, "inventory"):
                e.verify_stage(root, "c", "s")


class SyntheticStageTests(unittest.TestCase):
    def test_three_stage_mocked_pipeline_and_manifest_seals(self):
        # All tokenizer/model/CUDA calls are replaced with deterministic fakes.
        # This catches stage serialization/join bugs without touching real inputs.
        with tempfile.TemporaryDirectory() as temp:
            _, _, cfg = GateTests().make_gate(temp)
            cfg["output_root"] = str(Path(temp)/"embeddings")
            config_path = Path(temp)/"config.json"; config_path.write_text(json.dumps(cfg))
            texts, _, _ = fixture()
            old = pd.concat([texts.iloc[:1], make_texts(["control one", "control two", "control three"])], ignore_index=True)
            cache = CacheAndSmokeTests().cache(old)
            models = [dict(model_key=k, model_id=k, revision="synthetic", pooling="mean", dimension=2,
                           verified_files=[], snapshot_path="synthetic", pooling_semantics=dict(effective_pooling="mean")) for k in e.MODELS]
            caches = {k: cache for k in e.MODELS}
            def fake_tokenizer(prompts, **kwargs):
                self.assertFalse(kwargs["truncation"])
                return {"input_ids": [[1, 2, 3] for _ in prompts]}
            auto = SimpleNamespace(from_pretrained=lambda *a, **kw: fake_tokenizer)
            fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, get_device_name=lambda: "SYNTHETIC_NO_GPU"),
                set_num_threads=lambda x: None, manual_seed=lambda x: None, version=SimpleNamespace(cuda="synthetic"),
                backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)), cudnn=SimpleNamespace(allow_tf32=True)))
            calls = []
            def fake_encode(frame, model, config):
                calls.append((model["model_key"], len(frame)))
                return np.tile(np.array([[1., 0.]], dtype=np.float32), (len(frame), 1)), {"synthetic": True}
            with patch.object(e, "authenticate_six_models", return_value=(models, caches, [], {"synthetic": "true"})), \
                 patch.object(e, "encoder_for_model", return_value=fake_encode), \
                 patch.dict(sys.modules, {"transformers": SimpleNamespace(AutoTokenizer=auto), "torch": fake_torch}):
                for stage in ["preflight", "smoke", "full"]:
                    e.run(stage, config_path)
            root = Path(cfg["output_root"])
            self.assertEqual(len(calls), 12)
            self.assertTrue(all(n == 2 for _, n in calls[6:]))
            for stage in ["preflight", "smoke", "full"]:
                e.verify_stage(root/stage, e.sha256(config_path), e.sha256(e.__file__))
            for key in e.MODELS:
                with np.load(root/"full"/f"{key}__{e.VARIANT}.npz", allow_pickle=False) as data:
                    self.assertEqual(set(data.files), {"X", "text_id", "prompt_sha256"})
                    self.assertEqual(data["X"].shape, (3, 2))
                    np.testing.assert_array_equal(data["X"][0].view(np.uint32), cache["X"][0].view(np.uint32))
            with self.assertRaisesRegex(ValueError, "refusing overwrite"):
                e.run("full", config_path)


if __name__ == "__main__":
    unittest.main()
