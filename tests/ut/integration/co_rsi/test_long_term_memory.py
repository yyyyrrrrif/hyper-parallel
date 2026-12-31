# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

"""Unit tests for Co-RSI cross-experiment memory storage and retrieval."""

import importlib.util
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _load_memory_module():
    """Load the standalone Co-RSI storage module without importing optional runtime dependencies."""
    repository = Path(__file__).resolve().parents[4]
    source = repository / "hyper_parallel" / "integration" / "co-rsi" / "long_term_memory.py"
    spec = importlib.util.spec_from_file_location("co_rsi_long_term_memory", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MEMORY = _load_memory_module()


def _document(experiment_id: str, stage: str = "optimize") -> dict:
    """Build one short-term experiment document with a stable source identity."""
    return {
        "context": {"experiment_id": experiment_id, "environment": {"hardware": {"device": "H100"}},
                    "model": {"name": "model-a"}, "dataset": "dataset-a"},
        "memories": [{
            "stage": stage, "run_id": f"run-{experiment_id}", "session_id": f"session-{experiment_id}",
            "status": "completed", "started_at": "2026-12-21T00:00:00+00:00", "duration_s": 1.0,
            "attempt_id": "attempt-0", "parent_id": "parent-0", "candidate_id": "candidate-0",
            "evaluation_id": "evaluation-0", "result_summary": "passed", "evidence": {},
            "reference": "Evidence is attached.", "change": "No change.", "expectation": "Unknown.",
            "actual": "Passed.", "experience": "Use the existing validation.", "decision": "Keep the implementation.",
            "limitations": "One workload only.",
        }],
    }


def _lesson(experiment_id: str, *, action: str = "Fuse the launch path.", conditions: dict | None = None) -> dict:
    """Build a valid candidate tied to one program-owned source record."""
    source = (f"{experiment_id}:run-{experiment_id}:optimize:session-{experiment_id}:attempt-0:parent-0:"
              f"candidate-0:evaluation-0")
    return {
        "problem": "High launch overhead",
        "applicable_stages": ["diagnose", "optimize"],
        "conditions": conditions or {"environment.hardware.device": "H100"},
        "action": action,
        "mechanism": "One launch replaces repeated launches; measured in the source experiment.",
        "observations": "The local probe reduced launch count; the full-step effect was not isolated.",
        "limitations": "Validate the critical path and numerical parity for the current workload.",
        "source_record_ids": [source],
    }


class LongTermMemoryTest(unittest.TestCase):
    """Exercise durable archive, candidate lifecycle, and bounded retrieval."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.store = MEMORY.LongTermMemory(self.root / "memory")

    def publish(self, experiment_id: str, candidate: dict, document: dict | None = None) -> list[str]:
        """Archive a source snapshot before publishing a lesson from it."""
        source_dir = self.root / "sources"
        source_dir.mkdir(exist_ok=True)
        path = source_dir / f"{experiment_id}.json"
        source_document = document or _document(experiment_id)
        path.write_text(json.dumps(source_document), encoding="utf-8")
        archived = self.store.archive_experiment(path)
        operations = [{"type": "ADD", "candidate_index": 0, "category": "general",
                       "subcategory": "unclassified", "reason": "Test candidate is new."}]
        while True:
            state = self.store.curation_context([candidate])
            try:
                return self.store.apply_curation(
                    [candidate], operations, source_document, experiment_id=archived["experiment_id"],
                    snapshot_sha256=archived["sha256"], expected_revision=state["base_revision"],
                )
            except ValueError as error:
                if "changed during curation" not in str(error):
                    raise

    def test_archive_is_idempotent_and_copies_hashed_evidence(self):
        experiment = self.root / "experiment"
        experiment.mkdir()
        evidence = experiment / "prepare" / "report.json"
        evidence.parent.mkdir()
        evidence.write_text('{"status":"PASS"}\n', encoding="utf-8")
        document = _document("experiment-a", "prepare_distributed_check")
        document["memories"][0]["evidence"] = {"report": str(evidence)}
        path = experiment / "experience.json"
        path.write_text(json.dumps(document), encoding="utf-8")

        first = self.store.archive_experiment(path)
        second = self.store.archive_experiment(path)

        self.assertEqual(first, second)
        manifest = json.loads((self.root / "memory" / "experiments" / "experiment-a" / "manifest.json")
                              .read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["snapshots"]), 1)
        self.assertEqual(len(manifest["evidence"]), 1)
        archived = self.root / "memory" / "experiments" / "experiment-a" / manifest["evidence"][0]["archive_path"]
        self.assertEqual(MEMORY._digest(archived.read_bytes()), manifest["evidence"][0]["sha256"])
        self.assertEqual(self.store.read_evidence("experiment-a", manifest["evidence"][0]["sha256"]),
                         b'{"status":"PASS"}\n')
        archived.write_text("tampered", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            self.store.read_evidence("experiment-a", manifest["evidence"][0]["sha256"])

    def test_source_validation_prevents_untrusted_partial_publication(self):
        document = _document("experiment-a")
        valid = _lesson("experiment-a")
        invalid = _lesson("experiment-b")

        with self.assertRaisesRegex(ValueError, "outside the archived experiment"):
            source_dir = self.root / "sources"
            source_dir.mkdir(exist_ok=True)
            path = source_dir / "experiment-a.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            archived = self.store.archive_experiment(path)
            state = self.store.curation_context([valid, invalid])
            operations = [
                {"type": "ADD", "candidate_index": index, "category": "general",
                 "subcategory": "unclassified", "reason": "Test candidate."}
                for index in range(2)
            ]
            self.store.apply_curation([valid, invalid], operations, document,
                                      experiment_id=archived["experiment_id"], snapshot_sha256=archived["sha256"],
                                      expected_revision=state["base_revision"])

        self.assertEqual(json.loads((self.root / "memory" / "knowledge.json").read_text())["lessons"], [])

    def test_lesson_sources_are_deduplicated_and_independent_runs_are_counted(self):
        document_a = _document("experiment-a")
        candidate_a = _lesson("experiment-a")
        source_dir = self.root / "sources"
        source_dir.mkdir(exist_ok=True)
        source_a = source_dir / "experiment-a.json"
        source_a.write_text(json.dumps(document_a), encoding="utf-8")
        archived_a = self.store.archive_experiment(source_a)
        state = self.store.curation_context([candidate_a])
        add = [{"type": "ADD", "candidate_index": 0, "category": "general",
                "subcategory": "unclassified", "reason": "First independent experiment."}]
        first = self.store.apply_curation([candidate_a], add, document_a, experiment_id="experiment-a",
                                          snapshot_sha256=archived_a["sha256"],
                                          expected_revision=state["base_revision"])
        state = self.store.curation_context([candidate_a])
        attach = [{"type": "ATTACH_EVIDENCE", "candidate_index": 0, "target_id": first[0],
                   "reason": "The second record has the same lesson identity."}]
        self.store.apply_curation([candidate_a], attach, document_a, experiment_id="experiment-a",
                                  snapshot_sha256=archived_a["sha256"], expected_revision=state["base_revision"])
        candidate_b = _lesson("experiment-b")
        self.publish("experiment-b", candidate_b)
        record = next(item for item in json.loads((self.root / "memory" / "knowledge.json").read_text())["lessons"]
                      if item["id"] == first[0])

        self.assertEqual(record["independent_experiment_count"], 2)
        self.assertEqual(record["evidence_status"], "candidate")
        self.assertEqual(len(record["source_record_ids"]), 2)
        self.assertEqual(len({item["snapshot_sha256"] for item in record["source_batches"]}), 2)
        self.assertTrue(all(len(item["snapshot_sha256"]) == 64 for item in record["source_batches"]))
        self.assertEqual(len(record["source_batches"]), 2)
        self.assertEqual(record["current_version"], 1)

    def test_retrieval_filters_stage_and_known_condition_mismatches(self):
        self.publish("experiment-a", _lesson("experiment-a"))

        retrieved = self.store.retrieve("optimize", {"environment": {"hardware": {"device": "H100"}}},
                                        query="launch overhead")
        wrong_hardware = self.store.retrieve("optimize", {"environment": {"hardware": {"device": "A100"}}})
        wrong_stage = self.store.retrieve("prepare_model_analysis", {})

        self.assertEqual(len(retrieved), 1)
        self.assertEqual(retrieved[0]["condition_match"], "matched")
        self.assertEqual(len(retrieved[0]["source_archives"]), 1)
        self.assertEqual(wrong_hardware, [])
        self.assertEqual(wrong_stage, [])

    def test_unknown_conditions_are_injected_as_unverified(self):
        lesson = _lesson("experiment-a", conditions={"environment.hardware.device": "H100",
                                                       "environment.software.torch": "2.5"})
        self.publish("experiment-a", lesson)

        retrieved = self.store.retrieve("optimize", {"environment": {"hardware": {"device": "H100"}}})

        self.assertEqual(retrieved[0]["condition_match"], "unverified")
        self.assertEqual(retrieved[0]["unverified_conditions"], ["environment.software.torch"])

    def test_model_name_and_scale_mismatches_are_kept_as_transferable(self):
        lesson = _lesson("experiment-a", conditions={
            "model.family": "smollm", "model.name": "SmolLM2-360M",
            "model.parameter_scale.parameters": 360000000,
        })
        self.publish("experiment-a", lesson)

        retrieved = self.store.retrieve("optimize", {"model": {
            "family": "smollm", "name": "SmolLM2-1.7B", "parameter_scale": {"parameters": 1700000000},
        }})

        self.assertEqual(len(retrieved), 1)
        self.assertEqual(retrieved[0]["condition_match"], "transferable")
        self.assertEqual([item["path"] for item in retrieved[0]["condition_mismatches"]], [
            "model.name", "model.parameter_scale.parameters",
        ])
        self.assertEqual(retrieved[0]["condition_mismatches"][0]["expected"], "SmolLM2-360M")

    def test_model_family_mismatch_is_kept_as_transferable(self):
        lesson = _lesson("experiment-a", conditions={
            "model.family": "smollm", "model.architecture": "DecoderArchitecture",
        })
        self.publish("experiment-a", lesson)

        retrieved = self.store.retrieve("optimize", {"model": {
            "family": "qwen", "architecture": "DecoderArchitecture",
        }})

        self.assertEqual(len(retrieved), 1)
        self.assertEqual(retrieved[0]["condition_match"], "transferable")
        self.assertEqual(retrieved[0]["condition_mismatches"], [{
            "path": "model.family", "expected": "smollm", "actual": "qwen",
        }])

    def test_model_family_difference_transfers_but_hardware_conflict_filters(self):
        lesson = _lesson("experiment-a", conditions={
            "model.family": "smollm", "environment.hardware.device": "H100",
            "model.name": "SmolLM2-360M",
        })
        self.publish("experiment-a", lesson)

        different_hardware = self.store.retrieve("optimize", {"model": {"family": "smollm"},
                                                              "environment": {"hardware": {"fingerprint": {
                                                                  "device": "A100",
                                                              }}}})

        self.assertEqual(different_hardware, [])

    def test_model_structure_similarity_ranks_cross_family_lessons(self):
        """A structurally similar cross-family lesson stays eligible and exposes its mismatches."""
        lesson = _lesson("experiment-a", conditions={
            "model.transfer_scope": "component_pattern",
            "model.family": "smollm",
            "model.structure.architecture_class": "causal_lm_decoder",
            "model.structure.attention_type": "gqa",
            "model.structure.hidden_size": 2048,
            "model.structure.num_attention_heads": 16,
        })
        self.publish("experiment-a", lesson)

        retrieved = self.store.retrieve("optimize", {"model": {
            "family": "qwen3", "name": "Qwen3-8B", "structure": {
                "architecture_class": "causal_lm_decoder", "attention_type": "gqa",
                "hidden_size": 4096, "num_attention_heads": 32,
            },
        }})

        self.assertEqual(len(retrieved), 1)
        item = retrieved[0]
        self.assertEqual(item["transfer_scope"], "component_pattern")
        self.assertEqual(item["condition_match"], "transferable")
        self.assertEqual(item["structure_similarity"], 0.833)
        self.assertEqual(len(item["structure_matches"]), 2)
        self.assertEqual(len(item["structure_mismatches"]), 2)
        self.assertNotIn("model.transfer_scope", item["conditions"])

    def test_equivalent_hardware_device_spellings_match_via_structured_fingerprint(self):
        lesson = _lesson("experiment-a", conditions={
            "environment.hardware.device": "Ascend 910B4 (1 die/chip, 32 GiB HBM/die, 8 dies/node)",
        })
        self.publish("experiment-a", lesson)

        retrieved = self.store.retrieve("optimize", {
            "environment": {"hardware": {"device": "Ascend 910B4 (1 die/chip, 32GiB HBM/die, 8 dies/node)"}},
        })

        self.assertEqual(len(retrieved), 1)
        self.assertEqual(retrieved[0]["condition_match"], "matched")
        conditions = retrieved[0]["conditions"]
        self.assertEqual(conditions["environment.hardware.fingerprint.hardware_id"], "huawei_ascend_910b4")
        self.assertEqual(conditions["environment.hardware.fingerprint.vendor"], "huawei")
        self.assertEqual(conditions["environment.hardware.fingerprint.model"], "ascend_910b4")
        self.assertEqual(conditions["environment.hardware.fingerprint.dies_per_chip"], 1)
        self.assertEqual(conditions["environment.hardware.fingerprint.hbm_per_die"], "32gib")
        self.assertEqual(conditions["environment.hardware.fingerprint.dies_per_node"], 8)

    def test_registered_hardware_aliases_resolve_to_one_canonical_identity(self):
        lesson = _lesson("experiment-a", conditions={
            "environment.hardware.device": "huawei ascend 910b4",
        })
        self.publish("experiment-a", lesson)

        for hardware in (
            {"vendor": "huawei", "model": "ascend 910b4"},
            {"vendor": "ascend", "model": "910b4"},
            {"device": "Ascend 910B4"},
        ):
            with self.subTest(hardware=hardware):
                retrieved = self.store.retrieve("optimize", {"environment": {"hardware": hardware}})
                self.assertEqual(len(retrieved), 1)
                conditions = retrieved[0]["conditions"]
                self.assertEqual(conditions["environment.hardware.fingerprint.hardware_id"],
                                 "huawei_ascend_910b4")
                self.assertEqual(conditions["environment.hardware.fingerprint.vendor"], "huawei")
                self.assertEqual(conditions["environment.hardware.fingerprint.model"], "ascend_910b4")

    def test_unregistered_hardware_keeps_fallback_fingerprint(self):
        fingerprint = MEMORY._hardware_fingerprint({"vendor": "mystery", "model": "x1"})

        self.assertEqual(fingerprint["vendor"], "mystery")
        self.assertEqual(fingerprint["model"], "x1")
        self.assertNotIn("hardware_id", fingerprint)

    def test_hardware_fingerprint_field_mismatches_still_filter(self):
        lesson = _lesson("experiment-a", conditions={
            "environment.hardware.device": "Ascend 910B4 (1 die/chip, 32 GiB HBM/die, 8 dies/node)",
        })
        self.publish("experiment-a", lesson)

        for device in (
            "Ascend 910B4 (2 dies/chip, 32 GiB HBM/die, 8 dies/node)",
            "Ascend 910B4 (1 die/chip, 64 GiB HBM/die, 8 dies/node)",
            "Ascend 910B5 (1 die/chip, 32 GiB HBM/die, 8 dies/node)",
        ):
            with self.subTest(device=device):
                self.assertEqual(self.store.retrieve("optimize", {
                    "environment": {"hardware": {"device": device}},
                }), [])

    def test_retrieval_omits_lessons_without_a_valid_source_snapshot(self):
        self.publish("experiment-a", _lesson("experiment-a"))
        lesson = json.loads((self.root / "memory" / "knowledge.json").read_text(encoding="utf-8"))["lessons"][0]
        snapshot = (self.root / "memory" / "experiments" / "experiment-a" / "snapshots"
                    / f"{lesson['source_batches'][0]['snapshot_sha256']}.json")
        snapshot.unlink()

        retrieved = self.store.retrieve("optimize", {"environment": {"hardware": {"device": "H100"}}})

        self.assertEqual(retrieved, [])

    def test_chinese_query_terms_can_rank_related_lessons(self):
        lesson = _lesson("experiment-a")
        lesson["problem"] = "算子启动开销过高"
        lesson["action"] = "融合重复的算子调用"
        self.publish("experiment-a", lesson)

        retrieved = self.store.retrieve("optimize", {"environment": {"hardware": {"device": "H100"}}},
                                        query="启动开销")

        self.assertEqual(len(retrieved), 1)
        self.assertEqual(retrieved[0]["problem"], "算子启动开销过高")

    def test_retrieval_respects_item_and_serialized_byte_budgets(self):
        for index in range(12):
            experiment_id = f"experiment-{index}"
            lesson = _lesson(experiment_id)
            lesson["problem"] = f"Issue {index}: launch overhead"
            self.publish(experiment_id, lesson)

        retrieved = self.store.retrieve("optimize", {"environment": {"hardware": {"device": "H100"}}},
                                        query="launch overhead")

        self.assertLessEqual(len(retrieved), MEMORY.MAX_RETRIEVAL_ITEMS)
        self.assertLessEqual(len(MEMORY._json_bytes(retrieved)), MEMORY.MAX_RETRIEVAL_BYTES)

    def test_conflicting_actions_remain_separate_and_are_flagged(self):
        first = _lesson("experiment-a")
        second = _lesson("experiment-b", action="Reduce synchronization points.")
        self.publish("experiment-a", first)
        self.publish("experiment-b", second)
        lessons = json.loads((self.root / "memory" / "knowledge.json").read_text())["lessons"]

        self.assertEqual(len(lessons), 2)
        self.assertTrue(all(len(item["conflicts_with"]) == 1 for item in lessons))

    def test_different_known_conditions_do_not_create_false_conflicts(self):
        first = _lesson("experiment-a", conditions={"environment.hardware.device": "H100"})
        second = _lesson("experiment-b", action="Reduce synchronization points.",
                         conditions={"environment.hardware.device": "A100"})
        self.publish("experiment-a", first)
        self.publish("experiment-b", second)
        lessons = json.loads((self.root / "memory" / "knowledge.json").read_text())["lessons"]

        self.assertTrue(all(item["conflicts_with"] == [] for item in lessons))

    def test_publication_rejects_changed_document_and_corrupt_snapshot(self):
        candidate = _lesson("experiment-a")
        self.publish("experiment-a", candidate)
        manifest = json.loads((self.store.experiments / "experiment-a" / "manifest.json").read_text())
        digest = manifest["latest_snapshot"]
        document = _document("experiment-a")
        document["memories"][0]["actual"] = "different result"
        state = self.store.curation_context([candidate])
        operation = [{"type": "ADD", "candidate_index": 0, "category": "general",
                     "subcategory": "unclassified", "reason": "Test candidate."}]
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.store.apply_curation([candidate], operation, document, experiment_id="experiment-a",
                                      snapshot_sha256=digest, expected_revision=state["base_revision"])
        snapshot = self.store.experiments / "experiment-a" / "snapshots" / f"{digest}.json"
        snapshot.write_text("corrupt")
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.store.apply_curation([candidate], operation, _document("experiment-a"),
                                      experiment_id="experiment-a", snapshot_sha256=digest,
                                      expected_revision=state["base_revision"])

    def test_concurrent_publication_preserves_both_experiment_sources(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda identity: self.publish(identity, _lesson(identity)),
                                    ["experiment-a", "experiment-b"]))
        self.assertEqual(results[0], results[1])
        knowledge = json.loads(self.store.knowledge_path.read_text(encoding="utf-8"))
        record = next(item for item in knowledge["lessons"] if item["id"] == results[0][0])
        self.assertEqual(record["independent_experiment_count"], 2)
        self.assertEqual(len(record["source_batches"]), 2)

    def test_new_publication_uses_one_knowledge_file_and_valid_taxonomy(self):
        lesson_id = self.publish("experiment-a", _lesson("experiment-a"))[0]

        self.assertTrue(self.store.knowledge_path.is_file())
        self.assertFalse(self.store.lessons.exists())
        knowledge = json.loads(self.store.knowledge_path.read_text(encoding="utf-8"))
        lesson = next(item for item in knowledge["lessons"] if item["id"] == lesson_id)
        self.assertEqual((lesson["category"], lesson["subcategory"]), ("general", "unclassified"))
        self.assertEqual(lesson["usage_feedback"], {"helpful": 0, "harmful": 0, "events": []})

    def test_legacy_lesson_tree_migrates_idempotently_with_full_version_history(self):
        lesson = _lesson("experiment-a")
        lesson_id = "legacy-lesson"
        source_batch = self.store._source_batch("experiment-a", "a" * 64, lesson["source_record_ids"])
        old = {
            "id": lesson_id, "version": 2, **{field: lesson[field] for field in MEMORY.LESSON_FIELDS},
            "source_record_ids": lesson["source_record_ids"], "source_snapshots": ["a" * 64],
            "source_batches": [source_batch], "independent_experiment_count": 1,
            "evidence_status": "candidate", "conflicts_with": [], "history": [
                {"version": 1, "sha256": "b" * 64},
            ], "content_sha256": "c" * 64,
        }
        directory = self.store.lessons / lesson_id
        (directory / "versions").mkdir(parents=True)
        (directory / "versions/v0001.json").write_text(json.dumps({**old, "version": 1}), encoding="utf-8")
        (directory / "versions/v0002.json").write_text(json.dumps(old), encoding="utf-8")
        (directory / "current.json").write_text(json.dumps(old), encoding="utf-8")

        first = self.store._load_knowledge()
        second = self.store._load_knowledge()

        self.assertEqual(first, second)
        self.assertEqual(first["lessons"][0]["current_version"], 2)
        self.assertEqual([item["current_version"] for item in first["lessons"][0]["versions"]], [1])
        self.assertEqual(first["lessons"][0]["category"], "general")
        self.assertTrue((directory / "current.json").is_file())

    def test_curator_refine_creates_full_version_and_rejects_stale_revision(self):
        first = _lesson("experiment-a")
        lesson_id = self.publish("experiment-a", first)[0]
        second = _lesson("experiment-b")
        second["observations"] = "An independent run reproduced the launch reduction under the same conditions."
        source_path = self.root / "sources/experiment-b.json"
        source_path.write_text(json.dumps(_document("experiment-b")), encoding="utf-8")
        archived = self.store.archive_experiment(source_path)
        state = self.store.curation_context([second])
        content = {field: second[field] for field in MEMORY.LESSON_FIELDS}
        operation = {
            "type": "REFINE", "candidate_index": 0, "target_id": lesson_id,
            "category": "performance_optimization", "subcategory": "operator_fusion",
            "content": content, "reason": "Independent evidence refines the observation.",
        }
        result = self.store.apply_curation(
            [second], [operation], _document("experiment-b"), experiment_id="experiment-b",
            snapshot_sha256=archived["sha256"], expected_revision=state["base_revision"],
        )
        self.assertEqual(result, [lesson_id])
        current = self.store._load_knowledge()["lessons"][0]
        self.assertEqual(current["current_version"], 2)
        self.assertEqual(len(current["versions"]), 1)
        self.assertIn("independent run", current["observations"])
        self.assertEqual(current["category"], "performance_optimization")
        self.assertEqual(current["independent_experiment_count"], 2)
        with self.assertRaisesRegex(ValueError, "changed during curation"):
            self.store.apply_curation(
                [], [], _document("experiment-b"), experiment_id="experiment-b",
                snapshot_sha256=archived["sha256"], expected_revision=state["base_revision"],
            )

    def test_keep_separate_creates_related_lesson_and_rejects_unknown_category(self):
        first_id = self.publish("experiment-a", _lesson("experiment-a"))[0]
        candidate = _lesson("experiment-b", action="Use a different kernel strategy.")
        document = _document("experiment-b")
        path = self.root / "sources/experiment-b.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        archived = self.store.archive_experiment(path)
        state = self.store.curation_context([candidate])
        operation = [{
            "type": "KEEP_SEPARATE", "candidate_index": 0, "related_id": first_id,
            "category": "performance_optimization", "subcategory": "kernel_optimization",
            "reason": "The measured kernel path and required conditions differ.",
        }]
        second_id = self.store.apply_curation(
            [candidate], operation, document, experiment_id="experiment-b", snapshot_sha256=archived["sha256"],
            expected_revision=state["base_revision"],
        )[0]
        lessons = self.store._load_knowledge()["lessons"]
        second = next(item for item in lessons if item["id"] == second_id)
        self.assertNotEqual(first_id, second_id)
        self.assertEqual(second["related_lessons"], [first_id])

        invalid = [{**operation[0], "category": "performance_optimization", "subcategory": "made_up"}]
        state = self.store.curation_context([candidate])
        with self.assertRaisesRegex(ValueError, "Unsupported lesson category"):
            self.store.apply_curation(
                [candidate], invalid, document, experiment_id="experiment-b", snapshot_sha256=archived["sha256"],
                expected_revision=state["base_revision"],
            )

    def test_add_with_same_identity_but_different_observation_keeps_both_lessons(self):
        original = _lesson("experiment-a")
        original_id = self.publish("experiment-a", original)[0]
        revised = _lesson("experiment-b")
        revised["observations"] = "A different measurement was observed under a narrower workload."
        document = _document("experiment-b")
        path = self.root / "sources/experiment-b.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        archived = self.store.archive_experiment(path)
        state = self.store.curation_context([revised])
        operation = [{"type": "ADD", "candidate_index": 0, "category": "general",
                      "subcategory": "unclassified", "reason": "The observation is distinct."}]

        new_id = self.store.apply_curation(
            [revised], operation, document, experiment_id="experiment-b", snapshot_sha256=archived["sha256"],
            expected_revision=state["base_revision"],
        )[0]
        lessons = self.store._load_knowledge()["lessons"]

        self.assertNotEqual(new_id, original_id)
        self.assertEqual(len(lessons), 2)

    def test_noop_preserves_knowledge_revision(self):
        candidate = _lesson("experiment-a")
        path = self.root / "sources/experiment-a.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_document("experiment-a")), encoding="utf-8")
        archived = self.store.archive_experiment(path)
        state = self.store.curation_context([candidate])
        operation = [{"type": "NOOP", "candidate_index": 0, "reason": "The candidate adds no reliable knowledge."}]

        result = self.store.apply_curation(
            [candidate], operation, _document("experiment-a"), experiment_id="experiment-a",
            snapshot_sha256=archived["sha256"], expected_revision=state["base_revision"],
        )

        self.assertEqual(result, [])
        self.assertEqual(self.store._load_knowledge()["revision"], state["base_revision"])

    def test_curation_operation_aliases_normalize_to_canonical_type(self):
        fields = {
            "candidate_index": 0,
            "category": "general",
            "subcategory": "unclassified",
            "reason": "Test candidate.",
        }
        for alias in ("type", "op", "operation"):
            with self.subTest(alias=alias):
                normalized = MEMORY.LongTermMemory.normalize_curation_operation(
                    {alias: "add", **fields}, 0,
                )
                self.assertEqual(normalized["type"], "ADD")
                if alias != "type":
                    self.assertNotIn(alias, normalized)

    def test_curation_operation_rejects_conflicting_or_missing_type(self):
        fields = {
            "candidate_index": 0,
            "category": "general",
            "subcategory": "unclassified",
            "reason": "Test candidate.",
        }
        with self.assertRaisesRegex(ValueError, "conflicting type fields"):
            MEMORY.LongTermMemory.normalize_curation_operation({"type": "ADD", "op": "NOOP", **fields}, 0)
        with self.assertRaisesRegex(ValueError, "missing type"):
            MEMORY.LongTermMemory.normalize_curation_operation(fields, 0)
        with self.assertRaisesRegex(ValueError, "invalid type"):
            MEMORY.LongTermMemory.normalize_curation_operation({"op": "MERGE", **fields}, 0)

    def test_curation_operation_requires_the_exact_field_set(self):
        operation = {
            "op": "ADD",
            "candidate_index": 0,
            "category": "general",
            "subcategory": "unclassified",
            "reason": "Test candidate.",
            "notes": "not allowed",
        }
        with self.assertRaisesRegex(ValueError, "fields mismatch"):
            MEMORY.LongTermMemory.normalize_curation_operation(operation, 0)
        invalid_index = {"op": "NOOP", "candidate_index": True, "reason": "No change."}
        with self.assertRaisesRegex(ValueError, "invalid candidate_index"):
            MEMORY.LongTermMemory.normalize_curation_operation(invalid_index, 0)

    def test_curation_output_validates_envelope_and_feedback_shape(self):
        valid = {
            "operations": [{"op": "NOOP", "candidate_index": 0, "reason": "No reliable new evidence."}],
            "feedback": [],
        }
        normalized = MEMORY.LongTermMemory.validate_curation_output(valid)
        self.assertEqual(normalized["operations"][0]["type"], "NOOP")
        for invalid in (
            {"operations": [], "feedback": [], "notes": []},
            {"operations": [], "feedback": "none"},
            {"operations": [], "feedback": [{
                "lesson_id": "lesson-a", "lesson_version": 1, "source_record_id": "source-a",
                "outcome": "unknown", "reason": "Evidence.",
            }]},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                MEMORY.LongTermMemory.validate_curation_output(invalid)

    def test_curation_output_rejects_feedback_from_an_uninjected_source(self):
        injected = [
            {"lesson_id": "lesson-a", "lesson_version": 1, "source_record_id": "source-a", "stage": "prepare"},
            {"lesson_id": "lesson-b", "lesson_version": 1, "source_record_id": "source-b", "stage": "prepare"},
        ]
        output = {
            "operations": [{"type": "NOOP", "candidate_index": 0, "reason": "No reliable new evidence."}],
            "feedback": [{
                "lesson_id": "lesson-a", "lesson_version": 1, "source_record_id": "source-a",
                "outcome": "neutral", "reason": "The injected lesson did not affect the result.",
            }],
        }
        MEMORY.LongTermMemory.validate_curation_output(output, injected_lessons=injected)

        wrong_source = {**output, "feedback": [{**output["feedback"][0], "source_record_id": "source-b"}]}
        with self.assertRaisesRegex(ValueError, "was not injected for lesson 'lesson-a'"):
            MEMORY.LongTermMemory.validate_curation_output(wrong_source, injected_lessons=injected)

        wrong_lesson = {**output, "feedback": [{**output["feedback"][0], "lesson_id": "lesson-c"}]}
        with self.assertRaisesRegex(ValueError, "not an injected lesson in this experiment"):
            MEMORY.LongTermMemory.validate_curation_output(wrong_lesson, injected_lessons=injected)

    def test_apply_curation_accepts_alias_operations(self):
        candidate = _lesson("experiment-a")
        document = _document("experiment-a")
        path = self.root / "sources/experiment-a.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document), encoding="utf-8")
        archived = self.store.archive_experiment(path)
        state = self.store.curation_context([candidate])
        operation = [{
            "op": "ADD",
            "candidate_index": 0,
            "category": "general",
            "subcategory": "unclassified",
            "reason": "Test candidate is new.",
        }]
        lesson_ids = self.store.apply_curation(
            [candidate], operation, document, experiment_id="experiment-a",
            snapshot_sha256=archived["sha256"], expected_revision=state["base_revision"],
        )
        self.assertEqual(len(lesson_ids), 1)
        self.assertEqual(len(self.store._load_knowledge()["lessons"]), 1)

    def test_duplicate_curation_index_does_not_publish_knowledge(self):
        candidate = _lesson("experiment-a")
        document = _document("experiment-a")
        path = self.root / "sources/experiment-a.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document), encoding="utf-8")
        archived = self.store.archive_experiment(path)
        state = self.store.curation_context([candidate])
        duplicate = [
            {"op": "ADD", "candidate_index": 0, "category": "general",
             "subcategory": "unclassified", "reason": "First decision."},
            {"type": "NOOP", "candidate_index": 0, "reason": "Duplicate decision."},
        ]
        with self.assertRaisesRegex(ValueError, "candidate index"):
            self.store.apply_curation(
                [candidate], duplicate, document, experiment_id="experiment-a",
                snapshot_sha256=archived["sha256"], expected_revision=state["base_revision"],
            )
        self.assertEqual(self.store._load_knowledge()["lessons"], [])

    def test_usage_feedback_requires_an_injected_version_and_is_idempotent(self):
        lesson_id = self.publish("experiment-a", _lesson("experiment-a"))[0]
        chat = self.root / "chat/optimize/session-b"
        chat.mkdir(parents=True)
        (chat / "memory-context.json").write_text(json.dumps({
            "long_term": [{"id": lesson_id, "version": 1}],
        }), encoding="utf-8")
        document = _document("experiment-b")
        memory = dict(
            memory_id="experiment-b:attempt:attempt-0", type="attempt", experiment_id="experiment-b",
            run_id="run-experiment-b", attempt_id="attempt-0", status="promoted", started_at=None,
            duration_s=1.0, parent_id="parent-0", candidate_id="candidate-0", result_summary="passed",
            sources=[{"stage": "optimize", "chat": str(chat)}], evidence={},
            **{field: "Observed this lesson in the attempt." for field in MEMORY.SHORT_TERM_KNOWLEDGE_FIELDS},
        )
        document["memories"] = [memory]
        source_path = self.root / "sources/experiment-b.json"
        source_path.write_text(json.dumps(document), encoding="utf-8")
        archived = self.store.archive_experiment(source_path)
        injected = self.store.injected_lessons(document, "experiment-b")
        state = self.store.curation_context([])
        feedback = [{
            "lesson_id": lesson_id, "lesson_version": 1, "source_record_id": injected[0]["source_record_id"],
            "outcome": "helpful", "reason": "The optimization probe followed this advice and confirmed the mechanism.",
        }]
        for _ in range(2):
            state = self.store.curation_context([])
            self.store.apply_curation(
                [], [], document, experiment_id="experiment-b", snapshot_sha256=archived["sha256"],
                expected_revision=state["base_revision"], feedback=feedback, injected_lessons=injected,
            )
        usage = self.store._load_knowledge()["lessons"][0]["usage_feedback"]
        self.assertEqual(usage["helpful"], 1)
        self.assertEqual(len(usage["events"]), 1)
        invalid = [{**feedback[0], "lesson_version": 2}]
        with self.assertRaisesRegex(ValueError, "injected lesson"):
            self.store.validate_usage_feedback(invalid, injected)

    def test_non_finite_conditions_are_rejected_before_publication(self):
        lesson = _lesson("experiment-a")
        lesson["conditions"] = {"workload.seq": float("nan")}
        with self.assertRaises(ValueError):
            self.publish("experiment-a", lesson)
        self.assertEqual(json.loads(self.store.knowledge_path.read_text())["lessons"], [])

    def test_summary_state_is_attached_to_archived_snapshot(self):
        path = self.root / "experience.json"
        path.write_text(json.dumps(_document("experiment-a")), encoding="utf-8")
        archived = self.store.archive_experiment(path)
        self.assertFalse(self.store.is_summarized(archived["experiment_id"], archived["sha256"]))

        self.store.mark_summarized(archived["experiment_id"], archived["sha256"], [])

        self.assertTrue(self.store.is_summarized(archived["experiment_id"], archived["sha256"]))

    def test_prompt_retrieval_failure_keeps_short_term_context(self):
        output = self.root / "output"
        output.mkdir()
        (output / "experience.json").write_text(json.dumps(_document("experiment-a")), encoding="utf-8")
        previous = os.environ.get(MEMORY.MEMORY_ENV)
        self.addCleanup(self._restore_environment, previous)
        blocker = self.root / "not-a-directory"
        blocker.write_text("file", encoding="utf-8")
        os.environ[MEMORY.MEMORY_ENV] = str(blocker / "memory")
        short_term = [{"stage": "optimize"}]

        prompt = MEMORY.prompt_memories(output, "optimize", short_term)

        self.assertEqual(prompt["short_term"], short_term)
        self.assertEqual(prompt["long_term"], [])
        self.assertEqual(prompt["long_term_status"], "unavailable")

    def test_unconfigured_store_disables_only_long_term_prompt(self):
        previous = os.environ.get(MEMORY.MEMORY_ENV)
        self.addCleanup(self._restore_environment, previous)
        os.environ.pop(MEMORY.MEMORY_ENV, None)
        short_term = [{"stage": "prepare_model_analysis"}]

        prompt = MEMORY.prompt_memories(self.root, "prepare_model_analysis", short_term)

        self.assertEqual(prompt, {
            "short_term": short_term, "long_term": [], "long_term_status": "disabled",
        })

    @staticmethod
    def _restore_environment(previous):
        """Restore the optional long-term store path after the test."""
        if previous is None:
            os.environ.pop(MEMORY.MEMORY_ENV, None)
        else:
            os.environ[MEMORY.MEMORY_ENV] = previous


if __name__ == "__main__":
    unittest.main()
