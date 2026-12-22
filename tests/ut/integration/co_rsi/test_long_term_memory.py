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
        return self.store.publish_candidates(
            [candidate], source_document, experiment_id=archived["experiment_id"],
            snapshot_sha256=archived["sha256"],
        )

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
            self.store.publish_candidates([valid, invalid], document, experiment_id=archived["experiment_id"],
                                          snapshot_sha256=archived["sha256"])

        self.assertEqual(list((self.root / "memory" / "lessons").glob("*/current.json")), [])

    def test_lesson_sources_are_deduplicated_and_independent_runs_are_counted(self):
        document_a = _document("experiment-a")
        candidate_a = _lesson("experiment-a")
        source_dir = self.root / "sources"
        source_dir.mkdir(exist_ok=True)
        source_a = source_dir / "experiment-a.json"
        source_a.write_text(json.dumps(document_a), encoding="utf-8")
        archived_a = self.store.archive_experiment(source_a)
        first = self.store.publish_candidates([candidate_a], document_a, experiment_id="experiment-a",
                                              snapshot_sha256=archived_a["sha256"])
        self.store.publish_candidates([candidate_a], document_a, experiment_id="experiment-a",
                                      snapshot_sha256=archived_a["sha256"])
        candidate_b = _lesson("experiment-b")
        self.publish("experiment-b", candidate_b)
        record = json.loads((self.root / "memory" / "lessons" / first[0] / "current.json").read_text())

        self.assertEqual(record["independent_experiment_count"], 2)
        self.assertEqual(record["evidence_status"], "candidate")
        self.assertEqual(len(record["source_record_ids"]), 2)
        self.assertEqual(len(record["source_snapshots"]), 2)
        self.assertTrue(all(len(digest) == 64 for digest in record["source_snapshots"]))
        self.assertEqual(len(record["source_batches"]), 2)
        self.assertEqual(record["version"], 2)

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

    def test_retrieval_omits_lessons_without_a_valid_source_snapshot(self):
        self.publish("experiment-a", _lesson("experiment-a"))
        lesson_path = next((self.root / "memory" / "lessons").glob("*/current.json"))
        lesson = json.loads(lesson_path.read_text(encoding="utf-8"))
        snapshot = (self.root / "memory" / "experiments" / "experiment-a" / "snapshots"
                    / f"{lesson['source_snapshots'][0]}.json")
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
        lessons = [json.loads(path.read_text()) for path in (self.root / "memory" / "lessons").glob("*/current.json")]

        self.assertEqual(len(lessons), 2)
        self.assertTrue(all(len(item["conflicts_with"]) == 1 for item in lessons))

    def test_different_known_conditions_do_not_create_false_conflicts(self):
        first = _lesson("experiment-a", conditions={"environment.hardware.device": "H100"})
        second = _lesson("experiment-b", action="Reduce synchronization points.",
                         conditions={"environment.hardware.device": "A100"})
        self.publish("experiment-a", first)
        self.publish("experiment-b", second)
        lessons = [json.loads(path.read_text()) for path in (self.root / "memory" / "lessons").glob("*/current.json")]

        self.assertTrue(all(item["conflicts_with"] == [] for item in lessons))

    def test_publication_rejects_changed_document_and_corrupt_snapshot(self):
        candidate = _lesson("experiment-a")
        self.publish("experiment-a", candidate)
        manifest = json.loads((self.store.experiments / "experiment-a" / "manifest.json").read_text())
        digest = manifest["latest_snapshot"]
        document = _document("experiment-a")
        document["memories"][0]["actual"] = "different result"
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.store.publish_candidates([candidate], document, experiment_id="experiment-a",
                                          snapshot_sha256=digest)
        snapshot = self.store.experiments / "experiment-a" / "snapshots" / f"{digest}.json"
        snapshot.write_text("corrupt")
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.store.publish_candidates([candidate], _document("experiment-a"), experiment_id="experiment-a",
                                          snapshot_sha256=digest)

    def test_concurrent_publication_preserves_both_experiment_sources(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda identity: self.publish(identity, _lesson(identity)),
                                    ["experiment-a", "experiment-b"]))
        self.assertEqual(results[0], results[1])
        record = json.loads((self.store.lessons / results[0][0] / "current.json").read_text())
        self.assertEqual(record["independent_experiment_count"], 2)
        self.assertEqual(len(record["source_batches"]), 2)

    def test_non_finite_conditions_are_rejected_before_publication(self):
        lesson = _lesson("experiment-a")
        lesson["conditions"] = {"workload.seq": float("nan")}
        with self.assertRaises(ValueError):
            self.publish("experiment-a", lesson)
        self.assertEqual(list(self.store.lessons.glob("*/current.json")), [])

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
