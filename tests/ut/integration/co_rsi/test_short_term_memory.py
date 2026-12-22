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

"""Regression tests for stage memory with external runtime dependencies mocked."""

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[4] / "hyper_parallel/integration/co-rsi"


def _load(name, path):
    """Import real Co-RSI modules without starting external services."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class StageMemoryTest(unittest.TestCase):
    """Test migration, extraction, Goal compatibility and failure isolation."""

    def setUp(self):
        """Mock external services and load real memory implementations."""
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name)
        dependencies = {}
        definitions = {
            "corsi.contracts.models": {
                "validate_relative_path": Mock(), "DiagnosisReport": lambda parent, report: (parent, report)},
            "corsi.substrate.configuration": {"integer": Mock()},
            "corsi.substrate.json_io": {"load_json_strict": json.loads},
            "corsi.substrate.storage._archive_storage": {
                "read_regular": lambda root, name: (Path(root) / name).read_bytes(),
                "checked_path": Mock(), "open_regular": Mock()},
            "corsi.substrate.process.command": {"terminate": Mock()},
            "prompts.adapter_protocol": {"AdapterOutput": object},
        }
        for name, fields in {
            "corsi.contracts.validation": ("InvalidEvaluationResult", "InvalidOperatorOutput"),
            "corsi.kernel.execution.supervisor": ("ExecutionFailed",),
            "corsi.substrate.metering.llm_meter": ("BudgetExhausted",),
            "corsi.substrate.storage.snapshot_store": ("ScopeViolation",),
        }.items():
            definitions[name] = {field: type(field, (Exception,), {}) for field in fields}
        for name, values in definitions.items():
            module = types.ModuleType(name)
            module.__dict__.update(values)
            dependencies[name] = module
        scope = patch.dict(sys.modules, dependencies)
        scope.start()
        self.addCleanup(scope.stop)
        _load("config", ROOT / "config.py")
        _load("util", ROOT / "util.py")
        _load("long_term_memory", ROOT / "long_term_memory.py")
        self.prompts = _load("prompts", ROOT / "prompts/__init__.py")
        self.checks = sys.modules["prompts.checks"]
        self.agent = _load("agent", ROOT / "agent.py")
        self.log = _load("log", ROOT / "log.py")
        self.experience = _load("experience", ROOT / "experience.py")
        self.runtime = _load("co_rsi_test_runtime", ROOT / "orchestrator/runtime.py")
        self.manager = self.experience.ExperienceManager(types.SimpleNamespace(run_id="run-1"), self.output)

    def _extract(self, workspace, prompt, **options):
        """Simulate only knowledge generation, preserving program-owned fields."""
        payload = json.loads(prompt)
        path = Path(payload["experience_file"])
        document = json.loads(path.read_text())
        record = dict(payload["record"])
        record.update({field: "Evidence-limited observation" for field in self.checks.EXPERIENCE_FIELDS})
        document["memories"].append(record)
        path.write_text(json.dumps(document))
        return 0, ""

    def test_same_stage_filter_and_idempotent_append(self):
        """Repeated identities and unrelated stages are excluded."""
        with patch.object(self.experience, "run_agent", side_effect=self._extract) as agent:
            self.manager.record_stage_memory("diagnose", "session-1", {"duration_s": 2})
            self.manager.record_stage_memory("optimize", "session-2", {"status": "failed"})
            self.manager.record_stage_memory("diagnose", "session-1", {})
        self.assertEqual(agent.call_count, 2)
        self.assertEqual(len(self.checks.load_experience(self.output)), 2)
        rows = self.checks.load_stage_experience(self.output, "diagnose")
        self.assertEqual([row["session_id"] for row in rows], ["session-1"])
        self.assertEqual(rows[0]["duration_s"], 2)

    def test_stage_dependencies_preserve_full_history_and_order(self):
        """Retain all same-stage and upstream attempts in their original order."""
        preparation = ["prepare_model_analysis", "prepare_model_integration",
                       "prepare_single_device_check", "prepare_distributed_check"]
        expected = {
            "prepare_model_analysis": {preparation[0]},
            "prepare_model_integration": set(preparation[:2]),
            "prepare_single_device_check": set(preparation[:3]),
            "prepare_distributed_check": set(preparation),
            "baseline_repair": {*preparation, "baseline", "baseline_repair"},
            "diagnose": {*preparation, "baseline", "baseline_repair", "train", "val", "diagnose"},
            "optimize": {*preparation, "baseline", "baseline_repair", "train", "val", "diagnose", "optimize"},
            "experience": {*preparation, "baseline", "baseline_repair", "train", "val",
                           "diagnose", "optimize", "experience"},
            "train": {"train"},
            "custom_stage": {"custom_stage"},
        }
        stages = [*preparation, "baseline", "baseline_repair", "train", "val", "diagnose", "optimize",
                  "experience", "attempt", "custom_stage", "unrelated"]
        memories = [{"stage": stage, "status": status, "session_id": f"{stage}-{status}"}
                    for stage in stages for status in ("failed", "completed")]
        for stage, allowed in expected.items():
            with self.subTest(stage=stage):
                wanted = [record for record in memories if record["stage"] in allowed]
                actual = self.checks.select_stage_experience(memories, stage)
                self.assertEqual(actual, wanted, f"stage={stage}: expected={wanted}, got={actual}")
                self.assertEqual(len(actual), len(allowed) * 2)
                self.assertTrue(all(left is right for left, right in zip(actual, wanted)))
                with patch.object(self.checks, "load_experience", return_value=memories):
                    self.assertEqual(self.checks.load_stage_experience(self.output, stage), wanted)
        self.assertEqual(self.checks.select_stage_experience([], "optimize"), [])

    def test_extractor_receives_upstream_preparation_memory(self):
        """Extraction and stage invocation share the same dependency selector."""
        with patch.object(self.experience, "run_agent", side_effect=self._extract) as agent:
            self.manager.record_stage_memory("prepare_model_analysis", "analysis-session", {"status": "failed"})
            self.manager.record_stage_memory("prepare_model_integration", "integration-session", {})
        received = agent.call_args.kwargs["variables"]["experience"]["short_term"]
        self.assertEqual([record["stage"] for record in received], ["prepare_model_analysis"])
        self.assertEqual(received[0]["status"], "failed")
        rows = self.checks.load_stage_experience(self.output, "prepare_model_integration")
        self.assertEqual([record["stage"] for record in rows],
                         ["prepare_model_analysis", "prepare_model_integration"])

    def test_failed_extraction_restores_history(self):
        """Invalid Agent output cannot leave the existing memory corrupted."""
        original = json.loads(self.manager.path.read_text())

        def corrupt(*args, **kwargs):
            self.manager.path.write_text("invalid JSON")
            return 0, ""

        with patch.object(self.experience, "run_agent", side_effect=corrupt):
            with self.assertRaises(ValueError):
                self.manager.record_stage_memory("diagnose", "session-1", {})
        self.assertEqual(json.loads(self.manager.path.read_text()), original)

    def test_legacy_migration_preserves_evaluations(self):
        """Old attempt history survives the first new stage append."""
        legacy = [{"run_id": "old-run", "attempt_id": "attempt-0", "status": "promoted",
                   "experience_session_id": "old-session", "evaluations": {"candidate": "eval-old"},
                   "evidence": {"report": "old-report.json"}, "experience": "Keep the measured result"}]
        self.manager.path.write_text(json.dumps(legacy))
        with patch.object(self.experience, "run_agent", side_effect=self._extract):
            self.manager.record_stage_memory("diagnose", "new-session", {})
        document = json.loads(self.manager.path.read_text())
        self.assertEqual(document["memories"][0]["stage"], "attempt")
        self.assertEqual(document["memories"][0]["experience"], legacy[0]["experience"])
        self.assertEqual(document["memories"][0]["evidence"]["evaluations"], legacy[0]["evaluations"])
        self.assertEqual(document["context"]["environment"], "unknown")

    def test_preparation_memories_receive_run_identity(self):
        """Preparation memories created before Co-RSI Run creation are bound later."""
        manager = self.experience.ExperienceManager(None, self.output)
        with patch.object(self.experience, "run_agent", side_effect=self._extract):
            manager.record_stage_memory("prepare_model_analysis", "prepare-session", {"duration_s": 1})
        self.experience.ExperienceManager.bind_run_id(self.output, "run-bound")
        document = json.loads(manager.path.read_text())
        self.assertEqual(document["memories"][0]["run_id"], "run-bound")

    def test_prompt_preserves_goal_protocol(self):
        """Migrated prompts retain the current native Goal and output protocol."""
        goal, prompt, outputs = self.prompts.render_prompt(
            user="", role="performance_experience", context="stage evidence", workspace=self.output,
            archive=self.output / "chat/experience/session-1", variables={"experience": []})
        self.assertTrue(goal)
        self.assertIn("Goal", goal)
        self.assertEqual(outputs[0].checks, ("experience_history",))
        self.assertIn("memories", outputs[0].description)
        self.assertTrue(hasattr(self.agent, "CodexSession"))

    def test_all_role_templates_render_with_stage_history(self):
        """All preparation and performance roles retain the current prompt protocol."""
        for path in (ROOT / "prompts").glob("*.md"):
            if path.stem in ("common", "long_term_experience"):
                continue
            with self.subTest(role=path.stem):
                goal, prompt, outputs = self.prompts.render_prompt(
                    user="", role=path.stem, context="current evidence", workspace=self.output,
                    archive=self.output / "chat" / path.stem / "session",
                    variables={"experience": [{"stage": "diagnose", "experience": "history-marker"}],
                               "OPTIMIZATION_POLICY": "Use the current task policy."})
                self.assertTrue(goal)
                self.assertIn("history-marker", prompt)
                self.assertIsInstance(outputs, list)

    def test_agent_cannot_change_program_owned_metadata(self):
        """Stage identity changes are rejected and the original history is restored."""
        original = json.loads(self.manager.path.read_text())

        def change_stage(workspace, prompt, **options):
            self._extract(workspace, prompt, **options)
            document = json.loads(self.manager.path.read_text())
            document["memories"][-1]["stage"] = "optimize"
            self.manager.path.write_text(json.dumps(document))
            return 0, ""

        with patch.object(self.experience, "run_agent", side_effect=change_stage):
            with self.assertRaisesRegex(ValueError, "fixed stage metadata"):
                self.manager.record_stage_memory("diagnose", "session-1", {})
        self.assertEqual(json.loads(self.manager.path.read_text()), original)

    def _runtime(self):
        """Build a runtime wrapper with mocked operators and real progress logging."""
        runtime = object.__new__(self.runtime.PerformanceRuntime)
        runtime.runtime = Mock()
        runtime.progress = self.log.Progress(self.output)
        runtime.experience = Mock()
        runtime.experience.operator_session.return_value = "session-1"
        runtime.user_prompt = ""
        return runtime

    def test_memory_failure_preserves_operator_outcome(self):
        """Memory extraction cannot mask an operator exception or success."""
        for fail in (False, True):
            with self.subTest(stage_fails=fail):
                original_error = ValueError("operator failed")
                runtime = self._runtime()
                runtime.runtime.call.side_effect = original_error if fail else None
                runtime.runtime.call.return_value = {"snapshot_id": "candidate"}
                runtime.experience.record_stage_memory.side_effect = ValueError("memory unavailable")
                operator = types.SimpleNamespace(stage="optimize")
                inputs = {"attempt": "attempt-0", "parent": "parent"}
                if fail:
                    with self.assertRaises(ValueError) as caught:
                        runtime._run_agent(operator, inputs, "attempt-0:optimize")
                    self.assertIs(caught.exception, original_error)
                else:
                    result = runtime._run_agent(operator, inputs, "attempt-0:optimize")
                    self.assertEqual(result, {"snapshot_id": "candidate"})

    def test_diagnose_memory_accepts_diagnosis_report(self):
        """DiagnosisReport is not a mapping and still records completed memory."""
        runtime = self._runtime()
        diagnosis = types.SimpleNamespace(parent_snapshot_id="parent", summary="diagnosis")
        runtime.runtime.call.return_value = diagnosis
        operator = types.SimpleNamespace(stage="diagnose")
        inputs = {"attempt": "attempt-0", "parent": "parent"}
        result = runtime._run_agent(operator, inputs, "attempt-0:diagnose")
        self.assertIs(result, diagnosis)
        call = runtime.experience.record_stage_memory.call_args
        self.assertEqual(call.args[:2], ("diagnose", "session-1"))
        fields = call.args[2]
        self.assertEqual(fields["status"], "completed")
        self.assertEqual(fields["attempt_id"], "attempt-0")
        self.assertEqual(fields["parent_id"], "parent")
        self.assertIsNone(fields["candidate_id"])

    def test_evaluation_memory_uses_null_session_and_evaluation_identity(self):
        """Pure evaluation memory retains the formal report identity."""
        runtime = self._runtime()
        report = {"evaluation_id": "attempt-0:candidate-val", "snapshot_id": "candidate",
                  "metrics": {"mfu_percent": 30}, "complete": True, "valid": 1, "planned": 1}
        runtime._record_evaluation_memory("val", report, {"duration_s": 2},
                                          attempt_id="attempt-0", parent_id="parent")
        call = runtime.experience.record_stage_memory.call_args
        self.assertEqual(call.args[:2], ("val", None))
        self.assertEqual(call.args[2]["evaluation_id"], report["evaluation_id"])
        self.assertEqual(call.args[2]["candidate_id"], "candidate")

    def test_filtered_and_successful_baseline_repairs_keep_correct_status(self):
        """Baseline filter rejection and successful mutation have distinct memory status."""
        for accepted in (False, True):
            with self.subTest(accepted=accepted):
                runtime = self._runtime()
                runtime.runtime.call.side_effect = [
                    {"snapshot_id": "candidate"}, types.SimpleNamespace(accepted=accepted, reason="filter result")]
                with patch.object(self.runtime, "evaluation_fields", return_value={"execution_id": None}):
                    with patch.object(self.runtime, "evaluation_failure", return_value="failed"):
                        result = runtime._repair_baseline(
                            "repair-0", {"snapshot_id": "parent", "evaluation_id": "baseline"}, None)
                fields = runtime.experience.record_stage_memory.call_args.args[2]
                self.assertEqual(fields["status"], "completed" if accepted else "failed")
                self.assertEqual(result, "candidate" if accepted else None)

    def test_rejected_repair_memory_is_failed(self):
        """Repair status survives context exit and repair IDs can be logged."""
        runtime = self._runtime()
        runtime.runtime.call.return_value = {"snapshot_id": None}
        with patch.object(self.runtime, "evaluation_fields", return_value={"execution_id": None}):
            with patch.object(self.runtime, "evaluation_failure", return_value="failed"):
                result = runtime._repair_baseline(
                    "repair-0", {"snapshot_id": "parent", "evaluation_id": "baseline"}, None)
        self.assertIsNone(result)
        fields = runtime.experience.record_stage_memory.call_args.args[2]
        self.assertEqual(fields["status"], "failed")
        self.assertEqual(self.log.attempt_number("repair-0"), 0)


if __name__ == "__main__":
    unittest.main()
