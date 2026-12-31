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

"""Regression tests for batch memory with external runtime dependencies mocked."""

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
    """Test batch extraction, recovery, provenance and legacy compatibility."""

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
        disabled = patch.object(self.experience.LongTermMemory, "from_environment", return_value=None)
        disabled.start()
        self.addCleanup(disabled.stop)

    def _extract(self, workspace, prompt, **options):
        """Simulate an independent extractor returning knowledge only."""
        payload = json.loads(prompt)
        path = Path(payload["candidate_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({key: "Evidence-limited observation" for key in self.checks.EXPERIENCE_FIELDS}))
        return 0, ""

    def _rows(self):
        """Read the published short-term records through their production validator."""
        return self.checks.load_experience(self.output)

    def test_prepare_has_one_extraction_for_four_stages(self):
        """Stage facts are cheap; preparation produces exactly one aggregate."""
        with patch.object(self.experience, "run_agent", side_effect=self._extract) as agent:
            for stage in self.checks.PREPARATION_MEMORY_STAGES:
                self.manager.record_stage_evidence(stage, stage + "-session", {"status": "completed"})
            self.assertEqual(agent.call_count, 0)
            self.manager.summarize_batch("prepare", {"status": "completed"})
            self.manager.summarize_batch("prepare", {"status": "completed"})
        self.assertEqual(agent.call_count, 1)
        self.assertEqual(len(self._rows()), 1)
        self.assertEqual(len(self._rows()[0]["sources"]), 4)
        self.assertEqual(self._rows()[0]["type"], "prepare")
        state = json.loads((self.output / "memory-batches/prepare-prepare.json").read_text())
        self.assertEqual(state["state"], "available")

    def test_each_attempt_is_one_memory_including_rejected_attempts(self):
        """Each terminal attempt creates one record rather than one per stage."""
        with patch.object(self.experience, "run_agent", side_effect=self._extract) as agent:
            self.manager.summarize_batch("prepare", {"status": "completed"})
            for index, status in enumerate(("promoted", "rejected_filter", "no_change", "failed")):
                attempt = f"attempt-{index}"
                for stage in ("train", "diagnose", "optimize", "val"):
                    self.manager.record_stage_evidence(stage, None, {
                        "status": "completed", "attempt_id": attempt, "evaluation_id": f"{attempt}:{stage}",
                    })
                self.manager.summarize({"attempt_id": attempt, "status": status}, "")
        self.assertEqual(agent.call_count, 5)
        self.assertEqual([row["type"] for row in self._rows()], ["prepare"] + ["attempt"] * 4)
        self.assertEqual(self._rows()[-1]["status"], "failed")
        self.assertEqual(len(self._rows()[-1]["sources"]), 4)

    def test_failed_extraction_can_retry_frozen_input_once(self):
        """Unsuccessful extraction preserves history and retry uses the frozen sources."""
        self.manager.record_stage_evidence("prepare_model_analysis", "first", {"status": "failed"})
        with patch.object(self.experience, "run_agent", return_value=(1, "failed")):
            self.manager.summarize_batch("prepare", {"status": "failed"})
        self.assertEqual(self._rows(), [])
        self.manager.record_stage_evidence("prepare_model_analysis", "later", {"status": "completed"})
        with patch.object(self.experience, "run_agent", side_effect=self._extract) as agent:
            self.manager.retry_pending()
            self.manager.retry_pending()
        self.assertEqual(agent.call_count, 1)
        self.assertEqual([row["session_id"] for row in self._rows()[0]["sources"]], ["first"])
        self.assertEqual(self._rows()[0]["status"], "failed")

    def test_completed_resume_replaces_partial_prepare_memory(self):
        """A prepare memory created before interruption is refreshed after resume."""
        with patch.object(self.experience, "run_agent", side_effect=self._extract) as agent:
            self.manager.record_stage_evidence("prepare_model_analysis", "analysis", {"status": "completed"})
            self.manager.summarize_batch("prepare", {"status": "failed"})
            self.manager.record_stage_evidence("prepare_model_integration", "integration", {"status": "completed"})
            self.manager.summarize_batch("prepare", {"status": "completed"})
        self.assertEqual(agent.call_count, 2)
        records = self._rows()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["status"], "completed")
        self.assertEqual([item["stage"] for item in records[0]["sources"]],
                         ["prepare_model_analysis", "prepare_model_integration"])

    def test_candidate_metadata_is_rejected_without_overwriting_history(self):
        """Agent-supplied identity fields are forbidden and existing memory remains valid."""
        with patch.object(self.experience, "run_agent", side_effect=self._extract):
            self.manager.summarize_batch("prepare", {"status": "completed"})
        original = self.manager.path.read_bytes()

        def corrupt(workspace, prompt, **options):
            self._extract(workspace, prompt, **options)
            path = Path(json.loads(prompt)["candidate_path"])
            candidate = json.loads(path.read_text())
            candidate["status"] = "promoted"
            path.write_text(json.dumps(candidate))
            return 0, ""

        with patch.object(self.experience, "run_agent", side_effect=corrupt):
            self.manager.summarize_batch("attempt", {"attempt_id": "attempt-0", "status": "failed"})
        self.assertEqual(self.manager.path.read_bytes(), original)
        self.assertEqual(len(self._rows()), 1)

    def test_atomic_commit_failure_keeps_history_and_can_retry(self):
        """A failed final replace cannot lose earlier successful memories."""
        original_write = self.experience.write_readable_json

        def failing_write(path, value):
            if path == self.manager.path and value.get("memories"):
                raise OSError("write failed")
            original_write(path, value)

        with patch.object(self.experience, "run_agent", side_effect=self._extract):
            with patch.object(self.experience, "write_readable_json", side_effect=failing_write):
                self.manager.summarize_batch("prepare", {"status": "completed"})
            self.assertEqual(self._rows(), [])
            self.manager.retry_pending()
        self.assertEqual(len(self._rows()), 1)

    def test_missing_commit_acknowledgement_is_reconciled(self):
        """Recovery repairs the batch status after successful publication."""
        with patch.object(self.experience, "run_agent", side_effect=self._extract):
            self.manager.summarize_batch("prepare", {"status": "completed"})
        path = self.output / "memory-batches/prepare-prepare.json"
        state = json.loads(path.read_text())
        state["state"] = "pending"
        path.write_text(json.dumps(state))
        with patch.object(self.experience, "run_agent") as agent:
            self.manager.retry_pending()
        agent.assert_not_called()
        self.assertEqual(json.loads(path.read_text())["state"], "available")

    def test_full_history_loading_and_prepare_artifact_boundary(self):
        """Search gets all completed history, preparation uses artifacts, repair excludes attempts."""
        with patch.object(self.experience, "run_agent", side_effect=self._extract):
            for kind, event in [
                ("prepare", {"status": "failed"}),
                ("repair", {"attempt_id": "repair-0", "status": "failed"}),
                ("attempt", {"attempt_id": "attempt-0", "status": "promoted"}),
                ("attempt", {"attempt_id": "attempt-1", "status": "rejected_gate"}),
            ]:
                self.manager.summarize_batch(kind, event)
        history = self._rows()
        self.assertEqual(self.checks.load_stage_experience(self.output, "prepare_model_analysis"), [])
        self.assertEqual(self.checks.load_stage_experience(self.output, "baseline_repair"), history[:2])
        for stage in ("diagnose", "optimize", "experience"):
            self.assertEqual(self.checks.load_stage_experience(self.output, stage), history)

    def test_legacy_attempt_and_stage_records_are_preserved(self):
        """Legacy records are carried forward without manufacturing aggregate knowledge."""
        legacy = [{"run_id": "old-run", "attempt_id": "attempt-0", "status": "promoted",
                   "experience_session_id": "old-session", "evaluations": {"candidate": "eval-old"},
                   "evidence": {"report": "old.json"}, "experience": "Original experience"}]
        self.manager.path.write_text(json.dumps(legacy))
        with patch.object(self.experience, "run_agent", side_effect=self._extract):
            self.manager.summarize_batch("prepare", {"status": "completed"})
        history = self._rows()
        self.assertEqual(history[0]["stage"], "attempt")
        self.assertNotIn("memory_id", history[0])
        self.assertEqual(history[0]["experience"], "Original experience")
        self.assertEqual(history[0]["evidence"]["evaluations"], {"candidate": "eval-old"})
        self.assertEqual(history[1]["type"], "prepare")
        document = json.loads(self.manager.path.read_text())
        self.assertEqual(document["schema_version"], 2)
        self.assertEqual(self.checks.load_stage_experience(self.output, "optimize"), history)

    def test_batch_and_legacy_records_archive_and_supply_long_term_sources(self):
        """The long-term store accepts v2 batches and retains stable batch provenance."""
        with patch.object(self.experience, "run_agent", side_effect=self._extract):
            self.manager.summarize_batch("prepare", {"status": "completed"})
        store = self.experience.LongTermMemory(self.output / "long-term")
        archived = store.archive_experiment(self.manager.path)
        document = json.loads(Path(archived["snapshot"]).read_text())
        sources = store.source_record_ids(document, archived["experiment_id"])
        self.assertEqual(len(sources), 1)
        self.assertIn(":batch:", next(iter(sources)))
        self.assertEqual(len(document["memories"]), 1)

    def test_feedback_uses_actually_injected_memory_context(self):
        """Do not replace stage-time references with a later retrieval."""
        chat = self.output / "chat/diagnose/business-session"
        chat.mkdir(parents=True)
        lesson = {"id": "used-lesson", "version": 3}
        (chat / "memory-context.json").write_text(json.dumps({"long_term": [lesson]}))
        self.manager.record_stage_evidence("diagnose", "business-session",
                                          {"attempt_id": "attempt-0", "status": "completed"})
        with patch.object(self.experience, "run_agent", side_effect=self._extract) as agent:
            self.manager.summarize_batch("attempt", {"attempt_id": "attempt-0", "status": "failed"})
        context = agent.call_args.kwargs["variables"]["experience"]
        self.assertEqual(context["long_term"], [lesson])

    def test_stage_context_records_long_term_usage_and_result_impact(self):
        """Stage context keeps only usage claims for lessons injected in that stage."""
        chat = self.output / "chat/diagnose/usage-session"
        chat.mkdir(parents=True)
        lesson = {"id": "lesson-a", "version": 2, "problem": "slow communication"}
        context = {
            "short_term": [], "long_term": [lesson], "long_term_status": "available",
            "long_term_usage": [{
                "lesson_id": "lesson-a", "lesson_version": 2, "used": True,
                "usage": "优先检查通信重叠路径。", "impact": "诊断将通信开销列为第一优先级。",
            }],
            "long_term_summary": "采用了通信重叠经验。",
            "long_term_result_impact": "缩小了诊断范围。",
        }
        (chat / "memory-context.json").write_text(json.dumps(context), encoding="utf-8")
        self.manager.record_stage_evidence("diagnose", "usage-session", {
            "attempt_id": "attempt-0", "status": "completed", "result_summary": "diagnosis ready",
        })
        saved = json.loads((chat / "memory-context.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["long_term_usage"][0]["lesson_id"], "lesson-a")
        self.assertEqual(saved["long_term_usage_status"], "reported")
        self.assertEqual(saved["long_term_result_impact"], "缩小了诊断范围。")
        self.assertEqual(saved["stage_result"]["status"], "completed")

    def test_stage_context_rejects_usage_claim_for_uninjected_lesson(self):
        """Agent claims outside the injected retrieval are excluded from the context."""
        chat = self.output / "chat/optimize/invalid-usage"
        chat.mkdir(parents=True)
        (chat / "memory-context.json").write_text(json.dumps({
            "short_term": [], "long_term": [{"id": "lesson-a", "version": 1}],
            "long_term_usage": [{
                "lesson_id": "other", "lesson_version": 4, "used": True,
                "usage": "invented", "impact": "invented",
            }],
        }), encoding="utf-8")
        self.manager.record_stage_evidence("optimize", "invalid-usage", {"status": "failed"})
        saved = json.loads((chat / "memory-context.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["long_term_usage_status"], "invalid")
        self.assertEqual(saved["long_term_usage"][0]["lesson_id"], "lesson-a")
        self.assertFalse(saved["long_term_usage"][0]["used"])

    def test_evaluation_context_is_created_without_long_term_memories(self):
        """Non-agent stages still leave an auditable memory context file."""
        self.manager.record_stage_evidence("val", None, {
            "evaluation_id": "attempt-0:candidate-val", "status": "failed",
        })
        path = self.output / "memory-context/val/attempt-0_candidate-val/memory-context.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(saved["long_term_usage"], [])
        self.assertEqual(saved["long_term_usage_status"], "empty")
        self.assertIn("没有影响", saved["long_term_result_impact"])

    def test_progress_resume_uses_latest_run_and_completed_stage(self):
        """Resume opens an existing log and only completed stages are skipped."""
        path = self.output / "progress.jsonl"
        path.write_text("\n".join([
            json.dumps({"stage": "prepare_model_analysis", "status": "completed", "run_id": "run-1"}),
            json.dumps({"stage": "prepare_model_integration", "status": "started", "run_id": "run-1"}),
            json.dumps({"stage": "prepare_model_integration", "status": "failed", "run_id": "run-1"}),
            json.dumps({"stage": "search", "status": "started", "run_id": "run-2"}),
        ]) + "\n", encoding="utf-8")
        progress = self.log.Progress.resume(self.output)
        self.assertEqual(progress.run_id, "run-2")
        self.assertTrue(progress.stage_completed("prepare_model_analysis"))
        self.assertFalse(progress.stage_completed("prepare_model_integration"))

    def test_task_resume_flag_is_not_forwarded_to_adapter_inputs(self):
        """The resume control belongs to the launcher, not the benchmark contract."""
        task_module = _load("co_rsi_task", ROOT / "task.py")
        model = self.output / "model"
        source = self.output / "source"
        model.mkdir()
        source.mkdir()
        task = task_module.OptimizationTask.parse([
            "--model-dir", str(model), "--source-root", str(source), "--output", str(self.output / "run"),
            "--gbs", "1", "--mbs", "1", "--seq", "1", "--time-budget-minutes", "1", "--resume",
        ])
        self.assertTrue(task.resume)
        self.assertNotIn("resume", task.inputs)

    def test_task_allows_agent_selected_gbs_and_mbs(self):
        """GBS and MBS may be omitted together while sequence length stays required."""
        task_module = _load("co_rsi_task", ROOT / "task.py")
        model = self.output / "model-auto"
        source = self.output / "source-auto"
        model.mkdir()
        source.mkdir()
        task = task_module.OptimizationTask.parse([
            "--model-dir", str(model), "--source-root", str(source), "--output", str(self.output / "run-auto"),
            "--time-budget-minutes", "1",
        ])
        self.assertIsNone(task.gbs)
        self.assertIsNone(task.mbs)
        self.assertIsNone(task.seq)

    def test_task_rejects_only_one_agent_selected_batch_size(self):
        """A partially specified batch size is ambiguous and must fail early."""
        task_module = _load("co_rsi_task", ROOT / "task.py")
        model = self.output / "model-partial"
        source = self.output / "source-partial"
        model.mkdir()
        source.mkdir()
        with self.assertRaises(SystemExit):
            task_module.OptimizationTask.parse([
                "--model-dir", str(model), "--source-root", str(source),
                "--output", str(self.output / "run-partial"), "--gbs", "8", "--seq", "4096",
                "--time-budget-minutes", "1",
            ])

    def test_parallel_config_requires_agent_batch_size_when_task_omits_it(self):
        """The prepare artifact must contain the Agent's workload selection."""
        content = json.dumps({"world_size": 8, "allocator_conf": "", "gbs": 32, "mbs": 4, "seq": 4096}).encode()
        self.checks.parallel_config(content, self.output, {"task": {"gbs": None, "mbs": None, "seq": None}})
        with self.assertRaises(ValueError):
            self.checks.parallel_config(
                json.dumps({"world_size": 8, "allocator_conf": "", "seq": 4096}).encode(),
                self.output, {"task": {"gbs": None, "mbs": None, "seq": None}},
            )

    def test_goal_protocol_and_candidate_schema(self):
        """All roles render with the native Goal protocol and batch candidates are checked."""
        for path in (ROOT / "prompts").glob("*.md"):
            if path.stem == "common":
                continue
            with self.subTest(role=path.stem):
                goal, prompt, outputs = self.prompts.render_prompt(
                    user="", role=path.stem, context="current evidence", workspace=self.output,
                    archive=self.output / "chat" / path.stem / "session",
                    variables={"experience": {"short_term": [], "long_term": []},
                               "OPTIMIZATION_POLICY": "Current policy"})
                self.assertTrue(goal)
                self.assertTrue(prompt)
        _, _, outputs = self.prompts.render_prompt(
            user="", role="performance_experience", context="{}", workspace=self.output,
            archive=self.output / "memory-extraction")
        self.assertEqual(outputs[0].scope, "session")
        self.assertEqual(outputs[0].checks, ("batch_knowledge",))
        with self.assertRaises(ValueError):
            self.checks.batch_knowledge(b'{"reference":"missing fields"}', self.output)

    def test_curator_feedback_source_mismatch_retries_before_archive(self):
        """Injected-lesson provenance is checked in run_agent and a bad Curator output is retried."""
        injected = [
            {"lesson_id": "lesson-a", "lesson_version": 1, "source_record_id": "source-a", "stage": "prepare"},
            {"lesson_id": "lesson-b", "lesson_version": 1, "source_record_id": "source-b", "stage": "prepare"},
        ]
        wrong = {
            "operations": [{"type": "NOOP", "candidate_index": 0, "reason": "No new evidence."}],
            "feedback": [{
                "lesson_id": "lesson-a", "lesson_version": 1, "source_record_id": "source-b",
                "outcome": "neutral", "reason": "The lesson did not affect the result.",
            }],
        }
        correct = {**wrong, "feedback": [{**wrong["feedback"][0], "source_record_id": "source-a"}]}
        archive = self.output / "curation"
        attempts = []

        def write_curation(workspace, session_archive, objective, prompt, timeout):
            attempts.append(str(session_archive))
            outputs = session_archive / "outputs"
            outputs.mkdir(parents=True, exist_ok=True)
            result = wrong if len(attempts) == 1 else correct
            (outputs / "curation.json").write_text(json.dumps(result), encoding="utf-8")
            return 0

        with patch.object(self.agent, "run_codex_goal", side_effect=write_curation):
            exit_code, reason = self.agent.run_agent(
                self.output, json.dumps({"injected_lessons": injected}), archive=archive,
                role="long_term_curator", timeout=None,
                variables={"experience": [], "OPTIMIZATION_POLICY": "Current policy"},
                check_context={"injected_lessons": injected},
            )

        self.assertEqual(exit_code, 0, reason)
        self.assertEqual(len(attempts), 2)
        failures = json.loads((archive / "failures.json").read_text(encoding="utf-8"))
        self.assertIn("was not injected for lesson 'lesson-a'", failures[0]["errors"][0])
        self.assertEqual(json.loads((archive / "outputs/curation.json").read_text(encoding="utf-8")), correct)

    def _runtime(self):
        """Build a runtime with external operators mocked and real stage evidence."""
        runtime = object.__new__(self.runtime.PerformanceRuntime)
        runtime.runtime = Mock()
        runtime.progress = self.log.Progress(self.output)
        runtime.experience = self.manager
        runtime.user_prompt = ""
        return runtime

    def test_agent_stages_keep_results_and_never_extract(self):
        """Normal, failed and interrupted operators retain facts without memory Agent calls."""
        for failure in (None, ValueError("operator failure"), KeyboardInterrupt()):
            with self.subTest(failure=type(failure).__name__):
                runtime = self._runtime()
                runtime.runtime.call.side_effect = failure
                runtime.runtime.call.return_value = {"snapshot_id": "candidate"}
                with patch.object(self.manager, "operator_session", return_value="session-1"):
                    with patch.object(self.experience, "run_agent") as extractor:
                        operator = types.SimpleNamespace(stage="optimize")
                        inputs = {"attempt": "attempt-0", "parent": "parent"}
                        if failure:
                            with self.assertRaises(type(failure)):
                                runtime._run_agent(operator, inputs, "attempt-0:optimize")
                        else:
                            self.assertEqual(runtime._run_agent(operator, inputs, "attempt-0:optimize"),
                                             {"snapshot_id": "candidate"})
                extractor.assert_not_called()
                self.assertEqual(self._rows(), [])
        facts = json.loads((self.output / "memory-stages.json").read_text())
        self.assertEqual(facts[-1]["status"], "stopped")

    def test_evaluation_keeps_formal_report_without_extraction(self):
        """Evaluation facts and persisted reports feed the eventual batch."""
        runtime = self._runtime()
        report = {"evaluation_id": "attempt-0:candidate-val", "snapshot_id": "candidate",
                  "metrics": {"mfu_percent": 30}, "complete": True, "valid": 1, "planned": 1}
        with patch.object(self.experience, "run_agent") as extractor:
            runtime._record_evaluation_memory("val", report, {"duration_s": 2},
                                             attempt_id="attempt-0", parent_id="parent")
        extractor.assert_not_called()
        self.assertEqual(self._rows(), [])
        facts = json.loads((self.output / "memory-stages.json").read_text())
        self.assertIsNone(facts[0]["session_id"])
        self.assertEqual(json.loads(Path(facts[0]["evidence"]["report"]).read_text()), report)

    def test_binding_run_does_not_change_stable_batch_identity(self):
        """Prepare can be summarized before Run creation and bound afterwards."""
        manager = self.experience.ExperienceManager(None, self.output)
        with patch.object(self.experience, "run_agent", side_effect=self._extract):
            manager.summarize_batch("prepare", {"status": "completed"})
        memory_id = self._rows()[0]["memory_id"]
        self.experience.ExperienceManager.bind_run_id(self.output, "new-run")
        self.assertEqual(self._rows()[0]["run_id"], "new-run")
        self.assertEqual(self._rows()[0]["memory_id"], memory_id)

    def test_model_context_exposes_family_architecture_and_explicit_size_suffix(self):
        """Structured model fields let retrieval compare family independently from model size."""
        model_dir = self.output / "SmolLM2-1.7B"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({
            "model_type": "smollm", "architectures": ["SmolLM2ForCausalLM"], "hidden_size": 2048,
            "intermediate_size": 8192, "num_hidden_layers": 24, "num_attention_heads": 16,
            "num_key_value_heads": 4, "hidden_act": "silu",
        }), encoding="utf-8")
        experiment_output = self.output / "run-output"
        experiment_output.mkdir()

        self.experience.ExperienceManager.initialize(experiment_output, {"model_dir": str(model_dir)})
        context = json.loads((experiment_output / "experience.json").read_text(encoding="utf-8"))["context"]

        self.assertEqual(context["model"]["family"], "smollm")
        self.assertEqual(context["model"]["architecture"], "SmolLM2ForCausalLM")
        self.assertEqual(context["model"]["parameter_scale"], {"label": "1.7B", "parameters": 1700000000})
        self.assertEqual(context["model"]["structure"]["attention_type"], "gqa")
        self.assertEqual(context["model"]["structure"]["hidden_size"], 2048)


if __name__ == "__main__":
    unittest.main()
