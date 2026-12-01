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
"""The model-performance intake gate blocks work without persisted stage evidence."""

import importlib.util
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from tests.common.mark_utils import arg_mark


_SCRIPT = (Path(__file__).resolve().parents[3]
           / ".agent" / "skills" / "hf-model-integration" / "scripts"
           / "intake_gate.py")
_SPEC = importlib.util.spec_from_file_location("intake_gate", _SCRIPT)
gate = importlib.util.module_from_spec(_SPEC)
sys.modules["intake_gate"] = gate
_SPEC.loader.exec_module(gate)


class TestIntakeGate(unittest.TestCase):
    """The gate resumes at the first missing artifact and rejects future stages."""

    def _write_run(self, run_dir: Path, statuses: dict[str, str]) -> None:
        artifacts = {}
        for stage in gate.STAGES:
            status = statuses.get(stage, "PENDING")
            relative = gate.DEFAULT_ARTIFACTS[stage]
            target = run_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(f"{stage} evidence\n", encoding="utf-8")
            artifacts[stage] = {"path": relative, "status": status}
        payload = {
            "schema": gate.SCHEMA,
            "task_kind": "model_performance",
            "model_id": "fixture",
            "objective": "fixture objective",
            "artifacts": artifacts,
        }
        (run_dir / gate.INTAKE_FILE).write_text(
            yaml.safe_dump(payload, sort_keys=False), encoding="utf-8"
        )

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_init_creates_pending_manifest(self):
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            self.assertEqual(gate.main([
                "init", "--run-dir", str(run_dir),
                "--model-id", "fixture", "--objective", "optimize throughput",
            ]), 0)
            payload = yaml.safe_load((run_dir / gate.INTAKE_FILE).read_text(encoding="utf-8"))
            self.assertEqual(payload["schema"], gate.SCHEMA)
            self.assertEqual(payload["task_kind"], "model_performance")
            self.assertTrue(payload["artifacts"])
            self.assertEqual(
                {entry["status"] for entry in payload["artifacts"].values()},
                {"PENDING"},
            )

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_missing_intake_blocks_s4(self):
        with TemporaryDirectory() as tmp:
            result = gate.evaluate(Path(tmp), "S4")
            self.assertFalse(result["allowed"])
            self.assertEqual(result["current_stage"], "S0")
            self.assertEqual(result["missing"], ["INTAKE"])

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_s4_requires_s0_to_s3_pass(self):
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            self._write_run(run_dir, {
                "S0": "PASS", "S1": "PASS", "S2": "PASS", "S3": "PENDING",
            })
            result = gate.evaluate(run_dir, "S4")
            self.assertFalse(result["allowed"])
            self.assertEqual(result["current_stage"], "S3")
            self.assertEqual(result["missing"], ["S3"])

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_complete_s0_to_s3_allows_s4(self):
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            self._write_run(run_dir, {
                "S0": "PASS", "S1": "PASS", "S2": "PASS", "S3": "PASS",
            })
            result = gate.evaluate(run_dir, "S4")
            self.assertTrue(result["allowed"])
            self.assertEqual(result["current_stage"], "S4")
            self.assertEqual(result["missing"], [])

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_nonpass_status_cannot_satisfy_a_prerequisite(self):
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            self._write_run(run_dir, {
                "S0": "PASS", "S1": "PASS", "S2": "FAIL", "S3": "PASS",
            })
            result = gate.evaluate(run_dir, "S4")
            self.assertFalse(result["allowed"])
            self.assertEqual(result["current_stage"], "S2")
            self.assertEqual(result["missing"], ["S2"])

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_s5_requires_s4_evidence(self):
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            self._write_run(run_dir, {
                "S0": "PASS", "S1": "PASS", "S2": "PASS", "S3": "PASS",
                "S4": "PENDING",
            })
            result = gate.evaluate(run_dir, "S5")
            self.assertFalse(result["allowed"])
            self.assertEqual(result["current_stage"], "S4")
            self.assertEqual(result["missing"], ["S4"])

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_invalid_stage_is_an_input_error(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(gate.IntakeError, "stage must be"):
                gate.evaluate(Path(tmp), "S7")

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_init_refuses_to_overwrite_an_existing_series(self):
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            args = ["init", "--run-dir", str(run_dir), "--objective", "fixture"]
            self.assertEqual(gate.main(args), 0)
            self.assertEqual(gate.main(args), 1)


if __name__ == "__main__":
    unittest.main()
