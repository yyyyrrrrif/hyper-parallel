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
"""Gate model-performance work on the hf-model-integration stage machine.

The stage machine is the single entry for model performance tasks. This
script makes the entry deterministic: S4 performance work requires persisted
S0-S3 artifacts with a PASS status, and S5 requires S0-S4. Missing evidence is
reported as the current stage instead of silently starting an optimization.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Optional, Sequence

import yaml


SCHEMA = "hp-model-performance-intake/v1"
INTAKE_FILE = "intake.yaml"
STAGES = ("S0", "S1", "S2", "S3", "S4", "S5", "S6")
PERFORMANCE_STAGE = "S4"
DEFAULT_ARTIFACTS = {
    "S0": "S0/migration-spec.md",
    "S1": "S1/recipe-and-layout-pin.md",
    "S2": "S2/parity-report.md",
    "S3": "S3/equivalence-matrix.md",
    "S4": "S4/profile-and-candidates.md",
    "S5": "S5/acceptance-report.md",
    "S6": "S6/formal-verification.md",
}


class IntakeError(ValueError):
    """Raised when the intake manifest is malformed or cannot be evaluated."""


def _stage_index(stage: str) -> int:
    """Return the zero-based position of one stage name."""
    if stage not in STAGES:
        raise IntakeError(
            f"stage must be one of {', '.join(STAGES)}, got {stage!r}"
        )
    return STAGES.index(stage)


def _mapping(value: Any, name: str) -> dict[str, Any]:
    """Require a mapping where the manifest schema expects one."""
    if not isinstance(value, dict):
        raise IntakeError(f"{name} must be a mapping")
    return value


def load_intake(run_dir: Path) -> dict[str, Any]:
    """Load and validate ``intake.yaml`` from one run directory."""
    intake_path = run_dir / INTAKE_FILE
    if not intake_path.is_file():
        raise FileNotFoundError(intake_path)
    try:
        payload = yaml.safe_load(intake_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise IntakeError(f"cannot read {intake_path}: {exc}") from exc
    intake = _mapping(payload, "intake.yaml")
    if intake.get("schema") != SCHEMA:
        raise IntakeError(
            f"intake schema must be {SCHEMA!r}, got {intake.get('schema')!r}"
        )
    artifacts = _mapping(intake.get("artifacts"), "artifacts")
    for stage, entry in artifacts.items():
        _stage_index(stage)
        entry_map = _mapping(entry, f"artifacts.{stage}")
        path = entry_map.get("path")
        if not isinstance(path, str) or not path.strip():
            raise IntakeError(f"artifacts.{stage}.path must be a non-empty string")
        status = entry_map.get("status", "PENDING")
        if not isinstance(status, str) or not status.strip():
            raise IntakeError(f"artifacts.{stage}.status must be a non-empty string")
    return intake


def _artifact_state(run_dir: Path, entry: dict[str, Any]) -> dict[str, Any]:
    """Resolve one artifact path and report whether it is a PASS evidence file."""
    artifact_path = Path(entry["path"]).expanduser()
    if not artifact_path.is_absolute():
        artifact_path = run_dir / artifact_path
    status = str(entry.get("status", "PENDING")).upper()
    return {
        "path": str(artifact_path),
        "exists": artifact_path.exists(),
        "status": status,
        "complete": artifact_path.exists() and status == "PASS",
    }


def evaluate(run_dir: Path, requested_stage: str = PERFORMANCE_STAGE) -> dict[str, Any]:
    """Evaluate whether the requested stage has all prerequisite evidence.

    A missing intake file is a blocked entry, not an internal error. This keeps
    the caller's failure actionable: initialize the run directory and complete
    the first missing stage before starting performance work.
    """
    run_dir = run_dir.expanduser().resolve()
    requested_index = _stage_index(requested_stage)
    try:
        intake = load_intake(run_dir)
    except FileNotFoundError:
        return {
            "schema": SCHEMA,
            "run_dir": str(run_dir),
            "requested_stage": requested_stage,
            "current_stage": "S0",
            "allowed": False,
            "missing": ["INTAKE"],
            "artifacts": {},
        }

    artifacts = _mapping(intake.get("artifacts"), "artifacts")
    states: dict[str, dict[str, Any]] = {}
    for stage in STAGES:
        entry = artifacts.get(stage)
        states[stage] = (
            _artifact_state(run_dir, _mapping(entry, f"artifacts.{stage}"))
            if entry is not None
            else {"path": "", "exists": False, "status": "MISSING", "complete": False}
        )

    required = list(STAGES[:requested_index])
    missing = [stage for stage in required if not states[stage]["complete"]]
    current_stage = next(
        (stage for stage in STAGES if not states[stage]["complete"]), "COMPLETE"
    )
    return {
        "schema": SCHEMA,
        "run_dir": str(run_dir),
        "requested_stage": requested_stage,
        "current_stage": current_stage,
        "allowed": not missing,
        "missing": missing,
        "artifacts": states,
    }


def _intake_payload(model_id: str, objective: str) -> dict[str, Any]:
    """Build the starter manifest written by ``init``."""
    return {
        "schema": SCHEMA,
        "task_kind": "model_performance",
        "model_id": model_id,
        "objective": objective,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "artifacts": {
            stage: {"path": DEFAULT_ARTIFACTS[stage], "status": "PENDING"}
            for stage in STAGES
        },
    }


def command_init(args: argparse.Namespace) -> int:
    """Create a run directory and a PENDING intake manifest."""
    run_dir = Path(args.run_dir).expanduser().resolve()
    intake_path = run_dir / INTAKE_FILE
    if intake_path.exists():
        raise IntakeError(
            f"{intake_path} already exists; use a new run directory for a new series"
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    intake_path.write_text(
        yaml.safe_dump(
            _intake_payload(args.model_id, args.objective),
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    print(str(intake_path), flush=True)
    return 0


def command_check(args: argparse.Namespace) -> int:
    """Print the gate decision and return the process status."""
    result = evaluate(Path(args.run_dir), args.stage)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    if not result["allowed"]:
        missing = ", ".join(result["missing"])
        print(
            f"[intake-gate] BLOCKED: {result['requested_stage']} requires "
            f"completed prerequisites; missing={missing}",
            file=sys.stderr,
            flush=True,
        )
        return 2
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Gate model-performance work on S0-S6 evidence."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser(
        "init", help="create a run directory and intake.yaml"
    )
    init_parser.add_argument("--run-dir", required=True)
    init_parser.add_argument("--model-id", default="")
    init_parser.add_argument("--objective", required=True)
    init_parser.set_defaults(handler=command_init)

    check_parser = subparsers.add_parser(
        "check", help="check whether a requested stage is allowed"
    )
    check_parser.add_argument("--run-dir", required=True)
    check_parser.add_argument("--stage", default=PERFORMANCE_STAGE)
    check_parser.set_defaults(handler=command_check)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the intake gate command line."""
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except IntakeError as exc:
        print(f"[intake-gate] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
