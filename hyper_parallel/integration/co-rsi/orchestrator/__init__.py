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

"""串联精度准备、性能搜索和统一 Val 验收。"""

import dataclasses
import inspect
import json
import shutil
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from corsi.orchestration.context import OrchestrationContext
from corsi.run.run_format import create_run
from corsi.substrate.configuration import fields
from corsi.substrate.evaluation.evaluator import Evaluator
from corsi.substrate.storage._archive_storage import read_regular
from library.common.orchestrators.default import DefaultOrchestrator

from agent import run_agent
from config import EVALUATION_SEED
from experience import ExperienceManager
from long_term_memory import prompt_memories
from log import Progress, attempt_number
from prompts.adapter_protocol import AdapterHardware
from prompts.checks import load_stage_experience
from recipe import performance_recipe
from task import OptimizationTask
from util import json_object, passed, write_readable_json

from .runtime import VERIFIED, PerformanceRuntime


SINGLE_DEVICE = "prepare_single_device_check"
DISTRIBUTED = "prepare_distributed_check"
NORMAL_SEARCH_ENDINGS = {VERIFIED, "deadline", "attempt_limit"}
TASK_MANIFEST = "task.json"
IMMUTABLE_TASK_FIELDS = ("model_dir", "source_root", "constraints", "gbs", "mbs", "seq")


class PerformanceEvaluator(Evaluator):
    """为正式评测和评分条件提供相同的默认种子，避免覆盖 Benchmark 的固定种子。"""

    def conditions(self, split: str, *, seed: int | None = None, **options) -> dict:
        """评分条件记录实际执行使用的种子。"""
        return super().conditions(split, seed=EVALUATION_SEED if seed is None else seed, **options)

    def iterate(self, *, seed: int | None = None, **options) -> Iterator:
        """未指定评测级种子时沿用集成配置，显式传入的种子优先。"""
        return super().iterate(seed=EVALUATION_SEED if seed is None else seed, **options)


def normalize_config(config):
    """解析编排器配置，未指定 MFU 目标时仅按时间预算运行。"""
    return fields(config, {"target_mfu_percent": None})


def prepare(config, **requirements):
    """按 Co-RSI 接口返回编排配置，本流程无需额外准备资源。"""
    return normalize_config(config), {}, False


class Orchestrator(DefaultOrchestrator):
    """在精度准备和基线评测通过后执行串行搜索。"""

    def run_experiment(self, task: OptimizationTask) -> int:
        """Create or resume an experiment directory and run preparation and search."""
        started = time.monotonic()
        try:
            if task.resume:
                self._validate_resume(task)
                progress = Progress.resume(task.output)
            else:
                progress = Progress.create(task.output)
                write_readable_json(task.output / TASK_MANIFEST, task.inputs)
                ExperienceManager.initialize(task.output, task.inputs)
        except (FileExistsError, FileNotFoundError, ValueError) as error:
            print(str(error), flush=True)
            return 1
        # 准备阶段只负责模型适配和精度，性能目标留给后续搜索。
        context = task.context
        context.pop("target_mfu_percent")
        preparation = Preparation(context, progress, partial(task.remaining, started), task.constraints)

        try:
            with progress.stage("task", task=task.inputs, runtime=context["runtime"]) as outcome:
                evaluation = preparation.prepare_evaluation_settings(task.source_root)
                remaining = preparation.remaining()
                if remaining == 0:
                    raise TimeoutError("Time budget exhausted before search started")
                run_task = replace(
                    task, gbs=evaluation["gbs"], mbs=evaluation["mbs"], seq=evaluation["seq"],
                )
                recipe = performance_recipe(run_task, evaluation, remaining)
                with self._create_run(recipe, task.output / "run", task.resume,
                                      lambda: preparation.remaining() == 0) as run:
                    progress.run_id = run.run_id
                    ExperienceManager.bind_run_id(task.output, run.run_id)
                    return self._search(run, outcome)
        except (InterruptedError, TimeoutError, ValueError) as error:
            print(str(error), flush=True)
            return 1
        finally:
            ExperienceManager(None, task.output).finalize_long_term(task.constraints)

    @staticmethod
    def _validate_resume(task: OptimizationTask) -> None:
        """Validate that a resume request targets the same experiment inputs."""
        manifest_path = task.output / TASK_MANIFEST
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            manifest = Orchestrator._task_from_progress(task.output)
            if manifest is None:
                raise ValueError(f"Cannot resume: missing {manifest_path}") from error
            write_readable_json(manifest_path, manifest)
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Cannot read resume manifest {manifest_path}: {error}") from error
        if not isinstance(manifest, dict):
            raise ValueError(f"Invalid resume manifest: {manifest_path}")
        current = task.inputs
        mismatches = {
            field: (manifest.get(field), current.get(field))
            for field in IMMUTABLE_TASK_FIELDS if manifest.get(field) != current.get(field)
        }
        if mismatches:
            raise ValueError(f"Resume inputs differ from the original experiment: {mismatches}")

    @staticmethod
    def _task_from_progress(output: Path) -> dict | None:
        """Recover the task manifest from pre-resume progress logs created by older versions."""
        try:
            lines = (output / "progress.jsonl").read_text(encoding="utf-8").splitlines()
        except OSError:
            return None
        for line in lines:
            try:
                event = json.loads(line)
            except (TypeError, ValueError):
                continue
            if isinstance(event, dict) and event.get("stage") == "task" and isinstance(event.get("task"), dict):
                return event["task"]
        return None

    @staticmethod
    def _create_run(recipe, run_dir: Path, resume: bool, cancelled: Callable[[], bool]):
        """Open the persisted Corsi run, requesting resume when supported by the framework."""
        kwargs = dict(run_dir=run_dir, cancelled=cancelled)
        if resume:
            try:
                parameters = inspect.signature(create_run).parameters.values()
                accepts_kwargs = any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters)
                if accepts_kwargs or "resume" in inspect.signature(create_run).parameters:
                    kwargs["resume"] = True
            except (TypeError, ValueError):
                pass
        return create_run(recipe, **kwargs)

    @staticmethod
    def _search(run, outcome):
        """使用选中快照已有的 Val 结果确定退出码。"""
        result = run.run()
        reason = result.get("reason")
        outcome["reason"] = reason
        selected = result.get("selected_version")
        if not selected or reason not in NORMAL_SEARCH_ENDINGS:
            outcome["status"] = "failed"
            return 1

        accepted = result["acceptance_passed"]
        outcome.update(
            status="completed" if accepted else "failed", snapshot_id=selected,
            evaluation_id=result["selected_evaluation"]["evaluation_id"], mfu=result["metrics"]["mfu_percent"],
        )
        return 0 if accepted else 1

    def run(self, ctx: OrchestrationContext) -> dict:
        """用 Co-RSI 的串行搜索，注入性能评测和验收策略。"""
        # Recipe 不接受 evaluation.seed，在本次编排内同时补齐执行与评分条件的默认值。
        with patch("corsi.kernel.runtime.Evaluator", PerformanceEvaluator):
            runtime = PerformanceRuntime(ctx)
            baseline = runtime.establish_baseline(ctx.root)
            if not passed(baseline):
                return runtime.finish(runtime.stop_reason() or "baseline_failed", [])
            return super().run(replace(ctx, runtime=runtime, root=baseline["snapshot_id"]))

    @staticmethod
    def attempt(policy, attempt, versions, history):
        """Run an iteration and extract one memory after its final progress event."""
        event = dict(attempt_id=attempt, status="stopped", reason="Iteration interrupted")
        outcome = {}
        try:
            with policy.progress.stage("attempt", attempt=attempt_number(attempt)) as outcome:
                DefaultOrchestrator.attempt(policy, attempt, versions, history)
                event = policy.terminal(attempt) or event
                outcome.update(parent=(event.get("parent") or {}).get("snapshot_id"),
                               accepted=event["status"] == "promoted", outcome=event["status"])
        except Exception as error:
            event = dict(event, status="failed", reason=str(error))
            raise
        finally:
            event.update(started_at=outcome.get("started_at"), duration_s=outcome.get("duration_s"))
            policy.experience.summarize(event, policy.user_prompt)


@dataclass(frozen=True)
class Preparation:
    """共享各准备阶段的任务参数、进度记录与剩余时间。"""

    task_context: dict
    progress: Progress
    remaining: Callable[[], float | None]
    user_prompt: str

    def prepare_evaluation_settings(self, source_root: Path) -> dict:
        """按 S0 至 S3 完成模型适配和精度验证，交付候选源码。"""
        source = self.progress.output / "source"
        if not source.exists():
            shutil.copytree(
                source_root, source, symlinks=True,
                ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "hf_mfu_artifacts"),
            )
        elif not source.is_dir():
            raise ValueError(f"Resume source path is not a directory: {source}")
        status = "stopped"
        reason = "Preparation interrupted"
        started = time.monotonic()
        started_at = datetime.now().astimezone().isoformat(timespec="milliseconds")
        try:
            self._stage("prepare_model_analysis")
            self._stage("prepare_model_integration")
            self._stage(SINGLE_DEVICE)
            self._stage(DISTRIBUTED)
            evaluation = self.evaluation_settings()
            status, reason = "completed", None
            return evaluation
        except Exception as error:
            status, reason = "failed", str(error)
            raise
        finally:
            ExperienceManager(None, self.progress.output).summarize_batch("prepare", dict(
                status=status, reason=reason, started_at=started_at,
                duration_s=round(time.monotonic() - started, 3),
            ), self.user_prompt)

    def evaluation_settings(self) -> dict:
        """正式评测沿用分布式对齐阶段的设备数和分配器配置。"""
        directory = self.progress.output / "prepare_model_analysis"
        parallel = load_record(directory, "parallel.json")
        provided_gbs = self.task_context.get("gbs")
        provided_mbs = self.task_context.get("mbs")
        provided_seq = self.task_context.get("seq")
        gbs = parallel.get("gbs", provided_gbs)
        mbs = parallel.get("mbs", provided_mbs)
        seq = parallel.get("seq", provided_seq)
        if provided_gbs is not None or provided_mbs is not None:
            gbs, mbs = provided_gbs, provided_mbs
        if provided_seq is not None:
            seq = provided_seq
        if (type(gbs) is not int or type(mbs) is not int or type(seq) is not int
                or gbs <= 0 or mbs <= 0 or seq <= 0 or gbs % mbs):
            raise ValueError("prepare_model_analysis/parallel.json must provide valid gbs, mbs and seq")
        # 调研报告可包含额外证据，适配器请求只接收协议声明的字段。
        report = load_record(directory, "hardware.json")
        hardware = {item.name: report[item.name] for item in dataclasses.fields(AdapterHardware)}
        ExperienceManager.update_context(
            self.progress.output,
            dict(environment=dict(
                hardware=hardware, world_size=parallel["world_size"],
                allocator_conf=parallel.get("allocator_conf", ""),
            ), workload=dict(gbs=gbs, mbs=mbs, seq=seq)),
        )
        return dict(hardware=hardware,
                    allocator_conf=parallel.get("allocator_conf", ""), world_size=parallel["world_size"],
                    gbs=gbs, mbs=mbs, seq=seq)

    def _stage(self, name):
        """调用准备角色并记录结果，失败重试统一由 run_agent 负责。"""
        prompt = json.dumps(dict(task=self.task_context), ensure_ascii=False, indent=2)
        output = self.progress.output
        if self.progress.stage_completed(name) and self._stage_artifacts_ready(name):
            self.progress.write(name, "resumed", resumed=True)
            return
        remaining = self.remaining()
        if remaining == 0:
            raise TimeoutError(f"Time budget exhausted during {name}")
        session_id = str(uuid4())
        archive = output / "chat" / name / session_id
        result = {}
        status = "stopped"
        reason = "Stage interrupted"
        try:
            with self.progress.stage(name, session_id=session_id) as result:
                exit_code, reason = run_agent(
                    output, prompt, archive=archive, role=name, user_prompt=self.user_prompt, timeout=remaining,
                    variables={"experience": prompt_memories(
                        output, name, load_stage_experience(output, name), query=prompt,
                    )}, check_context={"task": self.task_context},
                )
                status = "failed" if exit_code else "completed"
                if exit_code:
                    result.update(status="failed", error=reason)
                    raise ValueError(reason)
                result["artifact_dir"] = str(output / name)
        except Exception as error:
            status, reason = "failed", str(error)
            raise
        finally:
            ExperienceManager(None, output).record_stage_evidence(name, session_id, dict(
                status=status, error=reason, started_at=result.get("started_at"),
                duration_s=result.get("duration_s"), evidence={"artifacts": str(output / name)},
            ))

    def _stage_artifacts_ready(self, name: str) -> bool:
        """Require declared stage products before skipping a completed stage."""
        products = {
            "prepare_model_analysis": (
                "prepare_model_analysis/migration.md", "prepare_model_analysis/parallel.json",
                "prepare_model_analysis/hardware.json",
            ),
            "prepare_model_integration": (
                "source/recipe.json", "source/adapter.py", "prepare_model_integration/layout.json",
            ),
            SINGLE_DEVICE: ("prepare_single_device_check/precision.json",),
            DISTRIBUTED: ("prepare_distributed_check/replay.json",),
        }.get(name, ())
        if not products or not all((self.progress.output / path).is_file() for path in products):
            return False
        if name == "prepare_model_analysis":
            try:
                parallel = load_record(self.progress.output / name, "parallel.json")
                values = {field: parallel.get(field) for field in ("gbs", "mbs", "seq")}
                for field in ("gbs", "mbs", "seq"):
                    if self.task_context.get(field) is None and (
                            type(values[field]) is not int or values[field] <= 0):
                        return False
                gbs, mbs = values["gbs"], values["mbs"]
                return self.task_context.get("gbs") is not None or self.task_context.get("mbs") is not None \
                    or gbs % mbs == 0
            except (OSError, ValueError, TypeError):
                return False
        return True


def load_record(directory: Path, name: str) -> dict:
    """从指定目录读取必需的 JSON 对象，并在解析错误中标明路径。"""
    return json_object(read_regular(directory, name), str(directory / name))
