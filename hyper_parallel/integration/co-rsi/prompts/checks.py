#!/usr/bin/env python3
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

"""统一解析角色交付声明并校验实际产物。"""

import math
import re
from dataclasses import dataclass
from pathlib import Path

from corsi.contracts.models import validate_relative_path
from corsi.substrate.configuration import integer
from corsi.substrate.json_io import load_json_strict
from corsi.substrate.storage._archive_storage import read_regular

from config import PRECISION_RTOL, VAL_STEPS
from long_term_memory import LongTermMemory, validate_batch_memory
from util import checked_type, json_object, require


def _finite(value):
    """只接受有限整数或浮点数，排除布尔值。"""
    return type(value) in (int, float) and math.isfinite(value)


def _check_first_loss(record: dict, actual: float) -> None:
    """对照同批次的原生 HF 首次损失，参考值为零时要求相等。"""
    reference = record.get("hf_first_loss")
    require(_finite(reference), "Missing HF first loss")
    require(abs(actual - reference) <= PRECISION_RTOL * abs(reference),
            "First loss differs from HF beyond tolerance")


def validate_single_device(record: dict) -> dict:
    """检查单卡前向精度和训练损失，显存不足时要求提供失败原因。"""
    if record.get("status") == "OUT_OF_MEMORY":
        reason = record.get("reason")
        require(isinstance(reason, str) and bool(reason.strip()), "Missing single-card OOM evidence")
        return record
    require(record.get("forward_parity") is True, "Single-device forward parity failed")
    losses = record.get("smoke_loss")
    require(isinstance(losses, list) and len(losses) >= 2 and all(_finite(v) for v in losses)
             and losses[-1] < losses[0], "Single-device smoke loss did not decrease")
    _check_first_loss(record, losses[0])
    return record


def python_compile(content, workspace, context=None):
    """文件为合法 Python 源码，必须通过静态编译，检查不执行源码。"""
    compile(content, "<delivered Python>", "exec")


def layout_pass(content, workspace, context=None):
    """文件为 JSON 对象，status 字段必须为字符串 PASS。"""
    require(json_object(content).get("status") == "PASS", "Layout pin did not pass")


def parallel_config(content, workspace, context=None):
    """文件为 JSON 对象，world_size 必须为大于等于 1 的整数，记录推荐并行配置。"""
    parallel = json_object(content)
    require(isinstance(parallel.get("allocator_conf", ""), str), "Invalid allocator_conf")
    size = parallel.get("world_size")
    require(type(size) is int and size >= 1, "Invalid world_size")
    task = context.get("task", {}) if isinstance(context, dict) else {}
    for field in ("gbs", "mbs", "seq"):
        if task.get(field) is None:
            value = parallel.get(field)
            require(type(value) is int and value > 0, f"Agent must provide valid {field} when it is omitted")
    gbs, mbs = parallel.get("gbs"), parallel.get("mbs")
    if task.get("gbs") is None and task.get("mbs") is None:
        require(type(gbs) is int and type(mbs) is int and gbs % mbs == 0,
                "Agent must provide gbs and mbs with mbs dividing gbs")


def hardware_info(content, workspace, context=None):
    """JSON 对象包含非空 device、source、source_quote，unit 为 dense_tflops_per_die，
    peak_tflops_per_device 为有限正数。
    """
    validate_hardware(json_object(content))


def validate_hardware(record: dict) -> None:
    """核对 MFU 计算所需的设备峰值、单位和来源。"""
    for key in ("device", "source", "source_quote"):
        require(isinstance(record.get(key), str) and bool(record[key].strip()), f"Missing {key}")
    require(record.get("unit") == "dense_tflops_per_die", "Invalid hardware unit")
    peak = record.get("peak_tflops_per_device")
    require(_finite(peak) and peak > 0, "Invalid peak_tflops_per_device")


def validate_evaluation(settings: dict) -> None:
    """在评分前校验硬件、分配器与参与设备数。"""
    validate_hardware(settings["hardware"])
    require(isinstance(settings["allocator_conf"], str), "Expected an allocator configuration string")
    integer(settings.get("world_size"), "world_size", 1)


def single_device(content, workspace, context=None):
    """检查 S2 的前向对齐、首次损失和训练冒烟结果。"""
    validate_single_device(json_object(content))


def distributed_replay(content, workspace, context=None):
    """校验 S3 等价性判定和正式评测将复用的逐步训练记录。"""
    record = json_object(content)
    parallel = json_object(read_regular(workspace, "prepare_model_analysis/parallel.json"))
    require(record.get("parallel") == parallel, "Replay differs from recommended layout")
    verdicts = record.get("equivalence")
    require(isinstance(verdicts, list) and verdicts, "Missing distributed equivalence results")
    for verdict in verdicts:
        require(isinstance(verdict, str) and verdict.startswith("[judge] PASS | "),
                "Distributed equivalence check did not pass")

    initial = record.get("initial_state")
    require(isinstance(initial, str) and bool(initial.strip()), "Missing initial state digest")
    steps = record.get("steps")
    require(isinstance(steps, list) and len(steps) == VAL_STEPS,
            f"Expected {VAL_STEPS} replay steps")
    for index, step in enumerate(steps, start=1):
        require(isinstance(step, dict) and isinstance(step.get("input_hash"), str)
                and bool(step["input_hash"].strip()), f"Missing step {index} input hash")
        require(all(_finite(step.get(key)) for key in ("loss", "grad_norm", "learning_rate")),
                f"Invalid step {index} metrics")

    # 单卡无法完成对比时，在分布式布局补验首次损失。
    single = json_object(read_regular(workspace, "prepare_single_device_check/precision.json"))
    if single.get("status") == "OUT_OF_MEMORY":
        _check_first_loss(record, steps[0]["loss"])


EXPERIENCE_FIELDS = (
    "reference", "change", "expectation", "actual", "experience", "decision", "limitations",
)
EXPERIENCE_METADATA_FIELDS = (
    "stage", "run_id", "session_id", "status", "started_at", "duration_s", "attempt_id", "parent_id",
    "candidate_id", "evaluation_id", "result_summary", "evidence",
)


PREPARATION_MEMORY_STAGES = (
    "prepare_model_analysis", "prepare_model_integration", "prepare_single_device_check", "prepare_distributed_check",
)

def load_experience(output: Path) -> list[dict]:
    """从实验目录读取已校验的优化历史。"""
    return experience_history(read_regular(output, "experience.json"), output)


def load_stage_experience(output: Path, stage: str) -> list[dict]:
    """读取当前执行阶段可使用的完整批次历史。"""
    return select_stage_experience(load_experience(output), stage)


def select_stage_experience(memories: list[dict], stage: str) -> list[dict]:
    """Load full completed batch history, preserving legacy records and file order."""
    if stage.startswith("prepare_"):
        return []
    if stage == "baseline_repair":
        return [row for row in memories if row.get("type", row.get("stage")) not in ("attempt", "experience")]
    return list(memories)


def experience_history(content: bytes, workspace: Path, context=None) -> list[dict]:
    """读取新版记忆文档，兼容旧版 attempt 记录数组。"""
    document = load_json_strict(content)
    if isinstance(document, list):
        records = [
            dict(
                stage="attempt", run_id=row.get("run_id"), session_id=row.get("experience_session_id", "legacy"),
                status=row.get("status", "unknown"), started_at=None, duration_s=None,
                attempt_id=row.get("attempt_id"), parent_id=row.get("parent_id"), candidate_id=row.get("candidate_id"),
                evaluation_id=None, result_summary=row.get("reason"),
                evidence={**row.get("evidence", {}), "evaluations": row.get("evaluations", {})},
                **{key: row.get(key) or "旧版记录未提供" for key in EXPERIENCE_FIELDS},
            )
            for row in document
        ]
    else:
        document = checked_type(document, dict, "experience document")
        require(set(document) in ({"context", "memories"}, {"schema_version", "context", "memories"}),
                "Unexpected experience document fields")
        require(document.get("schema_version", 1) in (1, 2), "Unsupported memory schema version")
        context = checked_type(document.get("context"), dict, "experience context")
        require({"environment", "model", "dataset"} <= context.keys(), "Missing experiment context fields")
        for key in ("environment", "model", "dataset"):
            require(key in context, f"Missing experience context: {key}")
        records = checked_type(document.get("memories"), list, "experience memories")
    identities = set()
    for record in records:
        checked_type(record, dict, "experience record")
        if "memory_id" in record:
            validate_batch_memory(record)
            require(record["experiment_id"] == document["context"].get("experiment_id"),
                    "Batch belongs to another experiment")
            identity = ("batch", record["memory_id"])
            require(identity not in identities, f"Duplicate batch memory: {identity}")
            identities.add(identity)
            continue
        expected_fields = set(EXPERIENCE_METADATA_FIELDS + EXPERIENCE_FIELDS)
        require(record.keys() == expected_fields, "Unexpected experience memory fields")
        for key in ("stage", "status", *EXPERIENCE_FIELDS):
            value = record.get(key)
            require(isinstance(value, str) and bool(value.strip()), f"Invalid experience field: {key}")
        session = record.get("session_id")
        evaluation_id = record.get("evaluation_id")
        require(session is None or (isinstance(session, str) and bool(session.strip())),
                "Invalid experience session_id")
        require(session is not None or (isinstance(evaluation_id, str) and bool(evaluation_id.strip())),
                "A stage without chat requires an evaluation_id")
        require(record.get("run_id") is None or isinstance(record.get("run_id"), str), "Invalid experience run_id")
        require(record.get("started_at") is None or isinstance(record["started_at"], str),
                "Invalid experience started_at")
        duration = record.get("duration_s")
        require(duration is None or (type(duration) in (int, float) and math.isfinite(duration) and duration >= 0),
                "Invalid experience duration_s")
        attempt_id = record.get("attempt_id")
        require(attempt_id is None or re.fullmatch(r"(?:attempt|repair)-[0-9]+", attempt_id) is not None,
                "Invalid experience attempt_id")
        for key in ("parent_id", "candidate_id", "evaluation_id"):
            require(record.get(key) is None or isinstance(record[key], str), f"Invalid experience {key}")
        identity = (record["run_id"], record["stage"], session, evaluation_id)
        require(identity not in identities, f"Duplicate experience: {identity}")
        identities.add(identity)
        require(isinstance(record.get("evidence"), (dict, list)), "Invalid experience evidence")
        if "evaluations" in record:
            checked_type(record.get("evaluations"), dict, "experience evaluations")
    return records


def batch_knowledge(content: bytes, workspace: Path, context=None) -> None:
    """Validate the knowledge-only candidate emitted by the batch extractor."""
    record = checked_type(load_json_strict(content), dict, "batch knowledge")
    require(set(record) == set(EXPERIENCE_FIELDS), "Unexpected batch knowledge fields")
    for key, value in record.items():
        require(isinstance(value, str) and bool(value.strip()), f"Invalid batch knowledge: {key}")


def long_term_lessons(content: bytes, workspace: Path, context=None) -> None:
    """Validate the knowledge schema of extracted long-term candidates."""
    candidates = checked_type(load_json_strict(content), list, "long-term lesson candidates")
    for candidate in candidates:
        LongTermMemory.validate_lesson(candidate)


def curation_output(content: bytes, workspace: Path, context=None) -> None:
    """Validate the Curator JSON contract and, when provided, injected feedback provenance."""
    result = checked_type(load_json_strict(content), dict, "long-term curation output")
    injected_lessons = None
    if context is not None:
        require(isinstance(context, dict) and "injected_lessons" in context,
                "Curator validation requires injected_lessons")
        injected_lessons = context["injected_lessons"]
    LongTermMemory.validate_curation_output(result, injected_lessons=injected_lessons)


CHECKS = {check.__name__: check for check in (
    python_compile, layout_pass, parallel_config, hardware_info,
    single_device, distributed_replay, experience_history, long_term_lessons, batch_knowledge, curation_output,
)}


def check_output(content: bytes, *, checks: list | tuple, workspace, context=None) -> None:
    """按声明的检查名称校验产物内容。"""
    require(bool(content.strip()), "Empty output file")
    for name in checks:
        CHECKS[name](content, workspace, context)


def split_prompt_sections(prompt: str) -> tuple[str, str, str]:
    """校验三段式模板并返回目标、任务和产物正文。"""
    headings = re.findall(r"^## [^\r\n]+", prompt, flags=re.MULTILINE)
    require([heading.rstrip() for heading in headings] == ["## 目标", "## 任务", "## 产物"],
            "Expected goal, task and products")
    prefix, goal, task, products = re.split(r"^## (?:目标|任务|产物)[ \t]*\r?$", prompt, flags=re.MULTILINE)
    require(not prefix.strip() and bool(goal.strip()) and bool(task.strip()), "Missing goal or task")
    return goal.strip(), task.strip(), products.strip()


def parse_output_declarations(prompt: str) -> list[dict]:
    """从三段式角色模板的产物段读取 JSON 声明，空段表示没有必需文件。"""
    _, _, content = split_prompt_sections(prompt)
    outputs = load_json_strict(content) if content else []
    require(isinstance(outputs, list) and all(isinstance(item, dict) for item in outputs),
             "Expected a list of output declarations")
    return outputs


@dataclass(frozen=True)
class RequiredOutput:
    """描述一个必需产物的路径、归属范围和校验方式。"""

    path: str
    scope: str
    checks: tuple[str, ...]
    description: str

    @property
    def artifact(self) -> str:
        """返回产物相对于当前会话归档目录的路径。"""
        return f"outputs/{self.path}"

    def validate(self, content: bytes, workspace: Path, context=None) -> None:
        """按模板声明的顺序执行该文件的全部检查。"""
        check_output(content, checks=self.checks, workspace=workspace, context=context)


def parse_required_outputs(prompt: str) -> list[RequiredOutput]:
    """校验文件声明、检查名称和路径唯一性。"""
    declarations = parse_output_declarations(prompt)
    outputs = []
    for item in declarations:
        require(item.keys() <= {"path", "scope", "checks", "description"}, "Unknown output field")
        path = item.get("path")
        validate_relative_path(path)
        scope = item.get("scope", "workspace")
        require(scope in ("workspace", "session"), f"Invalid output scope: {path}")
        checks = checked_type(item.get("checks", []), list, "output checks")
        require(all(isinstance(name, str) and name in CHECKS for name in checks), f"Unknown check: {path}")
        description = item.get("description")
        require(isinstance(description, str) and bool(description.strip()), f"Missing output description: {path}")
        outputs.append(RequiredOutput(path=path, scope=scope, checks=tuple(checks), description=description))
    require(len({output.path for output in outputs}) == len(outputs), "Duplicate required output path")
    return outputs
