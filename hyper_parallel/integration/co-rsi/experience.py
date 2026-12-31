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

"""管理当前实验的优化历史和证据引用。"""

import hashlib
import json
import platform
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import UUID, uuid4

from corsi.substrate.storage._archive_storage import open_regular, read_regular

from agent import run_agent
from log import Progress, session_id
from long_term_memory import LongTermMemory, validate_batch_memory
from prompts.checks import EXPERIENCE_FIELDS, experience_history, select_stage_experience
from prompts.adapter_protocol import AdapterOutput
from util import json_object, passed, require, write_readable_json


def _model_parameter_scale(model_name: str) -> dict | None:
    """Parse an explicit M/B model-size suffix without guessing from model behavior."""
    match = re.search(r"(?:^|[-_])([0-9]+(?:\.[0-9]+)?)([MB])(?:[-_]|$)", model_name, flags=re.IGNORECASE)
    if match is None:
        return None
    value = float(match.group(1))
    unit = match.group(2).upper()
    parameters = value * (1_000_000 if unit == "M" else 1_000_000_000)
    return {"label": f"{match.group(1)}{unit}", "parameters": int(parameters)}


def _model_structure(config: dict, architecture: str | None) -> dict:
    """Extract comparable model structure fields directly present in HF config.json."""
    structure = {}
    for field in (
        "model_type", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
        "num_key_value_heads", "hidden_act", "tie_word_embeddings", "num_experts", "num_local_experts",
    ):
        value = config.get(field)
        if type(value) in (str, int, float, bool):
            structure[field] = value
    if architecture and architecture.endswith("ForCausalLM"):
        structure["architecture_class"] = "causal_lm_decoder"
    elif config.get("is_encoder_decoder") is True:
        structure["architecture_class"] = "encoder_decoder"
    elif config.get("is_decoder") is True:
        structure["architecture_class"] = "decoder"
    heads = config.get("num_attention_heads")
    kv_heads = config.get("num_key_value_heads")
    if type(heads) is int and type(kv_heads) is int and heads > 0 and kv_heads > 0:
        structure["attention_type"] = "mha" if heads == kv_heads else ("mqa" if kv_heads == 1 else "gqa")
    return structure


@dataclass(frozen=True)
class ExperienceInput:
    """以一次尝试为边界，关联运行状态和证据，不复制日志或 Profile。"""

    run_id: str
    attempt_id: str
    parent_id: str | None
    candidate_id: str | None
    status: str
    reason: str | None
    failed_stage: str | None
    diagnose_session_id: str | None
    optimize_session_id: str | None
    evaluations: dict[str, dict]


class ExperienceManager:
    """归档本轮证据引用，调度经验 Agent，并为后续迭代读取已交付的记录。"""

    def __init__(self, runtime, output: Path):
        """绑定实验顶层的经验文件及框架运行状态。"""
        self.runtime = runtime
        self.output = output
        self.progress = Progress(output, getattr(runtime, "run_id", None))
        self.path = (output / "experience.json").resolve()
        if not self.path.exists():
            write_readable_json(self.path, dict(
                context=dict(experiment_id=str(uuid4()), environment="unknown", model="unknown", dataset="unknown"),
                schema_version=2, memories=[]
            ))

    @staticmethod
    def initialize(output: Path, task: dict) -> None:
        """初始化文件级实验上下文。"""
        packages = {}
        for package in ("torch", "torch-npu", "transformers", "hyper-parallel", "corsi"):
            try:
                packages[package] = version(package)
            except PackageNotFoundError:
                packages[package] = "unknown"
        model_name = Path(task["model_dir"]).name
        model = dict(path=task.get("model_dir"), name=model_name, family=None, architecture=None, parameter_scale=None)
        model_config = Path(task["model_dir"]) / "config.json"
        if model_config.is_file():
            try:
                config = json.loads(model_config.read_text(encoding="utf-8"))
                architectures = config.get("architectures")
                model.update(
                    model_type=config.get("model_type"), architectures=architectures,
                    family=config.get("model_type"),
                    architecture=architectures[0] if isinstance(architectures, list) and architectures else None,
                    parameter_scale=_model_parameter_scale(model_name),
                )
                model["structure"] = _model_structure(config, model.get("architecture"))
            except (OSError, json.JSONDecodeError):
                model["config"] = "unavailable"
        if not model.get("family"):
            model["family"] = model.get("architecture") or model_name
        if model["parameter_scale"] is None:
            model["parameter_scale"] = _model_parameter_scale(model_name)
        context = dict(
            experiment_id=str(uuid4()),
            environment=dict(platform=platform.platform(), python=sys.version, packages=packages),
            model=model,
            dataset="unknown: task input does not identify a dataset",
        )
        write_readable_json(output / "experience.json", dict(schema_version=2, context=context, memories=[]))
    @staticmethod
    def bind_run_id(output: Path, run_id: str) -> None:
        """在 Co-RSI 创建 Run 后补齐准备阶段记忆的运行 ID。"""
        path = output / "experience.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        for memory in document.get("memories", []):
            if memory.get("run_id") is None:
                memory["run_id"] = run_id
        write_readable_json(path, document)

    @staticmethod
    def update_context(output: Path, values: dict) -> None:
        """补充阶段检查后才获得的实验上下文。"""
        path = output / "experience.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        for key, value in values.items():
            if isinstance(document["context"].get(key), dict) and isinstance(value, dict):
                document["context"][key].update(value)
            else:
                document["context"][key] = value
        write_readable_json(path, document)

    def record_stage_evidence(self, stage: str, session: str | None, fields: dict) -> None:
        """Persist stage execution facts without invoking an extraction Agent."""
        try:
            path = self.output / "memory-stages.json"
            rows = json.loads(path.read_text()) if path.is_file() else []
            row = dict(fields, stage=stage, session_id=session, run_id=getattr(self.runtime, "run_id", None))
            if "chat" not in row and session:
                row["chat"] = str(self.output / "chat" / stage / session)
            identity = (stage, session, row.get("evaluation_id"), row.get("attempt_id"))
            rows = [item for item in rows if (
                item["stage"], item.get("session_id"), item.get("evaluation_id"), item.get("attempt_id")
            ) != identity]
            write_readable_json(path, [*rows, row])
            self.record_memory_context(stage, session, row)
        except Exception as error:
            self.progress.write(stage, "evidence_unavailable", error=str(error))

    def record_memory_context(self, stage: str, session: str | None, fields: dict,
                              context_path: Path | None = None) -> None:
        """Add stage usage and result impact to the stage's memory context file."""
        path = context_path or self._memory_context_path(stage, session, fields)
        input_path = path.with_name("memory-context-input.json")
        try:
            source = json.loads(input_path.read_text(encoding="utf-8")) if input_path.is_file() else {}
        except (OSError, ValueError):
            source = {}
        if not isinstance(source, dict):
            source = {}
        try:
            current = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        except (OSError, ValueError):
            current = {}
        if not isinstance(current, dict):
            current = {}
        if not source and current:
            source = current
        long_term = source.get("long_term", [])
        if not isinstance(long_term, list):
            long_term = []
        usage, usage_status = self._validated_memory_usage(current.get("long_term_usage"), long_term)
        result = {
            key: fields[key] for key in (
                "status", "attempt_id", "parent_id", "candidate_id", "evaluation_id", "result_summary",
                "error",
                "duration_s",
            ) if key in fields
        }
        document = dict(source)
        document.update(
            stage=stage, session_id=session, stage_result=result,
            long_term_usage=usage, long_term_usage_status=usage_status,
            long_term_summary=self._usage_text(
                current.get("long_term_summary"),
                "没有可用的跨实验经验。" if not long_term else "Agent 未提供长期经验采用说明。",
            ),
            long_term_result_impact=self._usage_text(
                current.get("long_term_result_impact"),
                self._default_result_impact(result, bool(long_term)),
            ),
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        write_readable_json(path, document)

    def _memory_context_path(self, stage: str, session: str | None, fields: dict) -> Path:
        """Return the existing Agent context or create a context path for evaluations."""
        if session:
            return self.output / "chat" / stage / session / "memory-context.json"
        identity = fields.get("evaluation_id") or fields.get("attempt_id") or "stage"
        safe_identity = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(identity))
        return self.output / "memory-context" / stage / safe_identity / "memory-context.json"

    @staticmethod
    def _validated_memory_usage(value: object, long_term: list[dict]) -> tuple[list[dict], str]:
        """Keep only usage claims that refer to lessons actually injected in this stage."""
        injected = {
            (item.get("id"), item.get("version")): item for item in long_term
            if isinstance(item, dict) and isinstance(item.get("id"), str)
            and isinstance(item.get("version"), int) and not isinstance(item.get("version"), bool)
        }
        submitted = value if isinstance(value, list) else []
        claims = {}
        invalid = False
        for item in submitted:
            if not isinstance(item, dict):
                invalid = True
                continue
            key = (item.get("lesson_id"), item.get("lesson_version"))
            if (key not in injected or set(item) != {"lesson_id", "lesson_version", "used", "usage", "impact"}
                    or not isinstance(item["used"], bool)
                    or not all(isinstance(item[field], str) and item[field].strip() for field in ("usage", "impact"))):
                invalid = True
                continue
            if key in claims:
                invalid = True
                continue
            claims[key] = dict(item)
        usage = []
        for key in sorted(injected):
            usage.append(claims.get(key, dict(
                lesson_id=key[0], lesson_version=key[1], used=False,
                usage="Agent 未声明采用该条经验。",
                impact="无法确认该经验对本阶段结果的影响。",
            )))
        if not injected:
            return [], "empty"
        return usage, "invalid" if invalid else ("reported" if claims else "not_reported")

    @staticmethod
    def _usage_text(value: object, fallback: str) -> str:
        """Use a non-empty Agent explanation and otherwise provide an auditable fallback."""
        return value.strip() if isinstance(value, str) and value.strip() else fallback

    @staticmethod
    def _default_result_impact(result: dict, has_long_term: bool) -> str:
        """Describe the program-observable outcome when an Agent gave no explanation."""
        if not has_long_term:
            return "本阶段未注入长期经验，因此长期经验没有影响本阶段结果。"
        status = result.get("status", "unknown")
        return f"本阶段状态为 {status}；Agent 未说明长期经验对该结果的具体影响。"

    def summarize_batch(self, kind: str, event: dict, user_prompt: str = "") -> None:
        """Extract one validated batch summary; failures cannot change the business outcome."""
        try:
            self._summarize_batch(kind, event, user_prompt)
        except Exception as error:
            self.progress.write("memory_" + kind, "memory_unavailable", error=str(error),
                                attempt_id=event.get("attempt_id"))

    def _summarize_batch(self, kind: str, event: dict, user_prompt: str) -> None:
        document = self._document()
        attempt = event.get("attempt_id")
        require(kind in ("prepare", "attempt", "repair"), "Unknown memory batch type")
        if kind != "prepare":
            prefix = "attempt" if kind == "attempt" else "repair"
            require(re.fullmatch(prefix + r"-[0-9]+", attempt or "") is not None, "Invalid memory iteration")
        experiment_id = document["context"].setdefault("experiment_id", str(uuid4()))
        memory_id = f"{experiment_id}:{kind}:{attempt or 'prepare'}"
        existing = next((row for row in document["memories"] if row.get("memory_id") == memory_id), None)
        replace_existing = (
            existing is not None
            and existing.get("status") != "completed"
            and event.get("status") == "completed"
        )
        if existing is not None and not replace_existing:
            state_path = self.output / "memory-batches" / f"{kind}-{attempt or 'prepare'}.json"
            if state_path.is_file():
                state = json.loads(state_path.read_text())
                state["state"] = "available"
                write_readable_json(state_path, state)
            return
        pending_dir = self.output / "memory-batches"
        pending_dir.mkdir(exist_ok=True)
        state_path = pending_dir / f"{kind}-{attempt or 'prepare'}.json"
        if state_path.exists() and not replace_existing:
            state = json.loads(state_path.read_text())
            if state["state"] == "available":
                raise ValueError("Batch marked available but its memory is missing")
            record = state["record"]
        else:
            facts_path = self.output / "memory-stages.json"
            facts = json.loads(facts_path.read_text()) if facts_path.exists() else []
            if kind == "prepare":
                sources = [row for row in facts if row["stage"].startswith("prepare_")]
            else:
                sources = [row for row in facts if row.get("attempt_id") == attempt or
                           (row["stage"] == "baseline" and row.get("attempt_id") is None)]
            evidence = dict(event.get("evidence") or {})
            evidence["stage_manifest"] = str(facts_path)
            record = dict(
                memory_id=memory_id, type=kind, experiment_id=experiment_id,
                run_id=getattr(self.runtime, "run_id", None), attempt_id=attempt,
                status=event.get("status", "unknown"), started_at=event.get("started_at"),
                duration_s=event.get("duration_s"), parent_id=event.get("parent_id"),
                candidate_id=event.get("candidate_id"), result_summary=event.get("reason"),
                sources=sources, evidence=evidence,
            )
            state = dict(state="pending", record=record, session_id=str(uuid4()))
        require(record["memory_id"] == memory_id and record["type"] == kind
                and record["attempt_id"] == attempt, "Pending batch identity mismatch")
        archive = self.output / "chat" / ("memory_" + kind) / state["session_id"]
        record["evidence"]["batch_manifest"] = str(state_path)
        state["state"] = "pending"
        write_readable_json(state_path, state)
        try:
            received = []
            for source in record["sources"]:
                if source.get("chat"):
                    context_path = Path(source["chat"]) / "memory-context.json"
                    if context_path.is_file():
                        context = json.loads(context_path.read_text())
                        if isinstance(context, dict):
                            for item in context.get("long_term", []):
                                if item not in received:
                                    received.append(item)
            prompt = json.dumps(dict(record=record, candidate_path=str(archive / "outputs/memory.json")),
                                ensure_ascii=False, indent=2)
            stage = "baseline_repair" if kind == "repair" else kind
            exit_code, reason = run_agent(
                self.output, prompt, archive=archive, role="performance_experience", user_prompt=user_prompt,
                timeout=600, variables={"experience": {
                    "short_term": select_stage_experience(document["memories"], stage), "long_term": received,
                }},
            )
            try:
                self.record_memory_context(
                    "experience", state["session_id"],
                    dict(status="completed" if exit_code == 0 else "failed", attempt_id=attempt,
                         result_summary="Batch experience extraction", error=reason if exit_code else None),
                    context_path=archive / "memory-context.json",
                )
            except Exception as error:
                self.progress.write("memory_" + kind, "memory_context_unavailable", error=str(error))
            require(exit_code == 0, f"Batch extraction failed: {reason}")
            knowledge = json_object((archive / "outputs/memory.json").read_bytes())
            require(set(knowledge) == set(EXPERIENCE_FIELDS), "Unexpected batch knowledge fields")
            current = dict(record, **knowledge)
            validate_batch_memory(current)
            require(json.loads(self.path.read_text()) == document, "Memory history changed during extraction")
            memories = [row for row in document["memories"] if row.get("memory_id") != memory_id]
            updated = dict(document, memories=[*memories, current])
            experience_history(json.dumps(updated).encode(), self.output)
            write_readable_json(self.path, updated)
            state["state"] = "available"
            write_readable_json(state_path, state)
            self.progress.write("memory_" + kind, "available", memory_id=memory_id)
            self._archive_long_term()
        except BaseException:
            state["state"] = "unavailable"
            write_readable_json(state_path, state)
            raise

    def retry_pending(self, user_prompt: str = "") -> None:
        """Retry frozen unavailable batches without regenerating execution facts."""
        for path in sorted((self.output / "memory-batches").glob("*.json")):
            try:
                state = json.loads(path.read_text())
                record = state["record"]
                self.summarize_batch(record["type"], record, user_prompt)
            except Exception as error:
                self.progress.write("memory_recovery", "memory_unavailable", path=str(path), error=str(error))

    def _archive_long_term(self) -> None:
        """Best-effort sync of a validated short-term snapshot to durable storage."""
        try:
            store = LongTermMemory.from_environment()
            if store is not None:
                store.archive_experiment(self.path)
        except Exception as error:
            self.progress.write("long_term_memory", "archive_unavailable", error=str(error))

    def finalize_long_term(self, user_prompt: str = "") -> None:
        """Archive the final experiment state and extract versioned long-term lessons."""
        try:
            store = LongTermMemory.from_environment()
            if store is None:
                return
            self._document()
            archived = store.archive_experiment(self.path)
            if store.is_summarized(archived["experiment_id"], archived["sha256"]):
                return
            archive = self.output / "chat" / "long_term_experience" / archived["sha256"]
            document = json.loads(Path(archived["snapshot"]).read_text(encoding="utf-8"))
            prompt = json.dumps({
                "experiment_id": archived["experiment_id"],
                "snapshot_sha256": archived["sha256"],
                "experience_file": str(self.path),
                "experience": document,
                "allowed_source_record_ids": sorted(LongTermMemory.source_record_ids(
                    document, archived["experiment_id"],
                )),
                "existing_lessons": store.retrieve(
                    None, document.get("context", {}),
                    query=json.dumps(document.get("memories", []), ensure_ascii=False),
                ),
            }, ensure_ascii=False, indent=2)
            exit_code, reason = run_agent(
                self.output, prompt, archive=archive, role="long_term_experience", user_prompt=user_prompt,
                timeout=600, variables={"experience": []},
            )
            if exit_code:
                raise ValueError(f"Long-term experience extraction failed: {reason}")
            candidates = json.loads((archive / "outputs" / "lessons.json").read_text(encoding="utf-8"))
            curation = store.curation_context(candidates)
            injected_lessons = LongTermMemory.injected_lessons(document, archived["experiment_id"])
            curation_archive = self.output / "chat" / "long_term_curation" / archived["sha256"]
            curation_input = json.dumps({
                "experiment_id": archived["experiment_id"],
                "snapshot_sha256": archived["sha256"],
                "base_revision": curation["base_revision"],
                "allowed_source_record_ids": sorted(LongTermMemory.source_record_ids(
                    document, archived["experiment_id"],
                )),
                "category_schema_version": 1,
                "allowed_categories": LongTermMemory.category_schema(),
                "candidates": candidates,
                "existing_lessons": curation["lessons"],
                "injected_lessons": injected_lessons,
                "experiment": document,
            }, ensure_ascii=False, indent=2)
            exit_code, reason = run_agent(
                self.output, curation_input, archive=curation_archive, role="long_term_curator",
                user_prompt=user_prompt, timeout=300, variables={"experience": []},
                check_context={"injected_lessons": injected_lessons},
            )
            if exit_code:
                raise ValueError(f"Long-term curation failed: {reason}")
            try:
                curation_result = json.loads(
                    (curation_archive / "outputs" / "curation.json").read_text(encoding="utf-8"),
                )
                curation_result = LongTermMemory.validate_curation_output(
                    curation_result, injected_lessons=injected_lessons,
                )
            except ValueError as error:
                raise ValueError(f"Invalid Curator output in {curation_archive}: {error}") from error
            lesson_ids = store.apply_curation(
                candidates, curation_result["operations"], document, experiment_id=archived["experiment_id"],
                snapshot_sha256=archived["sha256"], expected_revision=curation["base_revision"],
                feedback=curation_result["feedback"], injected_lessons=injected_lessons,
            )
            store.mark_summarized(archived["experiment_id"], archived["sha256"], lesson_ids)
            self.progress.write("long_term_memory", "summarized", experiment_id=archived["experiment_id"],
                                snapshot_sha256=archived["sha256"], lesson_ids=lesson_ids)
        except Exception as error:
            self.progress.write("long_term_memory", "summary_unavailable", error=str(error))
            print(f"Long-term experience unavailable: {error}", flush=True)

    def _document(self) -> dict:
        """Normalize legacy history without inventing aggregate knowledge."""
        raw = json.loads(self.path.read_text())
        memories = experience_history(json.dumps(raw).encode(), self.output)
        context = raw["context"] if isinstance(raw, dict) else dict(
            environment="unknown", model="unknown", dataset="unknown")
        context.setdefault("experiment_id", str(uuid4()))
        document = dict(schema_version=2, context=context, memories=memories)
        if document != raw:
            write_readable_json(self.path, document)
        return document

    def record(self, event):
        """父版本 Val 直接复用，将其评测 ID 交给框架一起归档。"""
        parent = (event.get("parent") or {}).get("snapshot_id")
        parent_val = self.runtime.validation_report(parent)["evaluation_id"] if parent else None
        self.runtime.record_experience(event, parent_val_evaluation=parent_val)

    def summarize(self, event: dict, user_prompt: str) -> None:
        """Summarize a terminal attempt once, including archived framework evidence."""
        attempt = event["attempt_id"]
        evidence = {"attempt": str(self.output / "run" / "experience" / f"{attempt}-input.json")}
        parent = (event.get("parent") or {}).get("snapshot_id")
        candidate = (event.get("candidate") or {}).get("snapshot_id")
        try:
            inputs = self.collect_inputs(event)
            evidence.update(self.resolve_evidence(inputs))
            evidence["evaluations"] = inputs.evaluations
        except (OSError, ValueError, KeyError, TypeError):
            evidence["framework_evidence"] = "unavailable; see stage manifest"
        self.summarize_batch("attempt", dict(event, parent_id=parent, candidate_id=candidate,
                                             evidence=evidence), user_prompt)

    def collect_inputs(self, event: dict) -> ExperienceInput:
        """按框架记录的实际评测 ID 查询执行，覆盖复用的 Train 和父版本 Val。"""
        attempt = event["attempt_id"]
        evidence = json_object(read_regular(self.output / "run" / "experience", f"{attempt}-input.json"))
        if evidence["run_id"] != self.runtime.run_id or evidence["attempt_id"] != attempt:
            raise ValueError("Experience belongs to another attempt")
        refs = {}
        for entry in evidence["evaluations"]:
            key = entry["evaluation_id"]
            if entry["split"] == "train":
                refs["profile"] = key
            elif entry["split"] == "val":
                refs["candidate" if key == f"{attempt}:candidate-val" else "parent"] = key
        evaluations = {
            role: self._evaluation_info(refs[role], include_metrics=role != "profile")
            for role in ("parent", "candidate", "profile") if role in refs
        }
        return ExperienceInput(
            run_id=self.runtime.run_id, attempt_id=attempt, parent_id=evidence["parent_id"],
            candidate_id=evidence["candidate_id"], status=event["status"], reason=event.get("reason"),
            failed_stage=event.get("stage"), evaluations=evaluations,
            diagnose_session_id=self.runtime.load_state(f"session:{attempt}:diagnose"),
            optimize_session_id=self.runtime.load_state(f"session:{attempt}:optimize"),
        )

    def _evaluation_info(self, evaluation_id: str, *, include_metrics: bool) -> dict:
        """即使评测失败也保留执行 ID，以便反思时查阅原始运行日志。"""
        info = dict(evaluation_id=evaluation_id, execution_ids=[])
        try:
            report = self.runtime.evaluation_report(evaluation_id)
        except (OSError, ValueError):
            return info

        info["snapshot_id"] = report["snapshot_id"]
        info["valid"] = passed(report)
        # 采集任务中的 MFU 和步时是占位值，不能作为性能证据传入。
        if include_metrics and info["valid"]:
            info["metrics"] = report["metrics"]
        for result in report["items"]:
            for call in result.get("calls", ()):
                execution = call.get("execution") or {}
                if execution.get("method") == "execute" and execution.get("execution_id"):
                    info["execution_ids"].append(execution["execution_id"])
        return info

    def resolve_evidence(self, inputs: ExperienceInput) -> dict:
        """仅提供与本轮关联的会话、公开评测和框架 Diff 位置。"""
        paths = {"attempt": str(self.output / "run" / "experience" / f"{inputs.attempt_id}-input.json")}
        for role, session in (("diagnose", inputs.diagnose_session_id), ("optimize", inputs.optimize_session_id)):
            if session:
                paths[role] = str(self.output / "chat" / role / str(UUID(session)))
        if inputs.failed_stage in ("optimize", "diagnose"):
            diff = self.runtime.load_state(f"failed-diff:{inputs.attempt_id}:{inputs.failed_stage}")
            if diff:
                paths["rejected_diff"] = str(self.output / "run" / diff)
        for role, evaluation in inputs.evaluations.items():
            paths[role] = [str(self.output / "benchmark" / key.split(":")[1])
                           for key in evaluation["execution_ids"] if re.fullmatch(r"evaluation:[0-9a-f]{64}", key)]
        return paths

    def operator_session(self, key: str) -> str | None:
        """失败调用没有已提交的候选，只从本次执行的归档恢复会话和差异证据。"""
        # recipe 禁用算子重试，因此调用序号固定为 0。
        execution = self.runtime.load_record(f"{key}:execution:0") or {}
        if execution.get("status") != "failed" or not execution.get("execution_id"):
            return session_id(self.runtime, key, allow_rejected=True)
        try:
            artifacts = self._failed_artifacts(key, execution["execution_id"])
            if artifacts.get("diff"):
                self.runtime.save_state(key=f"failed-diff:{key}", value=artifacts["diff"])
            return artifacts.get("session")
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"Cannot recover session for {key}: {error}", flush=True)
            return None

    def _failed_artifacts(self, key: str, execution_id: str) -> dict:
        """框架的 artifact 接口只支持已提交调用和部分被拒诊断。

        失败优化按归档摘要核验。
        """
        root = self.output / "run"
        result = {}
        with open_regular(root, "archive.jsonl") as records:
            for line in records:
                event = json_object(line)["event"]
                if (event.get("run_id") != self.runtime.run_id or event.get("call_id") != key
                        or event.get("metadata", {}).get("execution_id") != execution_id):
                    continue
                for ref in event.get("artifacts", ()):
                    name = Path(ref["path"]).name
                    if name not in ("agentic-input.json", "agentic-diff.json"):
                        continue
                    raw = read_regular(root, ref["path"])
                    if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
                        raise ValueError(f"Invalid digest for {name}")
                    if name == "agentic-input.json":
                        result["session"] = str(UUID(json_object(raw)["session_id"]))
                    else:
                        result["diff"] = ref["path"]
        return result


def public_feedback(execution: dict, execution_info: dict, output: AdapterOutput, directory: Path) -> dict:
    """组装可公开的资源测量和 Profile 信息，正式评分由 benchmark 计算。"""
    feedback = _summarize_ranks(output)
    measurements = feedback["measurements"]
    measurements.update(
        execution_name=execution["name"], elapsed_seconds=execution_info["elapsed_seconds"],
        adapter_sha256=execution_info["adapter_sha256"],
    )
    if execution["profile"]:
        measurements["profiled_step_count"] = len(output.profiled_steps)
        feedback["profiles"] = [dict(directory=str(directory), summary=output.profile_summary,
                                     profile_artifacts=output.profile_artifacts)]
    return feedback


def _summarize_ranks(output: AdapterOutput) -> dict:
    """汇总所有 rank 的设备内存和主机 RSS 峰值。"""
    device = {
        str(rank.rank): dict(peak_allocated_bytes=rank.memory.peak_allocated_bytes,
                             peak_reserved_bytes=rank.memory.peak_reserved_bytes)
        for rank in output.ranks
    }
    host = {str(rank.rank): rank.peak_host_rss_bytes for rank in output.ranks}
    workload = output.workload
    measurements = dict(
        gbs=workload.gbs, mbs=workload.mbs, seq=workload.seq, world_size=output.world_size,
        allocator_conf=output.ranks[0].memory.allocator_conf,
        peak_rank_host_rss_bytes=max(host.values()),
    )
    for kind in ("allocated", "reserved"):
        measurements[f"peak_device_{kind}_bytes"] = max(rank[f"peak_{kind}_bytes"] for rank in device.values())
    return dict(measurements=measurements, device_memory_by_rank=device, host_rss_by_rank=host)
