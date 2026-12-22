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
from log import Progress, attempt_number, session_id
from long_term_memory import LongTermMemory
from prompts.checks import experience_history, load_experience, select_stage_experience
from prompts.adapter_protocol import AdapterOutput
from util import json_object, passed, require, write_readable_json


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
                context=dict(environment="unknown", model="unknown", dataset="unknown"), memories=[]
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
        model = dict(path=task.get("model_dir"), name=Path(task["model_dir"]).name)
        model_config = Path(task["model_dir"]) / "config.json"
        if model_config.is_file():
            try:
                config = json.loads(model_config.read_text(encoding="utf-8"))
                model.update(model_type=config.get("model_type"), architectures=config.get("architectures"))
            except (OSError, json.JSONDecodeError):
                model["config"] = "unavailable"
        context = dict(
            experiment_id=str(uuid4()),
            environment=dict(platform=platform.platform(), python=sys.version, packages=packages),
            model=model,
            dataset="unknown: task input does not identify a dataset",
        )
        write_readable_json(output / "experience.json", dict(context=context, memories=[]))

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

    def record_stage_memory(self, stage: str, session: str | None, fields: dict, *, user_prompt: str = "") -> None:
        """从阶段证据提取一条记忆，追加失败不影响阶段结果。"""
        started = time.monotonic()
        original = json.loads(self.path.read_text(encoding="utf-8"))
        document = self._document()
        memories = document["memories"]
        evaluation_id = fields.get("evaluation_id")
        if any(item["stage"] == stage and item["session_id"] == session
               and item.get("evaluation_id") == evaluation_id for item in memories):
            return
        chat_path = fields.get("chat")
        if "chat" not in fields and session is not None:
            chat_path = str(self.output / "chat" / stage / session)
        record = dict(
            stage=stage, run_id=getattr(self.runtime, "run_id", None), session_id=session,
            status=fields.get("status", "completed"),
            started_at=fields.get("started_at") or datetime.now().astimezone().isoformat(timespec="milliseconds"),
            duration_s=fields.get("duration_s"), attempt_id=fields.get("attempt_id"),
            parent_id=fields.get("parent_id"), candidate_id=fields.get("candidate_id"),
            evaluation_id=fields.get("evaluation_id"), result_summary=fields.get("result_summary"),
            evidence={**fields.get("evidence", {}), "chat": chat_path},
        )
        archive_session = session or str(uuid4())
        archive = self.output / "chat" / "experience" / archive_session
        record["evidence"]["memory_extraction_chat"] = str(archive)
        received_memory = {}
        if chat_path:
            context_path = Path(chat_path) / "memory-context.json"
            if context_path.is_file():
                received_memory = json.loads(context_path.read_text(encoding="utf-8"))
                record["evidence"]["memory_context"] = str(context_path)
        prompt = json.dumps(dict(experience_file=str(self.path), record=record), ensure_ascii=False, indent=2)
        try:
            exit_code, _ = run_agent(
                self.output, prompt, archive=archive, role="performance_experience", user_prompt=user_prompt,
                archive_outputs=False, variables={"experience": {
                    "short_term": select_stage_experience(memories, stage),
                    "long_term": received_memory.get("long_term", [])
                    if isinstance(received_memory, dict) else [],
                }},
            )
            if exit_code:
                raise ValueError(f"Stage memory extraction failed: {stage}/{session}")
            updated = self._document()
            if fields.get("duration_s") is None:
                updated["memories"][-1]["duration_s"] = round(time.monotonic() - started, 3)
                record["duration_s"] = updated["memories"][-1]["duration_s"]
            require(updated["context"] == document["context"], "Stage memory extractor changed experiment context")
            require(len(updated["memories"]) == len(memories) + 1, "Stage memory extractor must append one record")
            require(updated["memories"][:-1] == memories, "Stage memory extractor changed existing history")
            current = updated["memories"][-1]
            require(all(current.get(key) == value for key, value in record.items()),
                    "Stage memory extractor changed fixed stage metadata")
            write_readable_json(self.path, updated)
            self._archive_long_term()
        except BaseException:
            write_readable_json(self.path, original)
            raise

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
                timeout=300, variables={"experience": []},
            )
            if exit_code:
                raise ValueError(f"Long-term experience extraction failed: {reason}")
            candidates = json.loads((archive / "outputs" / "lessons.json").read_text(encoding="utf-8"))
            lesson_ids = store.publish_candidates(
                candidates, document, experiment_id=archived["experiment_id"],
                snapshot_sha256=archived["sha256"],
            )
            store.mark_summarized(archived["experiment_id"], archived["sha256"], lesson_ids)
            self.progress.write("long_term_memory", "summarized", experiment_id=archived["experiment_id"],
                                snapshot_sha256=archived["sha256"], lesson_ids=lesson_ids)
        except Exception as error:
            self.progress.write("long_term_memory", "summary_unavailable", error=str(error))
            print(f"Long-term experience unavailable: {error}", flush=True)

    def _document(self) -> dict:
        """读取新格式文档，并在内存中兼容旧 attempt 数组。"""
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            migrated = dict(
                context=dict(environment="unknown", model="unknown", dataset="unknown"),
                memories=experience_history(json.dumps(raw).encode(), self.output),
            )
            write_readable_json(self.path, migrated)
            return migrated
        context = raw.get("context", {})
        memories = experience_history(json.dumps(raw).encode(), self.output)
        return dict(context=context, memories=memories)

    def record(self, event):
        """父版本 Val 直接复用，将其评测 ID 交给框架一起归档。"""
        parent = (event.get("parent") or {}).get("snapshot_id")
        parent_val = self.runtime.validation_report(parent)["evaluation_id"] if parent else None
        self.runtime.record_experience(event, parent_val_evaluation=parent_val)

    def summarize(self, event: dict, user_prompt: str) -> None:
        """让反思 Agent 追加本轮经验；交付失败不改变正式评测和晋级结果。"""
        attempt = event["attempt_id"]
        number = attempt_number(attempt)
        try:
            existing = next((row for row in load_experience(self.output)
                             if row["stage"] == "experience" and row["run_id"] == self.runtime.run_id
                             and row["attempt_id"] == attempt), None)
            if existing:
                self.progress.write("experience", "reused", attempt=number, session_id=existing["session_id"])
                return
            inputs = self.collect_inputs(event)
            session = str(uuid4())
            self.record_stage_memory(
                "experience", session, dict(
                    status="completed", attempt_id=attempt, parent_id=inputs.parent_id,
                    candidate_id=inputs.candidate_id, result_summary=inputs.reason,
                    chat=str(self.output / "chat" / "experience" / session),
                    evidence={"attempt": str(self.output / "run" / "experience" / f"{attempt}-input.json"),
                              "diagnose_session_id": inputs.diagnose_session_id,
                              "optimize_session_id": inputs.optimize_session_id,
                              "evaluations": inputs.evaluations},
                ), user_prompt=user_prompt,
            )
            self.progress.write("experience", "completed", attempt=number, session_id=session)
        except Exception as error:
            self.progress.write("experience", "unavailable", attempt=number, error=str(error))
            print(f"Experience unavailable for {attempt}: {error}", flush=True)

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
