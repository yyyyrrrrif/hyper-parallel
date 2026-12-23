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

"""Store, retrieve, and version Co-RSI experience across experiments."""

import fcntl
import hashlib
import json
import math
import os
import re
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator
from urllib.parse import quote

MEMORY_ENV = "CO_RSI_MEMORY_DIR"
LESSON_FIELDS = (
    "problem", "applicable_stages", "conditions", "action", "mechanism", "observations", "limitations",
)
MAX_EVIDENCE_FILE_BYTES = 10 * 1024 * 1024
MAX_EVIDENCE_TOTAL_BYTES = 40 * 1024 * 1024
MAX_RETRIEVAL_ITEMS = 8
MAX_RETRIEVAL_BYTES = 12 * 1024
SHORT_TERM_METADATA_FIELDS = {
    "stage", "run_id", "session_id", "status", "started_at", "duration_s", "attempt_id", "parent_id",
    "candidate_id", "evaluation_id", "result_summary", "evidence",
}
SHORT_TERM_KNOWLEDGE_FIELDS = {
    "reference", "change", "expectation", "actual", "experience", "decision", "limitations",
}



BATCH_METADATA_FIELDS = {
    "memory_id", "type", "experiment_id", "run_id", "attempt_id", "status", "started_at", "duration_s",
    "parent_id", "candidate_id", "result_summary", "sources", "evidence",
}


def validate_batch_memory(record: dict) -> None:
    """Validate a batch record including its program-owned provenance."""
    if not isinstance(record, dict) or set(record) != BATCH_METADATA_FIELDS | SHORT_TERM_KNOWLEDGE_FIELDS:
        raise ValueError("Invalid batch memory fields")
    for key in ("memory_id", "experiment_id", "status", *SHORT_TERM_KNOWLEDGE_FIELDS):
        if not isinstance(record[key], str) or not record[key].strip():
            raise ValueError(f"Invalid batch field: {key}")
    if record["type"] not in ("prepare", "attempt", "repair"):
        raise ValueError("Invalid batch type")
    for key in ("run_id", "attempt_id", "parent_id", "candidate_id", "started_at"):
        if record[key] is not None and not isinstance(record[key], str):
            raise ValueError(f"Invalid batch field: {key}")
    duration = record["duration_s"]
    if duration is not None and (type(duration) not in (float, int) or not math.isfinite(duration) or duration < 0):
        raise ValueError("Invalid batch duration")
    if not isinstance(record["sources"], list) or not isinstance(record["evidence"], dict):
        raise ValueError("Invalid batch sources or evidence")
    for source in record["sources"]:
        if not isinstance(source, dict) or not isinstance(source.get("stage"), str):
            raise ValueError("Invalid batch stage source")
    if record["type"] != "prepare":
        prefix = "attempt" if record["type"] == "attempt" else "repair"
        if not re.fullmatch(prefix + r"-[0-9]+", record["attempt_id"] or ""):
            raise ValueError("Invalid batch iteration ID")

def _reject_json_constant(value: str) -> None:
    """Reject non-standard JSON numeric constants such as NaN and Infinity."""
    raise ValueError(f"Invalid JSON constant: {value}")


def _load_json(content: str | bytes) -> object:
    """Parse standard JSON while rejecting non-finite numeric extensions."""
    return json.loads(content, parse_constant=_reject_json_constant)


def _json_bytes(value: object) -> bytes:
    """Serialize finite JSON as readable UTF-8 with a trailing newline."""
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _atomic_json(path: Path, value: object) -> None:
    """Atomically replace a JSON file after syncing its contents."""
    _atomic_bytes(path, _json_bytes(value))


def _atomic_bytes(path: Path, content: bytes) -> None:
    """Atomically replace a file with bytes after syncing data and directory metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _read_json(path: Path, default: object) -> object:
    """Read a JSON file, returning a default only when it is absent."""
    try:
        return _load_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def _digest(data: bytes) -> str:
    """Return a stable SHA-256 digest."""
    return hashlib.sha256(data).hexdigest()


def _canonical(value: object) -> str:
    """Return canonical JSON used for stable IDs and comparisons."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _known(value: object) -> bool:
    """Return whether a condition is known rather than a placeholder."""
    if value is None:
        return False
    if isinstance(value, str):
        text = value.strip().casefold()
        if not text or text.startswith(("unknown", "unavailable", "未知", "待核实", "不适用")):
            return False
    return True


def _flatten(value: object, prefix: str = "") -> dict[str, object]:
    """Flatten nested mappings to dotted paths for condition matching."""
    if not isinstance(value, dict):
        return {prefix: value} if prefix else {}
    flattened = {}
    for key, item in value.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, dict):
            flattened.update(_flatten(item, path))
        else:
            flattened[path] = item
    return flattened


def _query_terms(value: str) -> set[str]:
    """Extract stable identifier and word tokens for lightweight retrieval."""
    terms = {term.casefold() for term in re.findall(r"[\w.-]+", value, flags=re.UNICODE) if len(term) > 1}
    for phrase in re.findall(r"[\u3400-\u9fff]+", value):
        terms.update(phrase[index:index + 2] for index in range(len(phrase) - 1))
    return terms


class LongTermMemory:
    """Manage durable experiment snapshots and versioned cross-run lessons."""

    def __init__(self, root: Path):
        """Bind a long-term memory directory.

        Args:
            root: Directory configured by ``CO_RSI_MEMORY_DIR``.
        """
        self.root = root.expanduser().resolve()
        self.experiments = self.root / "experiments"
        self.lessons = self.root / "lessons"
        self.experiments.mkdir(parents=True, exist_ok=True)
        self.lessons.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_environment(cls) -> "LongTermMemory | None":
        """Create storage when the optional memory directory is configured."""
        value = os.environ.get(MEMORY_ENV, "").strip()
        return cls(Path(value)) if value else None

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Serialize updates from concurrent Co-RSI experiments."""
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / ".lock").open("a+b") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def _experiment_id(self, document: dict, source: Path) -> str:
        """Return a stable experiment ID, including for legacy short-term files."""
        context = document.get("context", {})
        explicit = context.get("experiment_id") if isinstance(context, dict) else None
        if (isinstance(explicit, str) and re.fullmatch(r"[A-Za-z0-9._-]{1,128}", explicit)
                and explicit not in (".", "..")):
            return explicit
        runs = sorted({item.get("run_id") for item in document.get("memories", []) if item.get("run_id")})
        identity = f"{source.resolve()}\0{','.join(runs)}"
        return f"legacy-{_digest(identity.encode())[:24]}"

    def _collect_evidence(self, document: dict, source: Path, experiment_dir: Path) -> list[dict]:
        """Copy bounded JSON and Markdown evidence referenced inside the experiment."""
        root = source.parent.resolve()
        candidates = set()

        def visit(value: object) -> None:
            if isinstance(value, dict):
                for nested in value.values():
                    visit(nested)
            elif isinstance(value, list):
                for nested in value:
                    visit(nested)
            elif isinstance(value, str):
                path = Path(value).expanduser()
                if not path.is_absolute():
                    path = root / path
                try:
                    resolved = path.resolve(strict=True)
                    resolved.relative_to(root)
                except (OSError, ValueError):
                    return
                if any(part.lower() in ("chat", "profile", "profiles") for part in resolved.relative_to(root).parts):
                    return
                if resolved.is_file() and resolved.suffix.lower() in (".json", ".md"):
                    candidates.add(resolved)
                elif resolved.is_dir():
                    for child in resolved.rglob("*"):
                        try:
                            safe_child = child.resolve(strict=True)
                            safe_child.relative_to(root)
                        except (OSError, ValueError):
                            continue
                        if (safe_child.is_file() and safe_child.suffix.lower() in (".json", ".md")
                                and not any(part.lower() in ("chat", "profile", "profiles")
                                            for part in safe_child.relative_to(root).parts)):
                            candidates.add(safe_child)

        visit([{"evidence": memory.get("evidence", {}), "sources": memory.get("sources", [])}
               for memory in document.get("memories", [])])
        archived = []
        copied = 0
        for path in sorted(candidates):
            try:
                if path.stat().st_size > MAX_EVIDENCE_FILE_BYTES:
                    continue
                data = path.read_bytes()
            except OSError:
                continue
            if not data or len(data) > MAX_EVIDENCE_FILE_BYTES or copied + len(data) > MAX_EVIDENCE_TOTAL_BYTES:
                continue
            digest = _digest(data)
            relative = Path("evidence") / f"{digest}{path.suffix.lower()}"
            destination = experiment_dir / relative
            if not destination.is_file() or _digest(destination.read_bytes()) != digest:
                _atomic_bytes(destination, data)
            copied += len(data)
            archived.append({
                "source_path": str(path), "archive_path": str(relative), "sha256": digest, "size_bytes": len(data),
            })
        return archived

    def read_evidence(self, experiment_id: str, digest: str) -> bytes:
        """Read archived evidence only after validating its content digest.

        Args:
            experiment_id: Stable ID of the source experiment.
            digest: SHA-256 digest recorded in that experiment manifest.

        Returns:
            The verified evidence bytes.

        Raises:
            ValueError: If the reference is absent, escapes its archive, or fails digest validation.
        """
        if (not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", experiment_id) or experiment_id in (".", "..")
                or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise ValueError("Invalid experiment ID or evidence digest")
        experiment_dir = self.experiments / experiment_id
        manifest = _read_json(experiment_dir / "manifest.json", {})
        evidence = manifest.get("evidence", []) if isinstance(manifest, dict) else []
        reference = next((item for item in evidence
                          if isinstance(item, dict) and item.get("sha256") == digest), None)
        if reference is None:
            raise ValueError("Evidence digest is not present in the experiment manifest")
        try:
            relative = Path(reference["archive_path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Evidence archive path must stay within its experiment")
            path = (experiment_dir / relative).resolve()
            path.relative_to(experiment_dir.resolve())
            data = path.read_bytes()
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ValueError("Archived evidence is unavailable") from error
        if _digest(data) != digest:
            raise ValueError("Archived evidence digest mismatch")
        return data

    def archive_experiment(self, experience_path: Path) -> dict:
        """Archive a validated short-term snapshot idempotently and rebuild the index."""
        source = experience_path.resolve()
        raw = source.read_bytes()
        document = _load_json(raw)
        if (not isinstance(document, dict) or set(document) not in ({"context", "memories"}, {"schema_version", "context", "memories"})
                or not isinstance(document.get("context"), dict) or not isinstance(document.get("memories"), list)):
            raise ValueError(f"Invalid short-term experience document: {source}")
        if document.get("schema_version", 1) not in (1, 2):
            raise ValueError("Unsupported memory schema version")
        context = document["context"]
        if not {"environment", "model", "dataset"} <= context.keys():
            raise ValueError("Short-term experience context is incomplete")
        if context.get("experiment_id") is not None and not isinstance(context["experiment_id"], str):
            raise ValueError("Short-term experiment_id must be a string")
        identities = set()
        for memory in document["memories"]:
            if isinstance(memory, dict) and "memory_id" in memory:
                validate_batch_memory(memory)
                if memory["experiment_id"] != context.get("experiment_id"):
                    raise ValueError("Batch belongs to another experiment")
                identity = ("batch", memory["memory_id"])
                if identity in identities:
                    raise ValueError("Duplicate batch identity")
                identities.add(identity)
                continue
            if (not isinstance(memory, dict)
                    or set(memory) != SHORT_TERM_METADATA_FIELDS | SHORT_TERM_KNOWLEDGE_FIELDS):
                raise ValueError("Invalid stage memory in short-term experience document")
            if not isinstance(memory.get("stage"), str) or not memory["stage"].strip():
                raise ValueError("Short-term stage must be non-empty text")
            if not isinstance(memory.get("status"), str) or not memory["status"].strip():
                raise ValueError("Short-term status must be non-empty text")
            run_id = memory.get("run_id")
            session = memory.get("session_id")
            evaluation_id = memory.get("evaluation_id")
            if run_id is not None and not isinstance(run_id, str):
                raise ValueError("Short-term run_id must be a string or null")
            if session is not None and (not isinstance(session, str) or not session.strip()):
                raise ValueError("Short-term session_id must be a non-empty string or null")
            if session is None and (not isinstance(evaluation_id, str) or not evaluation_id.strip()):
                raise ValueError("Short-term evaluation without chat requires evaluation_id")
            if memory.get("started_at") is not None and not isinstance(memory["started_at"], str):
                raise ValueError("Short-term started_at must be a string or null")
            duration = memory.get("duration_s")
            if (duration is not None and
                    (type(duration) not in (int, float) or not math.isfinite(duration) or duration < 0)):
                raise ValueError("Short-term duration_s must be a finite non-negative number or null")
            if any(memory.get(field) is not None and not isinstance(memory[field], str)
                   for field in ("attempt_id", "parent_id", "candidate_id", "evaluation_id")):
                raise ValueError("Short-term attempt, snapshot and evaluation IDs must be strings or null")
            if any(not isinstance(memory.get(field), str) or not memory[field].strip()
                   for field in SHORT_TERM_KNOWLEDGE_FIELDS):
                raise ValueError("Short-term knowledge fields must be non-empty text")
            if not isinstance(memory.get("evidence"), (dict, list)):
                raise ValueError("Short-term evidence must be an object or array")
            identity = (memory.get("run_id"), memory["stage"], session, evaluation_id)
            if identity in identities:
                raise ValueError(f"Duplicate short-term memory identity: {identity}")
            identities.add(identity)
        source_digest = _digest(raw)
        experiment_id = self._experiment_id(document, source)
        experiment_dir = self.experiments / experiment_id
        snapshot = experiment_dir / "snapshots" / f"{source_digest}.json"
        with self._locked():
            if not snapshot.is_file() or _digest(snapshot.read_bytes()) != source_digest:
                _atomic_bytes(snapshot, raw)
            evidence = self._collect_evidence(document, source, experiment_dir)
            manifest_path = experiment_dir / "manifest.json"
            manifest = _read_json(manifest_path, {"experiment_id": experiment_id, "snapshots": [], "evidence": []})
            if not isinstance(manifest, dict) or manifest.get("experiment_id") != experiment_id:
                raise ValueError(f"Invalid experiment manifest: {manifest_path}")
            hashes = manifest.setdefault("snapshots", [])
            if source_digest not in hashes:
                hashes.append(source_digest)
            existing_evidence = {item["sha256"] for item in manifest.setdefault("evidence", [])}
            for item in evidence:
                if item["sha256"] not in existing_evidence:
                    manifest["evidence"].append(item)
                    existing_evidence.add(item["sha256"])
            manifest.update(
                latest_snapshot=source_digest,
                context=document["context"],
                latest_source_path=str(source),
                updated_at=datetime.now().astimezone().isoformat(timespec="seconds"),
            )
            _atomic_json(manifest_path, manifest)
            self.rebuild_index_locked()
        return {"experiment_id": experiment_id, "snapshot": str(snapshot), "sha256": source_digest}

    @staticmethod
    def validate_lesson(lesson: object) -> dict:
        """Validate Agent-proposed knowledge fields and normalize stages."""
        if not isinstance(lesson, dict):
            raise ValueError("Lesson candidate must be an object")
        expected = set(LESSON_FIELDS) | {"source_record_ids"}
        if set(lesson) != expected:
            raise ValueError(f"Lesson fields must be exactly {sorted(expected)}")
        for field in ("problem", "action", "mechanism", "observations", "limitations"):
            if not isinstance(lesson[field], str) or not lesson[field].strip():
                raise ValueError(f"Lesson {field} must be non-empty text")
        stages = lesson["applicable_stages"]
        if (not isinstance(stages, list) or not stages
                or any(not isinstance(stage, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", stage) for stage in stages)):
            raise ValueError("Lesson applicable_stages must contain stage names")
        if len(stages) != len(set(stages)):
            raise ValueError("Lesson applicable_stages contains duplicates")
        if not isinstance(lesson["conditions"], dict):
            raise ValueError("Lesson conditions must be an object")
        source_ids = lesson["source_record_ids"]
        if (not isinstance(source_ids, list) or not source_ids
                or any(not isinstance(source_id, str) or not source_id.strip() for source_id in source_ids)):
            raise ValueError("Lesson source_record_ids must be non-empty")
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("Lesson source_record_ids contains duplicates")
        _canonical(lesson)
        return {field: lesson[field] for field in LESSON_FIELDS} | {"source_record_ids": source_ids}

    @staticmethod
    def source_record_ids(document: dict, experiment_id: str) -> set[str]:
        """Build allowable source identifiers from program-owned stage metadata."""
        sources = set()
        for memory in document.get("memories", []):
            if "memory_id" in memory:
                sources.add(":".join(quote(value, safe="") for value in (
                    experiment_id, "batch", memory["memory_id"])))
                continue
            identity = str(memory.get("session_id") or memory.get("evaluation_id") or "unknown")
            fields = (
                experiment_id,
                str(memory.get("run_id") or "unknown-run"),
                str(memory["stage"]),
                identity,
                str(memory.get("attempt_id") or "no-attempt"),
                str(memory.get("parent_id") or "no-parent"),
                str(memory.get("candidate_id") or "no-candidate"),
                str(memory.get("evaluation_id") or "no-evaluation"),
            )
            sources.add(":".join(quote(field, safe="") for field in fields))
        return sources

    def publish_candidates(self, candidates: object, document: dict, *, experiment_id: str,
                           snapshot_sha256: str) -> list[str]:
        """Validate, deduplicate, version, and publish extracted lessons."""
        if not re.fullmatch(r"[0-9a-f]{64}", snapshot_sha256):
            raise ValueError("Invalid source snapshot digest")
        if not isinstance(candidates, list):
            raise ValueError("Long-term lesson output must be a JSON array")
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", experiment_id) or experiment_id in (".", ".."):
            raise ValueError("Invalid experiment ID")
        snapshot = self.experiments / experiment_id / "snapshots" / f"{snapshot_sha256}.json"
        archived_bytes = snapshot.read_bytes()
        if _digest(archived_bytes) != snapshot_sha256 or _load_json(archived_bytes) != document:
            raise ValueError("Lesson document does not match the archived snapshot")
        allowed_sources = self.source_record_ids(document, experiment_id)
        lessons = [self.validate_lesson(candidate) for candidate in candidates]
        if any(not set(lesson["source_record_ids"]) <= allowed_sources for lesson in lessons):
            raise ValueError("Lesson cites stage records outside the archived experiment")
        published = []
        with self._locked():
            for lesson in lessons:
                key = {
                    "problem": " ".join(lesson["problem"].casefold().split()),
                    "applicable_stages": sorted(lesson["applicable_stages"]),
                    "conditions": lesson["conditions"],
                    "action": " ".join(lesson["action"].casefold().split()),
                }
                lesson_id = _digest(_canonical(key).encode())[:24]
                directory = self.lessons / lesson_id
                current_path = directory / "current.json"
                current = _read_json(current_path, None)
                if current is None:
                    version_number = 1
                    combined_sources = sorted(set(lesson["source_record_ids"]))
                    combined_snapshots = [snapshot_sha256]
                    source_batches = [{
                        "experiment_id": experiment_id,
                        "snapshot_sha256": snapshot_sha256,
                        "source_record_ids": sorted(set(lesson["source_record_ids"])),
                    }]
                    history = []
                else:
                    if not isinstance(current, dict) or current.get("id") != lesson_id:
                        raise ValueError(f"Invalid long-term lesson: {current_path}")
                    if all(current.get(field) == lesson[field] for field in LESSON_FIELDS):
                        combined_sources = sorted(set(current.get("source_record_ids", ()))
                                                   | set(lesson["source_record_ids"]))
                        combined_snapshots = sorted(set(current.get("source_snapshots", ())) | {snapshot_sha256})
                        if (combined_sources == current.get("source_record_ids", [])
                                and combined_snapshots == current.get("source_snapshots", [])):
                            published.append(lesson_id)
                            continue
                    else:
                        combined_sources = sorted(set(current.get("source_record_ids", ()))
                                                   | set(lesson["source_record_ids"]))
                        combined_snapshots = sorted(set(current.get("source_snapshots", ())) | {snapshot_sha256})
                    version_number = int(current.get("version", 0)) + 1
                    history = list(current.get("history", []))
                    history.append({"version": current["version"], "sha256": current["content_sha256"]})
                    source_batches = list(current.get("source_batches", []))
                    batch = {
                        "experiment_id": experiment_id,
                        "snapshot_sha256": snapshot_sha256,
                        "source_record_ids": sorted(set(lesson["source_record_ids"])),
                    }
                    if batch not in source_batches:
                        source_batches.append(batch)
                content = {field: lesson[field] for field in LESSON_FIELDS}
                content["source_record_ids"] = combined_sources
                content["source_snapshots"] = combined_snapshots
                content["source_batches"] = source_batches
                record = {
                    "id": lesson_id,
                    "version": version_number,
                    **content,
                    "independent_experiment_count": len({item.split(":", 1)[0] for item in combined_sources}),
                    "evidence_status": "candidate",
                    "conflicts_with": [],
                    "history": history,
                }
                record["content_sha256"] = _digest(_canonical(content).encode())
                version_path = directory / "versions" / f"v{version_number:04d}.json"
                _atomic_json(version_path, record)
                _atomic_json(current_path, record)
                published.append(lesson_id)
            self._mark_conflicts_locked()
            self.rebuild_index_locked()
        return published

    def _mark_conflicts_locked(self) -> None:
        """Flag same-problem, overlapping-stage lessons with different actions."""
        rows = []
        for path in self.lessons.glob("*/current.json"):
            lesson = _read_json(path, None)
            if isinstance(lesson, dict):
                rows.append((path, lesson))
        conflicts = {lesson["id"]: set() for _, lesson in rows}
        for index, (_, left) in enumerate(rows):
            for _, right in rows[index + 1:]:
                left_problem = " ".join(left["problem"].casefold().split())
                right_problem = " ".join(right["problem"].casefold().split())
                same_problem = left_problem == right_problem
                overlapping = bool(set(left["applicable_stages"]) & set(right["applicable_stages"]))
                left_conditions = _flatten(left.get("conditions", {}))
                right_conditions = _flatten(right.get("conditions", {}))
                incompatible = any(
                    _known(left_value) and _known(right_conditions[key])
                    and _canonical(left_value) != _canonical(right_conditions[key])
                    for key, left_value in left_conditions.items() if key in right_conditions
                )
                if same_problem and overlapping and not incompatible and left["action"] != right["action"]:
                    conflicts[left["id"]].add(right["id"])
                    conflicts[right["id"]].add(left["id"])
        for path, lesson in rows:
            expected = sorted(conflicts[lesson["id"]])
            if lesson.get("conflicts_with", []) != expected:
                lesson["conflicts_with"] = expected
                self._write_revision(path.parent, lesson)

    @staticmethod
    def _write_revision(directory: Path, lesson: dict) -> None:
        """Store conflict metadata as a new immutable lesson revision."""
        version_number = int(lesson["version"]) + 1
        previous = {"version": lesson["version"], "sha256": lesson["content_sha256"]}
        updated = dict(lesson)
        updated["version"] = version_number
        updated["history"] = [*lesson.get("history", []), previous]
        version_path = directory / "versions" / f"v{version_number:04d}.json"
        _atomic_json(version_path, updated)
        _atomic_json(directory / "current.json", updated)

    def rebuild_index_locked(self) -> None:
        """Rebuild the derived index from experiment manifests and lesson heads."""
        experiment_rows = []
        for path in sorted(self.experiments.glob("*/manifest.json")):
            item = _read_json(path, None)
            if isinstance(item, dict):
                experiment_rows.append({
                    "experiment_id": item.get("experiment_id"),
                    "latest_snapshot": item.get("latest_snapshot"),
                    "updated_at": item.get("updated_at"),
                    "path": str(path.relative_to(self.root)),
                })
        lesson_rows = []
        for path in sorted(self.lessons.glob("*/current.json")):
            item = _read_json(path, None)
            if isinstance(item, dict):
                lesson_rows.append({
                    "id": item.get("id"), "version": item.get("version"),
                    "applicable_stages": item.get("applicable_stages", []),
                    "problem": item.get("problem", ""), "evidence_status": item.get("evidence_status"),
                    "independent_experiment_count": item.get("independent_experiment_count", 0),
                    "path": str(path.relative_to(self.root)),
                })
        _atomic_json(self.root / "index.json", {"experiments": experiment_rows, "lessons": lesson_rows})

    def retrieve(self, stage: str | None, context: dict, query: str = "") -> list[dict]:
        """Retrieve stage-compatible lessons whose known conditions do not conflict."""
        current = _flatten(context)
        terms = _query_terms(query + " " + _canonical(context))
        ranked = []
        for path in self.lessons.glob("*/current.json"):
            lesson = _read_json(path, None)
            if not isinstance(lesson, dict) or (stage is not None and stage not in lesson.get("applicable_stages", [])):
                continue
            source_batches = lesson.get("source_batches", [])
            if not source_batches:
                continue
            available_batches = []
            for batch in source_batches:
                try:
                    source_path = (self.experiments / batch["experiment_id"] / "snapshots"
                                   / f"{batch['snapshot_sha256']}.json")
                    source_path.resolve().relative_to(self.experiments.resolve())
                    data = source_path.read_bytes()
                except (OSError, ValueError, KeyError, TypeError):
                    continue
                if _digest(data) == batch["snapshot_sha256"]:
                    available_batches.append(batch)
            if source_batches and not available_batches:
                continue
            conditions = _flatten(lesson.get("conditions", {}))
            matched = 0
            unverified = []
            mismatch = False
            for key, expected in conditions.items():
                if not _known(expected):
                    unverified.append(key)
                    continue
                actual = current.get(key)
                if not _known(actual):
                    unverified.append(key)
                elif _canonical(actual) != _canonical(expected):
                    mismatch = True
                    break
                else:
                    matched += 1
            if mismatch:
                continue
            body = " ".join(str(lesson.get(key, "")) for key in ("problem", "action", "mechanism", "observations"))
            overlap = len(terms & _query_terms(body))
            score = (matched, -len(unverified), overlap, lesson.get("independent_experiment_count", 0),
                     len(lesson.get("source_record_ids", ())))
            item = {
                "id": lesson["id"], "version": lesson["version"], "problem": lesson["problem"],
                "applicable_stages": lesson["applicable_stages"], "conditions": lesson["conditions"],
                "condition_match": "unverified" if unverified else "matched",
                "unverified_conditions": unverified, "action": lesson["action"], "mechanism": lesson["mechanism"],
                "observations": lesson["observations"], "limitations": lesson["limitations"],
                "sources": lesson.get("source_record_ids", []),
                "source_snapshots": lesson.get("source_snapshots", []),
                "source_archives": [
                    str(self.experiments / batch["experiment_id"] / "snapshots"
                        / f"{batch['snapshot_sha256']}.json")
                    for batch in available_batches
                ],
                "source_availability": "complete" if len(available_batches) == len(source_batches) else "partial",
                "independent_experiment_count": len({batch["experiment_id"] for batch in available_batches}),
                "evidence_status": "candidate",
                "conflicts_with": lesson.get("conflicts_with", []),
            }
            ranked.append((score, item))
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        selected = []
        for _, item in ranked:
            if len(selected) >= MAX_RETRIEVAL_ITEMS or len(_json_bytes([*selected, item])) > MAX_RETRIEVAL_BYTES:
                continue
            selected.append(item)
        return selected

    def mark_summarized(self, experiment_id: str, snapshot_digest: str, lesson_ids: list[str]) -> None:
        """Record successful extraction against a specific archived snapshot."""
        manifest_path = self.experiments / experiment_id / "manifest.json"
        with self._locked():
            manifest = _read_json(manifest_path, None)
            if not isinstance(manifest, dict) or snapshot_digest not in manifest.get("snapshots", []):
                raise ValueError("Cannot mark an unarchived snapshot as summarized")
            summaries = manifest.setdefault("summaries", {})
            summaries[snapshot_digest] = {"lesson_ids": sorted(set(lesson_ids)), "completed_at": time.time()}
            _atomic_json(manifest_path, manifest)
            self.rebuild_index_locked()

    def is_summarized(self, experiment_id: str, snapshot_digest: str) -> bool:
        """Check whether a particular immutable snapshot already has a summary."""
        manifest_path = self.experiments / experiment_id / "manifest.json"
        manifest = _read_json(manifest_path, {})
        summaries = manifest.get("summaries", {}) if isinstance(manifest, dict) else {}
        return isinstance(summaries, dict) and snapshot_digest in summaries


def prompt_memories(output: Path, stage: str, short_term: list[dict], query: str = "") -> dict:
    """Build clearly separated short-term and cross-experiment prompt context."""
    try:
        if not os.environ.get(MEMORY_ENV, "").strip():
            return {"short_term": short_term, "long_term": [], "long_term_status": "disabled"}
        store = LongTermMemory.from_environment()
        document = _read_json(output / "experience.json", {})
        context = document.get("context", {}) if isinstance(document, dict) else {}
        retrieval_stage = None if stage == "experience" else stage
        long_term = (store.retrieve(retrieval_stage, context, query)
                     if store is not None and isinstance(context, dict) else [])
        return {"short_term": short_term, "long_term": long_term, "long_term_status": "available"}
    except (OSError, ValueError, TypeError):
        return {"short_term": short_term, "long_term": [], "long_term_status": "unavailable"}
