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
from typing import Iterator, Optional, Union
from urllib.parse import quote

MEMORY_ENV = "CO_RSI_MEMORY_DIR"
LESSON_FIELDS = (
    "problem", "applicable_stages", "conditions", "action", "mechanism", "observations", "limitations",
)
KNOWLEDGE_SCHEMA_VERSION = 1
CATEGORY_SCHEMA_VERSION = 1
CATEGORIES = {
    "model_integration": {
        "architecture_support", "model_wiring", "checkpoint_loading", "adapter_implementation",
        "framework_compatibility",
    },
    "precision_validation": {
        "numerical_mismatch", "distributed_consistency", "loss_gradient", "dtype_precision",
        "replay_reproducibility",
    },
    "performance_optimization": {
        "operator_fusion", "kernel_optimization", "compute_efficiency", "memory_capacity_oom",
        "memory_bandwidth", "communication_efficiency", "communication_overlap", "runtime_configuration",
        "profiling_measurement", "performance_regression",
    },
    "parallel_strategy": {
        "data_parallel", "fsdp_hsdp", "tensor_parallel", "pipeline_parallel", "expert_parallel",
        "context_parallel", "hybrid_layout", "mesh_topology", "load_balance",
    },
    "evaluation_infrastructure": {
        "worker_failure", "device_failure", "communication_failure", "timeout_resource",
        "dependency_environment", "evaluation_configuration", "benchmark_protocol", "report_integrity",
    },
    "orchestration_memory": {
        "baseline_repair", "candidate_promotion", "retry_recovery", "time_budget", "memory_retrieval",
        "memory_curation", "memory_feedback",
    },
    "general": {"unclassified"},
}
LESSON_CURATION_TYPES = {"ADD", "ATTACH_EVIDENCE", "REFINE", "KEEP_SEPARATE", "NOOP"}
CURATION_TYPE_ALIASES = ("type", "op", "operation")
CURATION_OPERATION_FIELDS = {
    "ADD": {"type", "candidate_index", "category", "subcategory", "reason"},
    "KEEP_SEPARATE": {"type", "candidate_index", "category", "subcategory", "related_id", "reason"},
    "ATTACH_EVIDENCE": {"type", "candidate_index", "target_id", "reason"},
    "REFINE": {"type", "candidate_index", "target_id", "category", "subcategory", "content", "reason"},
    "NOOP": {"type", "candidate_index", "reason"},
}
# Hardware/software compatibility stays hard. Model architecture, aliases, and scale
# are advisory so lessons can transfer across model families and sizes.
TRANSFERABLE_CONDITION_PREFIXES = (
    "model.family", "model.name", "model.path", "model.parameter_scale",
    "model.parameter_count", "model.structure.",
    "model.num_parameters", "model.num_layers", "model.hidden_size", "model.intermediate_size", "workload.",
)
TRANSFER_SCOPES = {"model_agnostic", "component_pattern", "architecture_family", "model_specific"}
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


def _load_json(content: Union[str, bytes]) -> object:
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


_FINGERPRINT_FIELDS = ("vendor", "model", "dies_per_chip", "hbm_per_die", "dies_per_node")
HARDWARE_REGISTRY = {
    "huawei_ascend_910b4": {
        "vendor": "huawei", "model": "ascend_910b4", "family": "ascend_910",
        "aliases": ("huawei ascend 910b4", "ascend 910b4", "huawei 910b4", "910b4"),
    },
    "huawei_ascend_910b": {
        "vendor": "huawei", "model": "ascend_910b", "family": "ascend_910",
        "aliases": ("huawei ascend 910b", "ascend 910b", "huawei 910b"),
    },
    "huawei_ascend_910b3": {
        "vendor": "huawei", "model": "ascend_910b3", "family": "ascend_910",
        "aliases": ("huawei ascend 910b3", "ascend 910b3", "huawei 910b3", "910b3"),
    },
    "huawei_ascend_910b5": {
        "vendor": "huawei", "model": "ascend_910b5", "family": "ascend_910",
        "aliases": ("huawei ascend 910b5", "ascend 910b5", "huawei 910b5", "910b5"),
    },
    "nvidia_h100": {
        "vendor": "nvidia", "model": "h100", "family": "nvidia_hopper",
        "aliases": ("nvidia h100", "h100", "h100 gpu"),
    },
    "nvidia_a100": {
        "vendor": "nvidia", "model": "a100", "family": "nvidia_ampere",
        "aliases": ("nvidia a100", "a100", "a100 gpu"),
    },
    "nvidia_a800": {
        "vendor": "nvidia", "model": "a800", "family": "nvidia_ampere",
        "aliases": ("nvidia a800", "a800", "a800 gpu"),
    },
}


def _hardware_alias(value: object) -> str:
    """Normalize a hardware label for exact lookup in the program registry."""
    return re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).strip()


def _registered_hardware(value: object) -> tuple[str, dict] | None:
    """Resolve structured or free-text hardware through the standard registry."""
    candidates = []
    if isinstance(value, dict):
        vendor = value.get("vendor")
        model = value.get("model")
        device = value.get("device")
        if _known(vendor) and _known(model):
            candidates.extend((f"{vendor} {model}", f"{model} {vendor}", model))
        if _known(device):
            candidates.append(device)
    else:
        candidates.append(value)
        parsed = _parse_hardware_text(value)
        if _known(parsed.get("vendor")) and _known(parsed.get("model")):
            candidates.extend((f"{parsed['vendor']} {parsed['model']}", parsed["model"]))
    aliases = {
        _hardware_alias(alias): (hardware_id, definition)
        for hardware_id, definition in HARDWARE_REGISTRY.items()
        for alias in definition["aliases"]
    }
    for candidate in candidates:
        match = aliases.get(_hardware_alias(candidate))
        if match is not None:
            return match
    return None


def _parse_hardware_text(value: object) -> dict:
    """Parse free-text attributes without deciding canonical vendor/model identity."""
    text = " ".join(str(value).split())
    head = re.fullmatch(r"(?P<vendor>[^()]+?)\s+(?P<model>[^()]+?)(?:\s*\((?P<attrs>.*)\))?", text)
    if head is None:
        return {"device": text}
    fingerprint = dict(
        vendor=head.group("vendor").strip().casefold(),
        model=head.group("model").strip().casefold(),
    )
    for part in (head.group("attrs") or "").split(","):
        item = part.strip()
        if not item:
            continue
        match = re.fullmatch(r"(\d+)\s*die(?:s)?\s*/\s*chip", item, re.IGNORECASE)
        if match is not None:
            fingerprint["dies_per_chip"] = int(match.group(1))
            continue
        match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(GiB|GB)\s*HBM\s*/\s*die", item, re.IGNORECASE)
        if match is not None:
            number = float(match.group(1))
            number_text = str(int(number)) if number.is_integer() else str(number)
            fingerprint["hbm_per_die"] = f"{number_text}{match.group(2).casefold()}"
            continue
        match = re.fullmatch(r"(\d+)\s*die(?:s)?\s*/\s*node", item, re.IGNORECASE)
        if match is not None:
            fingerprint["dies_per_node"] = int(match.group(1))
    return fingerprint


def _hardware_fingerprint(value: object) -> dict:
    """Return a registered or fallback structured identity for hardware."""
    if isinstance(value, dict) and isinstance(value.get("fingerprint"), dict):
        value = value["fingerprint"]
    registered = _registered_hardware(value)
    if registered is not None:
        hardware_id, definition = registered
        parsed = _parse_hardware_text(value.get("device") if isinstance(value, dict) and value.get("device")
                                      else value)
        return {"hardware_id": hardware_id, "vendor": definition["vendor"], "model": definition["model"],
                "family": definition["family"],
                **{field: parsed[field] for field in _FINGERPRINT_FIELDS[2:] if field in parsed}}
    if isinstance(value, dict):
        if _known(value.get("device")):
            return _hardware_fingerprint(value["device"])
        fingerprint = {field: value[field] for field in _FINGERPRINT_FIELDS if _known(value.get(field))}
        return fingerprint or {"device": _canonical(value)}
    return _parse_hardware_text(value)


def _fingerprint_conditions(conditions: dict) -> dict:
    """Rewrite a legacy device condition into its structured fingerprint."""
    flat = _flatten(conditions)
    explicit = {}
    legacy = None
    for key, value in flat.items():
        if key in ("environment.hardware.device", "environment.hardware.fingerprint"):
            legacy = value
        elif key in ("environment.hardware.vendor", "environment.hardware.model"):
            explicit[key] = value
        else:
            explicit[key] = value
    if legacy is None:
        structured = {}
        for field in ("vendor", "model", "device"):
            key = f"environment.hardware.{field}"
            if _known(flat.get(key)):
                structured[field] = flat[key]
        if structured:
            legacy = structured
        else:
            structured = {}
            for field in _FINGERPRINT_FIELDS:
                key = f"environment.hardware.fingerprint.{field}"
                if _known(flat.get(key)):
                    structured[field] = flat[key]
            if structured:
                legacy = structured
    if legacy is None:
        return explicit
    derived = _flatten({"environment": {"hardware": {"fingerprint": _hardware_fingerprint(legacy)}}})
    return {**derived, **explicit}


def _context_with_fingerprint(context: dict) -> dict:
    """Flatten context and expose the same fingerprint used by conditions."""
    current = _flatten(context)
    device = current.get("environment.hardware.device")
    if _known(device):
        derived = _flatten({"environment": {"hardware": {"fingerprint": _hardware_fingerprint(device)}}})
        for key, value in derived.items():
            current.setdefault(key, value)
    else:
        hardware = context.get("environment", {}).get("hardware", {}) if isinstance(context, dict) else {}
        if isinstance(hardware, dict) and hardware:
            derived = _flatten({"environment": {"hardware": {"fingerprint": _hardware_fingerprint(hardware)}}})
            for key, value in derived.items():
                current.setdefault(key, value)
    return current


def _condition_is_transferable(path: str) -> bool:
    """Return whether a condition mismatch can lower rank without excluding the lesson."""
    return any(path == prefix or path.startswith(prefix + ".") or (prefix.endswith(".") and path.startswith(prefix))
               for prefix in TRANSFERABLE_CONDITION_PREFIXES)


def _condition_value(context: dict, dotted_path: str) -> object:
    """Read one dotted condition path from a nested experiment context."""
    if dotted_path in context:
        return context[dotted_path]
    value: object = context
    for component in dotted_path.split("."):
        if not isinstance(value, dict) or component not in value:
            return None
        value = value[component]
    return value


def _condition_match(conditions: dict, context: dict) -> dict:
    """Separate hard conflicts from known-but-transferable condition differences."""
    conditions = _fingerprint_conditions(conditions)
    context = _context_with_fingerprint(context)
    hard_matched = 0
    transferable_matched = 0
    mismatches = []
    unverified = []
    for key, expected in _flatten(conditions).items():
        if key == "model.transfer_scope":
            continue
        actual = _condition_value(context, key)
        if not _known(expected) or not _known(actual):
            unverified.append(key)
            continue
        if _canonical(actual) == _canonical(expected):
            if _condition_is_transferable(key):
                transferable_matched += 1
            else:
                hard_matched += 1
            continue
        if not _condition_is_transferable(key):
            return {"compatible": False}
        mismatches.append({"path": key, "expected": expected, "actual": actual})
    if mismatches:
        status = "transferable_unverified" if unverified else "transferable"
    else:
        status = "unverified" if unverified else "matched"
    return {
        "compatible": True, "status": status, "hard_matched": hard_matched,
        "transferable_matched": transferable_matched, "mismatches": mismatches, "unverified": unverified,
    }


def _structure_similarity(conditions: dict, context: dict) -> dict:
    """Score declared model-structure requirements without treating differences as conflicts."""
    requirements = {
        key: value for key, value in _flatten(conditions).items() if key.startswith("model.structure.")
    }
    if not requirements:
        return {"score": 0.0, "matched": [], "mismatches": [], "unverified": []}
    context = _context_with_fingerprint(context)
    matched = []
    mismatches = []
    unverified = []
    scores = []
    for path, expected in requirements.items():
        actual = _condition_value(context, path)
        if not _known(expected) or not _known(actual):
            unverified.append(path)
            continue
        similarity = 1.0 if _canonical(actual) == _canonical(expected) else 0.0
        if similarity == 0 and type(expected) in (int, float) and type(actual) in (int, float) \
                and expected > 0 and actual > 0:
            similarity = max(0.0, 1.0 - abs(math.log2(actual / expected)) / 3.0)
        entry = {"path": path, "expected": expected, "actual": actual, "similarity": round(similarity, 3)}
        scores.append(similarity)
        if similarity == 1.0:
            matched.append(entry)
        else:
            mismatches.append(entry)
    score = sum(scores) / len(requirements)
    return {"score": round(score, 3), "matched": matched, "mismatches": mismatches, "unverified": unverified}


def _transfer_scope(conditions: dict) -> str:
    """Read the optional transfer scope stored alongside lesson conditions."""
    scope = _flatten(conditions).get("model.transfer_scope", "unspecified")
    if not isinstance(scope, str) or scope not in TRANSFER_SCOPES | {"unspecified"}:
        raise ValueError(f"Unsupported model transfer scope: {scope}")
    return scope


def _transfer_scope_score(scope: str, conditions: dict, context: dict, structure_score: float) -> float:
    """Rank an experience by how well its declared transfer boundary fits the target."""
    if scope == "model_agnostic":
        return 1.0
    if scope == "component_pattern":
        return structure_score if any(key.startswith("model.structure.")
                                      for key in _flatten(conditions) if key != "model.transfer_scope") else 0.5
    if scope == "architecture_family":
        expected = _flatten(conditions).get("model.family")
        actual = _condition_value(_context_with_fingerprint(context), "model.family")
        return 1.0 if _known(expected) and _canonical(expected) == _canonical(actual) else 0.25
    if scope == "model_specific":
        expected = _flatten(conditions).get("model.name")
        actual = _condition_value(_context_with_fingerprint(context), "model.name")
        return 1.0 if _known(expected) and _canonical(expected) == _canonical(actual) else 0.0
    return 0.5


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

    def __init__(self, root: Path) -> None:
        """Bind a long-term memory directory.

        Args:
            root: Directory configured by ``CO_RSI_MEMORY_DIR``.
        """
        self.root = root.expanduser().resolve()
        self.experiments = self.root / "experiments"
        self.lessons = self.root / "lessons"
        self.knowledge_path = self.root / "knowledge.json"
        self.experiments.mkdir(parents=True, exist_ok=True)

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

    @staticmethod
    def _empty_knowledge() -> dict:
        """Return a new empty single-file knowledge document."""
        return {
            "schema_version": KNOWLEDGE_SCHEMA_VERSION, "category_schema_version": CATEGORY_SCHEMA_VERSION,
            "revision": 0, "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"), "lessons": [],
        }

    @staticmethod
    def _validate_category(category: object, subcategory: object) -> None:
        """Reject categories outside the program-owned, versioned taxonomy."""
        if not isinstance(category, str) or not isinstance(subcategory, str):
            raise ValueError("Lesson category and subcategory must be strings")
        if category not in CATEGORIES or subcategory not in CATEGORIES[category]:
            raise ValueError(f"Unsupported lesson category: {category}/{subcategory}")

    @staticmethod
    def category_schema() -> dict:
        """Return the JSON-safe, deterministic category allowlist for Curator prompts."""
        return {category: sorted(subcategories) for category, subcategories in sorted(CATEGORIES.items())}

    @staticmethod
    def _lesson_version(lesson: dict) -> dict:
        """Return a complete immutable content/provenance snapshot without nested history."""
        fields = (
            "current_version", "category", "subcategory", *LESSON_FIELDS, "source_record_ids", "source_batches",
            "independent_experiment_count", "evidence_status", "lifecycle_status", "conflicts_with",
            "related_lessons", "usage_feedback", "content_sha256",
        )
        return {field: lesson[field] for field in fields if field in lesson}

    def _legacy_knowledge_locked(self) -> dict:
        """Convert the old per-lesson layout to the single-file document in memory."""
        knowledge = self._empty_knowledge()
        for current_path in sorted(self.lessons.glob("*/current.json")):
            current = _read_json(current_path, None)
            if not isinstance(current, dict):
                raise ValueError(f"Invalid legacy lesson: {current_path}")
            legacy_versions = []
            for version_path in sorted((current_path.parent / "versions").glob("v*.json")):
                version = _read_json(version_path, None)
                if not isinstance(version, dict):
                    raise ValueError(f"Invalid legacy lesson version: {version_path}")
                if version.get("version") == current.get("version"):
                    continue
                snapshot = self._convert_legacy_lesson(version)
                snapshot.pop("id", None)
                snapshot.pop("versions", None)
                snapshot["change_reason"] = "Imported from legacy lesson history"
                snapshot["recorded_at"] = None
                legacy_versions.append(snapshot)
            lesson = self._convert_legacy_lesson(current)
            lesson["versions"] = legacy_versions
            knowledge["lessons"].append(lesson)
        return knowledge

    @staticmethod
    def _convert_legacy_lesson(record: dict) -> dict:
        """Normalize one legacy lesson head/version and assign the safe fallback category."""
        version = record.get("version")
        if not isinstance(version, int) or isinstance(version, bool) or version < 1:
            raise ValueError("Legacy lesson has an invalid version")
        normalized = {key: value for key, value in record.items()
                      if key not in ("history", "source_snapshots", "version")}
        normalized.update(
            current_version=version,
            category=record.get("category", "general"),
            subcategory=record.get("subcategory", "unclassified"),
            lifecycle_status=record.get("lifecycle_status", "active"),
            related_lessons=record.get("related_lessons", []),
            usage_feedback=record.get("usage_feedback", {"helpful": 0, "harmful": 0, "events": []}),
            versions=[],
        )
        LongTermMemory._validate_category(normalized["category"], normalized["subcategory"])
        return normalized

    def _load_knowledge_locked(self, *, create: bool = True) -> dict:
        """Load the authoritative store or atomically import the legacy lesson tree."""
        if self.knowledge_path.is_file():
            knowledge = _read_json(self.knowledge_path, None)
            self._validate_knowledge(knowledge)
            return knowledge
        knowledge = self._legacy_knowledge_locked()
        if create:
            self._validate_knowledge(knowledge)
            _atomic_json(self.knowledge_path, knowledge)
        return knowledge

    @staticmethod
    def _validate_knowledge(knowledge: object) -> None:
        """Validate the top-level knowledge file and all current lesson records."""
        required_fields = {"schema_version", "category_schema_version", "revision", "updated_at", "lessons"}
        if not isinstance(knowledge, dict) or set(knowledge) != required_fields:
            raise ValueError("Invalid knowledge document fields")
        if knowledge["schema_version"] != KNOWLEDGE_SCHEMA_VERSION:
            raise ValueError("Unsupported knowledge schema version")
        if knowledge["category_schema_version"] != CATEGORY_SCHEMA_VERSION:
            raise ValueError("Unsupported category schema version")
        revision = knowledge["revision"]
        if not isinstance(revision, int) or isinstance(revision, bool) or revision < 0:
            raise ValueError("Invalid knowledge revision")
        if not isinstance(knowledge["updated_at"], str) or not isinstance(knowledge["lessons"], list):
            raise ValueError("Invalid knowledge metadata or lessons")
        identities = set()
        for lesson in knowledge["lessons"]:
            if not isinstance(lesson, dict) or not isinstance(lesson.get("id"), str):
                raise ValueError("Invalid knowledge lesson")
            if lesson["id"] in identities:
                raise ValueError(f"Duplicate knowledge lesson ID: {lesson['id']}")
            identities.add(lesson["id"])
            LongTermMemory._validate_category(lesson.get("category"), lesson.get("subcategory"))
            LongTermMemory._validate_lesson_record(lesson)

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
        allowed_fields = ({"context", "memories"}, {"schema_version", "context", "memories"})
        if (not isinstance(document, dict) or set(document) not in allowed_fields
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
        scope = _flatten(lesson["conditions"]).get("model.transfer_scope", "unspecified")
        if not isinstance(scope, str) or scope not in TRANSFER_SCOPES | {"unspecified"}:
            raise ValueError(f"Unsupported model transfer scope: {scope}")
        source_ids = lesson["source_record_ids"]
        if (not isinstance(source_ids, list) or not source_ids
                or any(not isinstance(source_id, str) or not source_id.strip() for source_id in source_ids)):
            raise ValueError("Lesson source_record_ids must be non-empty")
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("Lesson source_record_ids contains duplicates")
        normalized_conditions = _fingerprint_conditions(lesson["conditions"])
        if "model.transfer_scope" not in _flatten(normalized_conditions):
            normalized_conditions["model.transfer_scope"] = "unspecified"
        normalized = dict(lesson, conditions=normalized_conditions)
        _canonical(normalized)
        return {field: normalized[field] for field in LESSON_FIELDS} | {"source_record_ids": source_ids}

    @staticmethod
    def _validate_lesson_record(lesson: dict) -> None:
        """Validate a program-owned current lesson stored in knowledge.json."""
        required = {
            "id", "current_version", "category", "subcategory", "lifecycle_status", *LESSON_FIELDS,
            "source_record_ids", "source_batches", "independent_experiment_count", "evidence_status",
            "conflicts_with", "related_lessons", "usage_feedback", "content_sha256", "versions",
        }
        if set(lesson) != required:
            raise ValueError("Invalid stored lesson fields")
        version = lesson["current_version"]
        if not isinstance(version, int) or isinstance(version, bool) or version < 1:
            raise ValueError("Invalid stored lesson version")
        if lesson["lifecycle_status"] not in ("active", "needs_review", "superseded"):
            raise ValueError("Invalid lesson lifecycle status")
        candidate = {field: lesson[field] for field in LESSON_FIELDS}
        candidate["source_record_ids"] = lesson["source_record_ids"]
        LongTermMemory.validate_lesson(candidate)
        if (not isinstance(lesson["source_batches"], list)
                or not isinstance(lesson["conflicts_with"], list)
                or not isinstance(lesson["related_lessons"], list)
                or not isinstance(lesson["versions"], list)):
            raise ValueError("Invalid lesson provenance or history")
        for batch in lesson["source_batches"]:
            if (not isinstance(batch, dict)
                    or set(batch) != {"experiment_id", "snapshot_sha256", "source_record_ids"}
                    or not isinstance(batch["experiment_id"], str)
                    or not re.fullmatch(r"[0-9a-f]{64}", batch["snapshot_sha256"])
                    or not isinstance(batch["source_record_ids"], list)):
                raise ValueError("Invalid lesson source batch")
        feedback = lesson["usage_feedback"]
        if (not isinstance(feedback, dict) or set(feedback) != {"helpful", "harmful", "events"}
                or not isinstance(feedback["helpful"], int) or isinstance(feedback["helpful"], bool)
                or not isinstance(feedback["harmful"], int) or isinstance(feedback["harmful"], bool)
                or min(feedback["helpful"], feedback["harmful"]) < 0 or not isinstance(feedback["events"], list)):
            raise ValueError("Invalid lesson usage feedback")
        feedback_counts = {"helpful": 0, "harmful": 0}
        for event in feedback["events"]:
            fields = {"lesson_id", "lesson_version", "source_record_id", "outcome", "reason", "experiment_id",
                      "event_id"}
            if (not isinstance(event, dict) or set(event) != fields
                    or event.get("outcome") not in ("helpful", "harmful", "neutral")
                    or not isinstance(event.get("event_id"), str)):
                raise ValueError("Invalid lesson feedback event")
            if event["outcome"] in feedback_counts:
                feedback_counts[event["outcome"]] += 1
        if feedback_counts != {key: feedback[key] for key in feedback_counts}:
            raise ValueError("Lesson usage feedback counts do not match events")
        count = lesson["independent_experiment_count"]
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError("Invalid independent experiment count")
        if not isinstance(lesson["evidence_status"], str) or not re.fullmatch(r"[0-9a-f]{64}",
                                                                              lesson["content_sha256"]):
            raise ValueError("Invalid lesson evidence status or digest")
        version_fields = {
            "current_version", "category", "subcategory", *LESSON_FIELDS, "source_record_ids", "source_batches",
            "independent_experiment_count", "evidence_status", "lifecycle_status", "conflicts_with",
            "related_lessons", "usage_feedback", "content_sha256", "change_reason", "recorded_at",
        }
        previous_version = 0
        for snapshot in lesson["versions"]:
            if not isinstance(snapshot, dict) or set(snapshot) != version_fields:
                raise ValueError("Invalid lesson history version")
            if (not isinstance(snapshot["current_version"], int)
                    or snapshot["current_version"] <= previous_version
                    or snapshot["current_version"] >= lesson["current_version"]):
                raise ValueError("Lesson history versions are not strictly ordered")
            LongTermMemory._validate_category(snapshot["category"], snapshot["subcategory"])
            previous_version = snapshot["current_version"]

    @staticmethod
    def normalize_curation_operation(operation: object, index: int) -> dict:
        """Normalize one Curator operation to the canonical ``type`` field."""
        if not isinstance(operation, dict):
            raise ValueError(f"Curator operation[{index}] must be an object")
        alias_keys = [key for key in CURATION_TYPE_ALIASES if key in operation]
        if not alias_keys:
            raise ValueError(
                f"Curator operation[{index}] is missing type; "
                f"expected one of {list(CURATION_TYPE_ALIASES)}",
            )
        values = []
        for key in alias_keys:
            value = operation[key]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Curator operation[{index}] field {key!r} must be non-empty text")
            values.append(value.strip().upper())
        if len(set(values)) != 1:
            raise ValueError(
                f"Curator operation[{index}] has conflicting type fields: "
                f"{dict(zip(alias_keys, values))}",
            )
        op_type = values[0]
        if op_type not in LESSON_CURATION_TYPES:
            raise ValueError(
                f"Curator operation[{index}] has invalid type {op_type!r}; "
                f"expected one of {sorted(LESSON_CURATION_TYPES)}",
            )
        normalized = {key: value for key, value in operation.items() if key not in CURATION_TYPE_ALIASES}
        normalized["type"] = op_type
        expected = CURATION_OPERATION_FIELDS[op_type]
        if set(normalized) != expected:
            missing = sorted(expected - set(normalized))
            unknown = sorted(set(normalized) - expected)
            raise ValueError(
                f"Curator operation[{index}] ({op_type}) fields mismatch; "
                f"missing={missing}, unknown={unknown}",
            )
        candidate_index = normalized["candidate_index"]
        if not isinstance(candidate_index, int) or isinstance(candidate_index, bool) or candidate_index < 0:
            raise ValueError(f"Curator operation[{index}] has invalid candidate_index")
        if not isinstance(normalized["reason"], str) or not normalized["reason"].strip():
            raise ValueError(f"Curator operation[{index}] needs a reason")
        if op_type in ("ADD", "KEEP_SEPARATE", "REFINE"):
            LongTermMemory._validate_category(normalized["category"], normalized["subcategory"])
        if op_type in ("ATTACH_EVIDENCE", "REFINE"):
            if not isinstance(normalized["target_id"], str) or not normalized["target_id"].strip():
                raise ValueError(f"Curator operation[{index}] target ID is invalid")
        if op_type == "KEEP_SEPARATE":
            if not isinstance(normalized["related_id"], str) or not normalized["related_id"].strip():
                raise ValueError(f"Curator operation[{index}] requires a related lesson ID")
        if op_type == "REFINE":
            content = normalized["content"]
            if not isinstance(content, dict) or set(content) != set(LESSON_FIELDS):
                raise ValueError(f"Curator operation[{index}] has invalid REFINE content")
        return normalized

    @staticmethod
    def normalize_curation_operations(operations: object) -> list[dict]:
        """Normalize and structurally validate a Curator operations array."""
        if not isinstance(operations, list):
            raise ValueError("Curator operations must be an array")
        return [
            LongTermMemory.normalize_curation_operation(operation, index)
            for index, operation in enumerate(operations)
        ]

    @staticmethod
    def validate_curation_output(output: object, *, injected_lessons: Optional[list[dict]] = None) -> dict:
        """Validate the Curator document and return normalized operations and feedback.

        When ``injected_lessons`` is provided, also reject feedback that refers to a
        lesson version or source session that was not actually injected. This keeps a
        malformed Curator result in the retry loop instead of failing only when the
        knowledge store is updated.
        """
        if not isinstance(output, dict) or set(output) != {"operations", "feedback"}:
            raise ValueError("Curator output must contain exactly operations and feedback")
        operations = LongTermMemory.normalize_curation_operations(output["operations"])
        indices = [operation["candidate_index"] for operation in operations]
        if len(set(indices)) != len(indices):
            raise ValueError("Curator operation candidate indexes must be unique")
        feedback = output["feedback"]
        if not isinstance(feedback, list):
            raise ValueError("Curator feedback must be an array")
        seen = set()
        for index, item in enumerate(feedback):
            expected = {"lesson_id", "lesson_version", "source_record_id", "outcome", "reason"}
            if not isinstance(item, dict) or set(item) != expected:
                raise ValueError(f"Invalid Curator feedback[{index}] fields")
            if (not isinstance(item["lesson_id"], str) or not item["lesson_id"].strip()
                    or not isinstance(item["source_record_id"], str) or not item["source_record_id"].strip()):
                raise ValueError(f"Invalid Curator feedback[{index}] identity")
            if (not isinstance(item["lesson_version"], int) or isinstance(item["lesson_version"], bool)
                    or item["lesson_version"] < 1):
                raise ValueError(f"Invalid Curator feedback[{index}] lesson version")
            if item["outcome"] not in ("helpful", "harmful", "neutral"):
                raise ValueError(f"Invalid Curator feedback[{index}] outcome")
            if not isinstance(item["reason"], str) or not item["reason"].strip():
                raise ValueError(f"Curator feedback[{index}] needs a reason")
            key = (item["lesson_id"], item["lesson_version"], item["source_record_id"])
            if key in seen:
                raise ValueError(f"Duplicate Curator feedback[{index}]")
            seen.add(key)
        if injected_lessons is not None:
            LongTermMemory.validate_usage_feedback(feedback, injected_lessons)
        return {"operations": operations, "feedback": feedback}

    @staticmethod
    def validate_curation_operations(candidates: object, operations: object) -> list[dict]:
        """Validate Curator operations before applying any knowledge changes."""
        if not isinstance(candidates, list) or not isinstance(operations, list):
            raise ValueError("Curator candidates and operations must be arrays")
        validated_candidates = [LongTermMemory.validate_lesson(item) for item in candidates]
        normalized_operations = LongTermMemory.normalize_curation_operations(operations)
        seen = set()
        validated = []
        for position, operation in enumerate(normalized_operations):
            op_type = operation["type"]
            index = operation["candidate_index"]
            if index >= len(validated_candidates) or index in seen:
                raise ValueError(
                    f"Curator operation[{position}] has invalid or duplicate candidate index {index}",
                )
            seen.add(index)
            if op_type == "REFINE":
                content = operation["content"]
                candidate = dict(content, source_record_ids=validated_candidates[index]["source_record_ids"])
                LongTermMemory.validate_lesson(candidate)
            validated.append(operation)
        if seen != set(range(len(validated_candidates))):
            raise ValueError("Curator must decide every candidate exactly once")
        return validated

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

    def _validate_archived_candidates(self, candidates: object, document: dict, *, experiment_id: str,
                                      snapshot_sha256: str) -> list[dict]:
        """Validate candidates against an immutable experiment snapshot."""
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
        return lessons

    @staticmethod
    def _lesson_key(lesson: dict) -> dict:
        """Build a stable identity from the existing exact-match lesson contract."""
        return {
            "problem": " ".join(lesson["problem"].casefold().split()),
            "applicable_stages": sorted(lesson["applicable_stages"]),
            "conditions": _fingerprint_conditions(lesson["conditions"]),
            "action": " ".join(lesson["action"].casefold().split()),
        }

    @staticmethod
    def _source_batch(experiment_id: str, snapshot_sha256: str, source_ids: list[str]) -> dict:
        """Create the program-owned source binding for one immutable snapshot."""
        return {"experiment_id": experiment_id, "snapshot_sha256": snapshot_sha256,
                "source_record_ids": sorted(set(source_ids))}

    def _new_lesson(self, lesson: dict, *, category: str, subcategory: str, experiment_id: str,
                    snapshot_sha256: str, related_lessons: Optional[list[str]] = None,
                    force_distinct_id: bool = False) -> dict:
        """Create one versioned program-owned lesson record."""
        source_ids = sorted(set(lesson["source_record_ids"]))
        source_batches = [self._source_batch(experiment_id, snapshot_sha256, source_ids)]
        identity = self._lesson_key(lesson)
        if force_distinct_id:
            identity = {
                "base": identity, "category": category, "subcategory": subcategory,
                "content": {field: lesson[field] for field in LESSON_FIELDS},
            }
        record = {
            "id": _digest(_canonical(identity).encode())[:24],
            "current_version": 1, "category": category, "subcategory": subcategory,
            "lifecycle_status": "active", **{field: lesson[field] for field in LESSON_FIELDS},
            "source_record_ids": source_ids, "source_batches": source_batches,
            "independent_experiment_count": 1, "evidence_status": "candidate", "conflicts_with": [],
            "related_lessons": sorted(set(related_lessons or [])),
            "usage_feedback": {"helpful": 0, "harmful": 0, "events": []}, "versions": [],
        }
        record["content_sha256"] = _digest(_canonical({
            **{field: record[field] for field in LESSON_FIELDS},
            "category": category, "subcategory": subcategory,
        }).encode())
        return record

    def curation_context(self, candidates: list[dict], *, limit: int = 32) -> dict:
        """Return a bounded, deterministic view of existing lessons for Curator review."""
        knowledge = self._load_knowledge()
        candidate_terms = _query_terms(" ".join(
            " ".join(str(candidate.get(field, "")) for field in ("problem", "action", "mechanism"))
            for candidate in candidates
        ))
        ranked = []
        for lesson in knowledge["lessons"]:
            body = " ".join(str(lesson.get(field, ""))
                            for field in ("problem", "action", "mechanism", "observations"))
            overlap = len(candidate_terms & _query_terms(body))
            ranked.append((overlap, lesson["id"], lesson))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return {"base_revision": knowledge["revision"], "lessons": [item[2] for item in ranked[:limit]]}

    @staticmethod
    def injected_lessons(document: dict, experiment_id: str) -> list[dict]:
        """Collect only lesson IDs and versions actually injected into archived stage sessions."""
        injected = {}
        for memory in document.get("memories", []):
            if "memory_id" in memory:
                source_id = ":".join(quote(value, safe="") for value in (
                    experiment_id, "batch", memory["memory_id"],
                ))
            else:
                identity = str(memory.get("session_id") or memory.get("evaluation_id") or "unknown")
                fields = (
                    experiment_id, str(memory.get("run_id") or "unknown-run"), str(memory["stage"]), identity,
                    str(memory.get("attempt_id") or "no-attempt"), str(memory.get("parent_id") or "no-parent"),
                    str(memory.get("candidate_id") or "no-candidate"),
                    str(memory.get("evaluation_id") or "no-evaluation"),
                )
                source_id = ":".join(quote(field, safe="") for field in fields)
            for source in memory.get("sources", []):
                chat = source.get("chat") if isinstance(source, dict) else None
                if not isinstance(chat, str) or not chat:
                    continue
                path = Path(chat) / "memory-context.json"
                try:
                    context = _read_json(path, {})
                except (OSError, ValueError):
                    continue
                if not isinstance(context, dict):
                    continue
                for lesson in context.get("long_term", []):
                    if not isinstance(lesson, dict) or not isinstance(lesson.get("id"), str):
                        continue
                    version = lesson.get("version")
                    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
                        continue
                    key = (lesson["id"], version, source_id)
                    injected[key] = {
                        "lesson_id": lesson["id"], "lesson_version": version, "source_record_id": source_id,
                        "stage": source.get("stage"),
                    }
        return [injected[key] for key in sorted(injected)]

    @staticmethod
    def validate_usage_feedback(feedback: object, injected_lessons: list[dict]) -> list[dict]:
        """Validate feedback only for a lesson version and source session actually injected."""
        if not isinstance(feedback, list):
            raise ValueError("Curator feedback must be an array")
        allowed = {
            (item["lesson_id"], item["lesson_version"], item["source_record_id"])
            for item in injected_lessons
        }
        seen = set()
        for index, item in enumerate(feedback):
            expected = {"lesson_id", "lesson_version", "source_record_id", "outcome", "reason"}
            if not isinstance(item, dict) or set(item) != expected:
                raise ValueError(f"Invalid Curator feedback[{index}] fields")
            if (not isinstance(item["lesson_id"], str) or not isinstance(item["source_record_id"], str)
                    or not isinstance(item["lesson_version"], int) or isinstance(item["lesson_version"], bool)
                    or item["lesson_version"] < 1):
                raise ValueError(f"Invalid Curator feedback[{index}] identity")
            key = (item["lesson_id"], item["lesson_version"], item["source_record_id"])
            if key in seen:
                raise ValueError(f"Duplicate Curator feedback[{index}]")
            if key not in allowed:
                sources = sorted(
                    source["source_record_id"] for source in injected_lessons
                    if (source["lesson_id"], source["lesson_version"])
                    == (item["lesson_id"], item["lesson_version"])
                )
                if sources:
                    raise ValueError(
                        f"Curator feedback[{index}] source_record_id {item['source_record_id']!r} "
                        f"was not injected for lesson {item['lesson_id']!r} version "
                        f"{item['lesson_version']}; allowed sources: {sources}",
                    )
                raise ValueError(
                    f"Curator feedback[{index}] references lesson {item['lesson_id']!r} version "
                    f"{item['lesson_version']}, which was not an injected lesson in this experiment",
                )
            seen.add(key)
            if item["outcome"] not in ("helpful", "harmful", "neutral"):
                raise ValueError(f"Invalid Curator feedback[{index}] outcome")
            if not isinstance(item["reason"], str) or not item["reason"].strip():
                raise ValueError(f"Curator feedback[{index}] needs an evidence-based reason")
        return feedback

    def _load_knowledge(self) -> dict:
        """Load the knowledge document, importing a legacy layout under the process lock if needed."""
        if self.knowledge_path.is_file():
            knowledge = _read_json(self.knowledge_path, None)
            self._validate_knowledge(knowledge)
            return knowledge
        with self._locked():
            return self._load_knowledge_locked()

    def _append_sources(self, target: dict, candidate: dict, experiment_id: str, snapshot_sha256: str) -> bool:
        """Idempotently attach validated source IDs and their snapshot binding."""
        changed = False
        source_ids = sorted(set(target["source_record_ids"]) | set(candidate["source_record_ids"]))
        if source_ids != target["source_record_ids"]:
            target["source_record_ids"] = source_ids
            changed = True
        batch = self._source_batch(experiment_id, snapshot_sha256, candidate["source_record_ids"])
        if batch not in target["source_batches"]:
            target["source_batches"].append(batch)
            changed = True
        experiment_count = len({item["experiment_id"] for item in target["source_batches"]})
        if experiment_count != target["independent_experiment_count"]:
            target["independent_experiment_count"] = experiment_count
            changed = True
        return changed

    def apply_curation(self, candidates: object, operations: object, document: dict, *, experiment_id: str,
                       snapshot_sha256: str, expected_revision: Optional[int], feedback: object = None,
                       injected_lessons: Optional[list[dict]] = None) -> list[str]:
        """Validate and atomically apply Curator decisions to the single-file knowledge store."""
        lessons = self._validate_archived_candidates(
            candidates, document, experiment_id=experiment_id, snapshot_sha256=snapshot_sha256,
        )
        decisions = self.validate_curation_operations(lessons, operations)
        injected = injected_lessons or []
        feedback_rows = self.validate_usage_feedback([] if feedback is None else feedback, injected)
        published = []
        with self._locked():
            knowledge = self._load_knowledge_locked()
            if expected_revision is not None and knowledge["revision"] != expected_revision:
                raise ValueError("Knowledge store changed during curation; retry against the latest revision")
            by_id = {lesson["id"]: lesson for lesson in knowledge["lessons"]}
            changed = False
            for operation in decisions:
                candidate = lessons[operation["candidate_index"]]
                op_type = operation["type"]
                if op_type == "NOOP":
                    continue
                if op_type in ("ADD", "KEEP_SEPARATE"):
                    if op_type == "KEEP_SEPARATE" and operation["related_id"] not in by_id:
                        raise ValueError("KEEP_SEPARATE relation target does not exist")
                    related = [operation["related_id"]] if op_type == "KEEP_SEPARATE" else []
                    if op_type == "ADD":
                        identical = next((item for item in knowledge["lessons"]
                                          if (item["category"], item["subcategory"]) ==
                                          (operation["category"], operation["subcategory"])
                                          and all(item.get(field) == candidate[field]
                                                  for field in LESSON_FIELDS)), None)
                        if identical is not None:
                            changed |= self._append_sources(identical, candidate, experiment_id, snapshot_sha256)
                            published.append(identical["id"])
                            continue
                    base_id = _digest(_canonical(self._lesson_key(candidate)).encode())[:24]
                    collision = by_id.get(base_id)
                    if op_type == "ADD" and collision is not None:
                        same_content = all(collision.get(field) == candidate[field] for field in LESSON_FIELDS)
                        same_category = (collision["category"], collision["subcategory"]) == (
                            operation["category"], operation["subcategory"],
                        )
                        if same_content and same_category:
                            changed |= self._append_sources(collision, candidate, experiment_id, snapshot_sha256)
                            published.append(collision["id"])
                            continue
                    record = self._new_lesson(
                        candidate, category=operation["category"], subcategory=operation["subcategory"],
                        experiment_id=experiment_id, snapshot_sha256=snapshot_sha256, related_lessons=related,
                        force_distinct_id=op_type == "KEEP_SEPARATE" or base_id in by_id,
                    )
                    existing = by_id.get(record["id"])
                    if existing is None:
                        knowledge["lessons"].append(record)
                        by_id[record["id"]] = record
                        changed = True
                    else:
                        changed |= self._append_sources(existing, candidate, experiment_id, snapshot_sha256)
                    published.append(record["id"])
                    continue
                target = by_id.get(operation["target_id"])
                if target is None:
                    raise ValueError(f"Curator target does not exist: {operation['target_id']}")
                if op_type == "ATTACH_EVIDENCE":
                    if self._lesson_key(target) != self._lesson_key(candidate):
                        raise ValueError("ATTACH_EVIDENCE target does not match candidate identity")
                    changed |= self._append_sources(target, candidate, experiment_id, snapshot_sha256)
                    published.append(target["id"])
                    continue
                revised = dict(operation["content"], source_record_ids=candidate["source_record_ids"])
                if not set(revised["applicable_stages"]) & set(target["applicable_stages"]):
                    raise ValueError("REFINE cannot remove all existing applicable stages")
                target["versions"].append({
                    **self._lesson_version(target), "change_reason": operation["reason"],
                    "recorded_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                })
                for field in LESSON_FIELDS:
                    target[field] = revised[field]
                target["category"] = operation["category"]
                target["subcategory"] = operation["subcategory"]
                target["current_version"] += 1
                self._append_sources(target, candidate, experiment_id, snapshot_sha256)
                target["content_sha256"] = _digest(_canonical({
                    **{field: target[field] for field in LESSON_FIELDS},
                    "category": target["category"], "subcategory": target["subcategory"],
                }).encode())
                changed = True
                published.append(target["id"])
            for item in feedback_rows:
                target = by_id.get(item["lesson_id"])
                if target is None or target["current_version"] < item["lesson_version"]:
                    raise ValueError("Feedback target lesson/version is unavailable")
                event = {
                    **item, "experiment_id": experiment_id,
                    "event_id": _digest(_canonical({
                        "experiment_id": experiment_id, "lesson_id": item["lesson_id"],
                        "lesson_version": item["lesson_version"], "source_record_id": item["source_record_id"],
                    }).encode()),
                }
                existing_events = target["usage_feedback"]["events"]
                previous_event = next((row for row in existing_events if row.get("event_id") == event["event_id"]),
                                      None)
                if previous_event is not None:
                    if previous_event.get("outcome") != event["outcome"]:
                        raise ValueError("Conflicting feedback for the same lesson version and source")
                    continue
                existing_events.append(event)
                if item["outcome"] in ("helpful", "harmful"):
                    target["usage_feedback"][item["outcome"]] += 1
                changed = True
            if changed:
                self._mark_conflicts(knowledge["lessons"])
                knowledge["revision"] += 1
                knowledge["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
                self._validate_knowledge(knowledge)
                _atomic_json(self.knowledge_path, knowledge)
        return published

    @staticmethod
    def _mark_conflicts(lessons: list[dict]) -> None:
        """Flag same-problem, overlapping-stage lessons with different actions."""
        conflicts = {lesson["id"]: set() for lesson in lessons}
        for index, left in enumerate(lessons):
            for right in lessons[index + 1:]:
                left_problem = " ".join(left["problem"].casefold().split())
                right_problem = " ".join(right["problem"].casefold().split())
                same_problem = left_problem == right_problem
                overlapping = bool(set(left["applicable_stages"]) & set(right["applicable_stages"]))
                left_conditions = _fingerprint_conditions(left.get("conditions", {}))
                right_conditions = _fingerprint_conditions(right.get("conditions", {}))
                incompatible = any(
                    _known(left_value) and _known(right_conditions[key])
                    and _canonical(left_value) != _canonical(right_conditions[key])
                    for key, left_value in left_conditions.items() if key in right_conditions
                )
                if same_problem and overlapping and not incompatible and left["action"] != right["action"]:
                    conflicts[left["id"]].add(right["id"])
                    conflicts[right["id"]].add(left["id"])
        for lesson in lessons:
            expected = sorted(conflicts[lesson["id"]])
            lesson["conflicts_with"] = expected

    def retrieve(self, stage: Optional[str], context: dict, query: str = "") -> list[dict]:
        """Retrieve stage-compatible lessons whose known conditions do not conflict."""
        context = _context_with_fingerprint(context)
        terms = _query_terms(query + " " + _canonical(context))
        ranked = []
        knowledge = self._load_knowledge()
        for lesson in knowledge["lessons"]:
            if (lesson.get("lifecycle_status") != "active"
                    or (stage is not None and stage not in lesson.get("applicable_stages", []))):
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
            conditions = _fingerprint_conditions(lesson.get("conditions", {}))
            transfer_scope = _transfer_scope(conditions)
            condition_match = _condition_match(conditions, context)
            if not condition_match["compatible"]:
                continue
            structure = _structure_similarity(conditions, context)
            scope_score = _transfer_scope_score(transfer_scope, conditions, context, structure["score"])
            conditions = {key: value for key, value in conditions.items() if key != "model.transfer_scope"}
            body = " ".join(str(lesson.get(key, "")) for key in ("problem", "action", "mechanism", "observations"))
            overlap = len(terms & _query_terms(body))
            score = (condition_match["hard_matched"], structure["score"], scope_score,
                     -len(condition_match["mismatches"]),
                     condition_match["transferable_matched"], -len(condition_match["unverified"]), overlap,
                     lesson.get("independent_experiment_count", 0),
                     len(lesson.get("source_record_ids", ())))
            item = {
                "id": lesson["id"], "version": lesson["current_version"],
                "category": lesson["category"], "subcategory": lesson["subcategory"],
                "lifecycle_status": lesson["lifecycle_status"], "problem": lesson["problem"],
                "applicable_stages": lesson["applicable_stages"], "conditions": conditions,
                "condition_match": condition_match["status"],
                "condition_mismatches": condition_match["mismatches"],
                "unverified_conditions": condition_match["unverified"],
                "transfer_scope": transfer_scope,
                "transfer_scope_score": round(scope_score, 3),
                "structure_similarity": structure["score"],
                "structure_matches": structure["matched"],
                "structure_mismatches": structure["mismatches"],
                "unverified_structure": structure["unverified"],
                "action": lesson["action"], "mechanism": lesson["mechanism"],
                "observations": lesson["observations"], "limitations": lesson["limitations"],
                "sources": lesson.get("source_record_ids", []),
                "source_snapshots": sorted({batch["snapshot_sha256"] for batch in available_batches}),
                "source_archives": [
                    str(self.experiments / batch["experiment_id"] / "snapshots"
                        / f"{batch['snapshot_sha256']}.json")
                    for batch in available_batches
                ],
                "source_availability": "complete" if len(available_batches) == len(source_batches) else "partial",
                "independent_experiment_count": len({batch["experiment_id"] for batch in available_batches}),
                "evidence_status": lesson.get("evidence_status", "candidate"),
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
