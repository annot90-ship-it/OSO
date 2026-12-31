"""Small provenance-aware working and long-term memory for Ozo."""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
from uuid import uuid4


class OzoMemory:
    """Separates temporary observations from confirmed durable knowledge.

    This module stores explicit records; it does not claim to learn semantic
    knowledge from raw text or to update neural parameters.
    """

    KINDS = {"fact", "preference", "episode", "skill", "hypothesis"}
    STATUSES = {"working", "confirmed", "conflict", "forgotten"}
    FORMAT_VERSION = "1.0"

    def __init__(self, working_limit: int = 32):
        if not isinstance(working_limit, int) or working_limit < 1:
            raise ValueError("working_limit must be a positive integer")
        self.working_limit = working_limit
        self.records: dict[str, dict[str, Any]] = {}
        self.working_ids: deque[str] = deque()
        self.long_term_ids: list[str] = []
        self.pending_ids: list[str] = []

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(timezone.utc).isoformat()

    def _trim_working(self) -> None:
        while len(self.working_ids) > self.working_limit:
            oldest = self.working_ids.popleft()
            record = self.records.get(oldest)
            if record and record["status"] in {"confirmed", "conflict"}:
                if oldest not in self.pending_ids:
                    self.pending_ids.append(oldest)
            elif record and record["status"] == "working":
                del self.records[oldest]

    def observe(self, content: str, kind: str, source: str,
                confidence: float = 0.5, key: str | None = None,
                confirmed: bool = False) -> str:
        if not isinstance(content, str) or not content.strip():
            raise ValueError("content must be a non-empty string")
        if kind not in self.KINDS:
            raise ValueError(f"kind must be one of {sorted(self.KINDS)}")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("source must be a non-empty string")
        if not isinstance(confidence, (int, float)) or not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if key is not None and (not isinstance(key, str) or not key.strip()):
            raise ValueError("key must be null or a non-empty string")

        record_id = uuid4().hex
        self.records[record_id] = {
            "id": record_id,
            "content": content.strip(),
            "kind": kind,
            "source": source.strip(),
            "confidence": float(confidence),
            "key": key.strip() if key else None,
            "status": "confirmed" if confirmed else "working",
            "created_at": self._timestamp(),
            "previous_status": None,
        }
        self.working_ids.append(record_id)
        self._trim_working()
        return record_id

    def confirm(self, record_id: str) -> None:
        record = self.records.get(record_id)
        if record is None:
            raise KeyError(record_id)
        if record["status"] == "forgotten":
            raise ValueError("forgotten record must be restored before confirmation")
        if record["status"] == "conflict":
            raise ValueError("conflicting record requires explicit conflict resolution")
        record["status"] = "confirmed"

    def consolidate(self) -> dict[str, list[str]]:
        promoted: list[str] = []
        conflicts: list[str] = []
        candidate_ids = list(dict.fromkeys(list(self.working_ids) + self.pending_ids))
        for record_id in candidate_ids:
            record = self.records.get(record_id)
            if record is None:
                continue
            if record["status"] != "confirmed":
                continue
            key = record["key"]
            conflicting = None
            if key:
                for stored_id in self.long_term_ids:
                    stored = self.records[stored_id]
                    if (stored["status"] == "confirmed" and stored["key"] == key
                            and stored["content"] != record["content"]):
                        conflicting = stored_id
                        break
            if conflicting:
                record["status"] = "conflict"
                record["conflicts_with"] = conflicting
                conflicts.append(record_id)
            elif record_id not in self.long_term_ids:
                self.long_term_ids.append(record_id)
                promoted.append(record_id)
        self.working_ids = deque(
            record_id for record_id in self.working_ids
            if self.records.get(record_id, {}).get("status") == "working"
        )
        self.pending_ids = [
            record_id for record_id in candidate_ids
            if self.records.get(record_id, {}).get("status") == "conflict"
        ]
        self._trim_working()
        return {"promoted": promoted, "conflicts": conflicts}

    def recall(self, query: str | None = None, key: str | None = None,
               include_conflicts: bool = False) -> list[dict[str, Any]]:
        if query is not None and not isinstance(query, str):
            raise ValueError("query must be a string or null")
        if key is not None and not isinstance(key, str):
            raise ValueError("key must be a string or null")
        selected_ids = list(dict.fromkeys(
            self.long_term_ids + list(self.working_ids) + self.pending_ids
        ))
        matches = []
        needle = query.casefold().strip() if query else None
        for record_id in selected_ids:
            record = self.records.get(record_id)
            if not record or record["status"] == "forgotten":
                continue
            if record["status"] == "conflict" and not include_conflicts:
                continue
            if key is not None and record["key"] != key:
                continue
            if needle and needle not in record["content"].casefold():
                continue
            matches.append(dict(record))
        return matches

    def forget(self, record_id: str) -> None:
        record = self.records.get(record_id)
        if record is None:
            raise KeyError(record_id)
        if record["status"] != "forgotten":
            record["previous_status"] = record["status"]
            record["status"] = "forgotten"

    def restore(self, record_id: str) -> None:
        record = self.records.get(record_id)
        if record is None:
            raise KeyError(record_id)
        if record["status"] != "forgotten":
            raise ValueError("record is not forgotten")
        previous = record.get("previous_status") or "working"
        record["status"] = previous if previous in {"working", "confirmed", "conflict"} else "working"
        record["previous_status"] = None
        if record["status"] == "working" and record_id not in self.working_ids:
            self.working_ids.append(record_id)
            self._trim_working()
        elif (record["status"] in {"confirmed", "conflict"}
              and record_id not in self.long_term_ids
              and record_id not in self.pending_ids):
            self.pending_ids.append(record_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": self.FORMAT_VERSION,
            "working_limit": self.working_limit,
            "records": self.records,
            "working_ids": list(self.working_ids),
            "long_term_ids": self.long_term_ids,
            "pending_ids": self.pending_ids,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "OzoMemory":
        if payload.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError("unsupported memory format version")
        memory = cls(payload["working_limit"])
        records = payload.get("records")
        if not isinstance(records, dict):
            raise ValueError("memory records must be an object")
        working_ids = payload.get("working_ids")
        long_term_ids = payload.get("long_term_ids")
        pending_ids = payload.get("pending_ids", [])
        if (not isinstance(working_ids, list) or not isinstance(long_term_ids, list)
                or not isinstance(pending_ids, list)):
            raise ValueError("memory indexes must be arrays")
        if any(record_id not in records for record_id in working_ids + long_term_ids + pending_ids):
            raise ValueError("memory index references a missing record")
        for record_id, record in records.items():
            if not isinstance(record, dict) or record.get("id") != record_id:
                raise ValueError("invalid memory record")
            if record.get("kind") not in cls.KINDS or record.get("status") not in cls.STATUSES:
                raise ValueError("invalid memory record kind or status")
        memory.records = records
        memory.working_ids = deque(working_ids)
        memory.long_term_ids = list(long_term_ids)
        memory.pending_ids = list(pending_ids)
        memory._trim_working()
        return memory

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "OzoMemory":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("memory file root must be an object")
        return cls.from_dict(payload)
