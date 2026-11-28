"""Read-only, bounded telemetry and prediction tools for agent integrations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import heapq
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

from .training import PredictionService


class ToolInputError(ValueError):
    """Raised when a tool request has invalid or unbounded arguments."""


class TelemetryStoreError(RuntimeError):
    """Raised when telemetry storage is missing or malformed."""


def _parse_utc(value: str, name: str) -> datetime:
    if not isinstance(value, str):
        raise ToolInputError(f"{name} must be an ISO 8601 UTC string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ToolInputError(f"{name} must be valid ISO 8601") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ToolInputError(f"{name} must be timezone-aware UTC")
    return parsed.astimezone(timezone.utc)


@dataclass(frozen=True)
class HistoryRecord:
    asset_id: str
    run_id: str
    schema_version: str
    timestamp: str
    sample_index: int
    profile: str
    observables: Mapping[str, object]
    features: Mapping[str, object]
    quality: Mapping[str, object]
    source: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class HistoryQueryResult:
    asset_id: str
    start_utc: str
    end_utc: str
    returned_count: int
    total_matching_count: int
    truncated: bool
    records: tuple[HistoryRecord, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "asset_id": self.asset_id,
            "start_utc": self.start_utc,
            "end_utc": self.end_utc,
            "returned_count": self.returned_count,
            "total_matching_count": self.total_matching_count,
            "truncated": self.truncated,
            "records": [record.to_dict() for record in self.records],
        }


class TelemetryHistoryTool:
    """Query a telemetry JSONL file without reading labels or skipping errors."""

    def __init__(
        self,
        telemetry_path: str | Path,
        *,
        max_records: int = 1000,
    ) -> None:
        if (
            isinstance(max_records, bool)
            or not isinstance(max_records, int)
            or max_records <= 0
        ):
            raise ValueError("max_records must be a positive integer")
        self._path = Path(telemetry_path)
        self._max_records = max_records

    @property
    def source_name(self) -> str:
        return self._path.name

    def query(
        self,
        asset_id: str,
        start_utc: str,
        end_utc: str,
        *,
        limit: int | None = None,
    ) -> HistoryQueryResult:
        if not isinstance(asset_id, str) or not asset_id.strip():
            raise ToolInputError("asset_id is required")
        start = _parse_utc(start_utc, "start_utc")
        end = _parse_utc(end_utc, "end_utc")
        if end < start:
            raise ToolInputError("end_utc must be at or after start_utc")
        if limit is None:
            limit = min(100, self._max_records)
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or limit <= 0
            or limit > self._max_records
        ):
            raise ToolInputError(
                f"limit must be an integer between 1 and {self._max_records}"
            )
        if not self._path.is_file():
            raise TelemetryStoreError(f"telemetry file not found: {self._path}")

        matching_count = 0
        selected: list[tuple[datetime, int, str, int, HistoryRecord]] = []
        try:
            with self._path.open("r", encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, start=1):
                    try:
                        raw = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise TelemetryStoreError(
                            f"invalid JSON in telemetry line {line_number}: {exc.msg}"
                        ) from exc
                    record = self._validate_record(raw, line_number)
                    if record.asset_id != asset_id:
                        continue
                    timestamp = _parse_utc(record.timestamp, "timestamp")
                    if start <= timestamp <= end:
                        matching_count += 1
                        entry = (
                            timestamp,
                            record.sample_index,
                            record.run_id,
                            line_number,
                            record,
                        )
                        if len(selected) < limit:
                            heapq.heappush(selected, entry)
                        elif entry[:4] > selected[0][:4]:
                            heapq.heapreplace(selected, entry)
        except OSError as exc:
            raise TelemetryStoreError(
                f"unable to read telemetry file {self._path}: {exc}"
            ) from exc

        selected.sort(key=lambda item: item[:4])
        source = self._path.name
        records = tuple(
            HistoryRecord(
                asset_id=record.asset_id,
                run_id=record.run_id,
                schema_version=record.schema_version,
                timestamp=record.timestamp,
                sample_index=record.sample_index,
                profile=record.profile,
                observables=record.observables,
                features=record.features,
                quality=record.quality,
                source=source,
            )
            for _, _, _, _, record in selected
        )
        return HistoryQueryResult(
            asset_id=asset_id,
            start_utc=start.isoformat().replace("+00:00", "Z"),
            end_utc=end.isoformat().replace("+00:00", "Z"),
            returned_count=len(records),
            total_matching_count=matching_count,
            truncated=matching_count > limit,
            records=records,
        )

    @staticmethod
    def _validate_record(raw: object, line_number: int) -> HistoryRecord:
        if not isinstance(raw, dict):
            raise TelemetryStoreError(
                f"telemetry line {line_number} must contain a JSON object"
            )
        required = (
            "asset_id",
            "run_id",
            "schema_version",
            "timestamp",
            "sample_index",
            "next_expected_interval_ms",
            "profile",
            "observables",
            "features",
            "quality",
        )
        if any(field not in raw for field in required):
            raise TelemetryStoreError(
                f"telemetry line {line_number} is missing required fields"
            )
        if (
            not isinstance(raw["asset_id"], str)
            or not raw["asset_id"]
            or not isinstance(raw["run_id"], str)
            or not raw["run_id"]
            or not isinstance(raw["schema_version"], str)
            or not isinstance(raw["timestamp"], str)
            or (
                raw["next_expected_interval_ms"] is not None
                and (
                    isinstance(raw["next_expected_interval_ms"], bool)
                    or not isinstance(raw["next_expected_interval_ms"], int)
                    or raw["next_expected_interval_ms"] <= 0
                )
            )
            or not isinstance(raw["profile"], str)
            or raw["profile"] not in {"solar_utility", "ev_nb"}
            or isinstance(raw["sample_index"], bool)
            or not isinstance(raw["sample_index"], int)
            or raw["sample_index"] < 0
            or not isinstance(raw["observables"], dict)
            or not isinstance(raw["features"], dict)
            or not isinstance(raw["quality"], dict)
        ):
            raise TelemetryStoreError(
                f"telemetry line {line_number} has invalid field types"
            )
        try:
            _parse_utc(raw["timestamp"], "timestamp")
        except ToolInputError as exc:
            raise TelemetryStoreError(
                f"telemetry line {line_number} has an invalid timestamp: {exc}"
            ) from exc
        return HistoryRecord(
            asset_id=raw["asset_id"],
            run_id=raw["run_id"],
            schema_version=raw["schema_version"],
            timestamp=raw["timestamp"],
            sample_index=raw["sample_index"],
            profile=raw["profile"],
            observables=raw["observables"],
            features=raw["features"],
            quality=raw["quality"],
            source="",
        )


class PredictionTool:
    """Use a bounded history query to invoke the versioned model service."""

    def __init__(
        self,
        history: TelemetryHistoryTool,
        prediction_service: PredictionService,
    ) -> None:
        self._history = history
        self._prediction_service = prediction_service

    def predict_asset(
        self,
        asset_id: str,
        as_of_utc: str,
    ) -> dict[str, object]:
        as_of = _parse_utc(as_of_utc, "as_of_utc")
        metadata = self._prediction_service.metadata
        window_size_s = float(metadata["window_size_s"])
        expected_interval = float(metadata.get("sampling_period_s", 1.0))
        expected_count = math.ceil(window_size_s / expected_interval) + 1
        start = as_of - timedelta(seconds=window_size_s)
        result = self._history.query(
            asset_id,
            start.isoformat().replace("+00:00", "Z"),
            as_of.isoformat().replace("+00:00", "Z"),
            limit=expected_count,
        )
        if result.returned_count != expected_count:
            raise ToolInputError(
                f"prediction requires {expected_count} history samples; "
                f"found {result.returned_count}"
            )
        samples = [record.to_dict() for record in result.records]
        run_ids = {record.run_id for record in result.records}
        profiles = {record.profile for record in result.records}
        if len(run_ids) != 1 or len(profiles) != 1:
            raise ToolInputError(
                "prediction window must contain one run and one profile"
            )
        timestamps = [_parse_utc(record.timestamp, "timestamp") for record in result.records]
        if timestamps[0] != start or timestamps[-1] != as_of:
            raise ToolInputError(
                "prediction history does not exactly cover the configured window"
            )
        prediction = self._prediction_service.predict(samples)
        return {
            "asset_id": asset_id,
            "as_of_utc": as_of.isoformat().replace("+00:00", "Z"),
            "prediction": prediction.to_dict(),
            "provenance": {
                "source": self._history.source_name,
                "run_id": next(iter(run_ids)),
                "profile": next(iter(profiles)),
                "sample_count": len(samples),
                "start_utc": timestamps[0].isoformat().replace("+00:00", "Z"),
                "end_utc": timestamps[-1].isoformat().replace("+00:00", "Z"),
                "artifact_version": metadata["artifact_version"],
                "model_version": metadata["model_version"],
                "artifact_sha256": metadata["artifact_sha256"],
                "synthetic_unvalidated": True,
            },
        }


def query_telemetry_history(
    telemetry_path: str | Path,
    asset_id: str,
    start_utc: str,
    end_utc: str,
    *,
    limit: int | None = None,
) -> dict[str, object]:
    """Function wrapper suitable for an ADK tool registration."""
    return TelemetryHistoryTool(telemetry_path).query(
        asset_id,
        start_utc,
        end_utc,
        limit=limit,
    ).to_dict()


def predict_asset_risk(
    telemetry_path: str | Path,
    artifact_path: str | Path,
    asset_id: str,
    as_of_utc: str,
) -> dict[str, object]:
    """Function wrapper suitable for an ADK tool registration."""
    from .training import PredictionService

    return PredictionTool(
        TelemetryHistoryTool(telemetry_path),
        PredictionService(artifact_path),
    ).predict_asset(asset_id, as_of_utc)
