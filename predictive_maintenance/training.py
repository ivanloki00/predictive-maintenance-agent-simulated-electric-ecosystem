"""Leakage-safe training utilities for the synthetic sequential model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
import hashlib
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .evaluation import Alarm, EvaluationConfig, EvaluationRun, FailureEvent, evaluate_events
from .simulator import SyntheticDataset
from .windowing import DatasetPartition


DEFAULT_FEATURE_FIELDS = (
    "env_temp_c",
    "relative_humidity_pct",
    "irradiance_w_m2",
    "ev_session_active",
    "ev_power_kw",
    "heatsink_temp_c",
    "dc_bus_voltage_v",
    "dc_bus_current_a",
    "ac_current_l1_a",
    "ac_current_l2_a",
    "ac_current_l3_a",
    "dc_link_esr_est_mohm",
    "insulation_resistance_est_megaohm",
    "thdi_pct",
    "thermal_derating_active",
)


@dataclass(frozen=True)
class PredictionResult:
    artifact_version: str
    model_version: str
    forecast_horizon_s: float
    score: float
    predicted_class: int
    threshold: float
    synthetic_unvalidated: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "artifact_version": self.artifact_version,
            "model_version": self.model_version,
            "forecast_horizon_s": self.forecast_horizon_s,
            "score": self.score,
            "predicted_class": self.predicted_class,
            "threshold": self.threshold,
            "synthetic_unvalidated": self.synthetic_unvalidated,
        }


@dataclass(frozen=True)
class SequentialTrainingConfig:
    seed: int = 42
    window_size_s: float = 30
    forecast_horizon_s: float = 120
    sampling_period_s: float = 1.0
    hidden_layer_sizes: tuple[int, ...] = (32, 16)
    max_iter: int = 300
    early_stopping: bool = True
    validation_fraction: float = 0.2
    event_cooldown_s: float = 30

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        for name, value in (
            ("window_size_s", self.window_size_s),
            ("forecast_horizon_s", self.forecast_horizon_s),
            ("sampling_period_s", self.sampling_period_s),
            ("validation_fraction", self.validation_fraction),
            ("event_cooldown_s", self.event_cooldown_s),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be numeric")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and greater than zero")
        if not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must be in (0, 1)")
        if not math.isclose(
            self.window_size_s / self.sampling_period_s,
            round(self.window_size_s / self.sampling_period_s),
            abs_tol=1e-9,
        ):
            raise ValueError(
                "window_size_s must be divisible by sampling_period_s"
            )
        if (
            isinstance(self.max_iter, bool)
            or not isinstance(self.max_iter, int)
            or self.max_iter <= 0
        ):
            raise ValueError("max_iter must be a positive integer")


@dataclass(frozen=True)
class WindowRecord:
    run_id: str
    profile: str
    partition: DatasetPartition
    timestamp: datetime
    features: tuple[float, ...]
    target: int
    failure_time: datetime | None


@dataclass(frozen=True)
class BinaryMetrics:
    sample_count: int
    positive_count: int
    negative_count: int
    threshold: float
    precision: float
    recall: float
    specificity: float
    balanced_accuracy: float
    pr_auc: float | None
    roc_auc: float | None
    brier_score: float
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]]


@dataclass(frozen=True)
class TrainingHistoryPoint:
    iteration: int
    loss: float
    validation_score: float | None = None


@dataclass(frozen=True)
class SplitMetrics:
    train: BinaryMetrics
    validation: BinaryMetrics
    test: BinaryMetrics


@dataclass(frozen=True)
class SequentialModelReport:
    config: Mapping[str, object]
    feature_count: int
    class_counts: Mapping[str, Mapping[str, int]]
    sequential_metrics: Mapping[str, BinaryMetrics]
    baseline_metrics: Mapping[str, BinaryMetrics]
    learning_history: tuple[TrainingHistoryPoint, ...]
    validation_threshold: float
    test_events: Mapping[str, object]
    test_curves: Mapping[str, Mapping[str, object]]


def _parse_timestamp(timestamp: object) -> datetime:
    if not isinstance(timestamp, str):
        raise ValueError("telemetry timestamp must be an ISO 8601 UTC string")
    parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError("telemetry timestamp must be UTC")
    return parsed


def _feature_value(value: object) -> float:
    if value is None:
        return math.nan
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return math.nan


def build_window_records(
    dataset: SyntheticDataset,
    config: SequentialTrainingConfig,
) -> tuple[WindowRecord, ...]:
    manifest_runs = dataset.manifest.get("runs")
    if not isinstance(manifest_runs, list):
        raise ValueError("dataset manifest must contain runs")
    partitions: dict[str, DatasetPartition] = {}
    for run in manifest_runs:
        if not isinstance(run, dict) or not isinstance(run.get("run_id"), str):
            raise ValueError("invalid run entry in manifest")
        partitions[run["run_id"]] = DatasetPartition(run["eval_group"])

    telemetry_by_run: dict[str, list[dict[str, object]]] = {}
    for sample in dataset.telemetry:
        run_id = sample.get("run_id")
        if not isinstance(run_id, str) or run_id not in partitions:
            raise ValueError("telemetry run is missing from manifest")
        telemetry_by_run.setdefault(run_id, []).append(sample)

    label_by_key: dict[tuple[str, str], dict[str, object]] = {}
    for label in dataset.labels:
        key = (label["run_id"], label["timestamp"])
        if key in label_by_key:
            raise ValueError("duplicate label key")
        label_by_key[key] = label

    records: list[WindowRecord] = []
    for run_id, samples in telemetry_by_run.items():
        samples = sorted(
            samples,
            key=lambda item: _parse_timestamp(item["timestamp"]),
        )
        timestamps = [_parse_timestamp(sample["timestamp"]) for sample in samples]
        if any(
            not math.isclose(
                (later - earlier).total_seconds(),
                config.sampling_period_s,
                abs_tol=1e-6,
            )
            for earlier, later in zip(timestamps, timestamps[1:])
        ):
            raise ValueError(
                f"run {run_id} does not match the configured fixed sampling cadence"
            )
        profile = samples[0].get("profile")
        if not isinstance(profile, str):
            raise ValueError("sample profile is required")
        for sample in samples:
            timestamp = _parse_timestamp(sample["timestamp"])
            window_start = timestamp - timedelta(seconds=config.window_size_s)
            window = [
                item
                for item in samples
                if window_start
                <= _parse_timestamp(item["timestamp"])
                <= timestamp
            ]
            if len(window) < 2:
                continue
            flat: list[float] = []
            last_values: dict[str, float] = {}
            desired_steps = (
                int(math.ceil(config.window_size_s / config.sampling_period_s)) + 1
            )
            padding_steps = max(0, desired_steps - len(window))
            flat.extend([0.0] * (padding_steps * len(DEFAULT_FEATURE_FIELDS)))
            for window_sample in window:
                observables = window_sample.get("observables")
                if not isinstance(observables, Mapping):
                    raise ValueError("telemetry observables must be a mapping")
                for field in DEFAULT_FEATURE_FIELDS:
                    value = _feature_value(observables.get(field))
                    if math.isnan(value):
                        value = last_values.get(field, 0.0)
                    else:
                        last_values[field] = value
                    flat.append(value)
            key = (run_id, sample["timestamp"])
            label = label_by_key.get(key)
            if label is None:
                raise ValueError(f"missing label for {key}")
            target = bool(
                label["ground_truth"]["failure_within_horizon"]
            )
            failure_text = label["ground_truth"]["failure_time_utc"]
            failure_time = (
                _parse_timestamp(failure_text)
                if isinstance(failure_text, str)
                else None
            )
            records.append(
                WindowRecord(
                    run_id=run_id,
                    profile=profile,
                    partition=partitions[run_id],
                    timestamp=timestamp,
                    features=tuple(flat),
                    target=1 if target else 0,
                    failure_time=failure_time,
                )
            )
    if not records:
        raise ValueError("no training windows were created")
    return tuple(records)


def _arrays(records: Sequence[WindowRecord]) -> tuple[np.ndarray, np.ndarray]:
    if not records:
        return np.empty((0, 0)), np.empty((0,), dtype=int)
    return (
        np.asarray([record.features for record in records], dtype=float),
        np.asarray([record.target for record in records], dtype=int),
    )


def choose_threshold(
    y_true: Sequence[int],
    y_score: Sequence[float],
) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    if len(thresholds) == 0:
        return 0.5
    valid = []
    for threshold, precision_value, recall_value in zip(
        thresholds, precision[:-1], recall[:-1]
    ):
        specificity = (
            1.0
            if precision_value == 0 and recall_value == 0
            else recall_value
        )
        valid.append(
            (threshold, 2 * precision_value * recall_value / max(
                precision_value + recall_value, 1e-12
            ), -abs(threshold - 0.5), specificity)
        )
    return float(max(valid, key=lambda item: (item[1], item[2]))[0])


def _json_number_list(values: Sequence[float]) -> list[float | None]:
    return [
        float(value) if math.isfinite(value) else None
        for value in values
    ]


def binary_metrics(
    y_true: Sequence[int],
    y_score: Sequence[float],
    threshold: float,
) -> BinaryMetrics:
    y_true_array = np.asarray(y_true, dtype=int)
    y_score_array = np.asarray(y_score, dtype=float)
    y_pred = (y_score_array >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true_array, y_pred, labels=[0, 1]
    ).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    pr_auc = (
        average_precision_score(y_true_array, y_score_array)
        if len(np.unique(y_true_array)) == 2
        else None
    )
    roc_auc = (
        roc_auc_score(y_true_array, y_score_array)
        if len(np.unique(y_true_array)) == 2
        else None
    )
    return BinaryMetrics(
        sample_count=len(y_true_array),
        positive_count=int(y_true_array.sum()),
        negative_count=int((1 - y_true_array).sum()),
        threshold=threshold,
        precision=precision,
        recall=recall,
        specificity=specificity,
        balanced_accuracy=balanced_accuracy_score(y_true_array, y_pred),
        pr_auc=pr_auc,
        roc_auc=roc_auc,
        brier_score=brier_score_loss(y_true_array, y_score_array),
        confusion_matrix=((int(tn), int(fp)), (int(fn), int(tp))),
    )


def train_sequential_model(
    dataset: SyntheticDataset,
    config: SequentialTrainingConfig,
) -> SequentialModelReport:
    records = build_window_records(dataset, config)
    train = [record for record in records if record.partition == DatasetPartition.TRAIN]
    validation = [
        record for record in records if record.partition == DatasetPartition.VALIDATION
    ]
    test = [record for record in records if record.partition == DatasetPartition.TEST]
    if not train or not validation or not test:
        raise ValueError("train, validation, and test partitions must contain windows")

    x_train, y_train = _arrays(train)
    x_validation, y_validation = _arrays(validation)
    x_test, y_test = _arrays(test)

    unique, counts = np.unique(y_train, return_counts=True)
    if len(unique) < 2:
        raise ValueError("training partition must contain both classes")
    class_weights = {
        int(label): len(y_train) / (len(unique) * count)
        for label, count in zip(unique, counts)
    }
    train_weights = np.asarray(
        [class_weights[int(label)] for label in y_train],
        dtype=float,
    )

    sequential = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=config.hidden_layer_sizes,
                    activation="relu",
                    solver="adam",
                    alpha=1e-3,
                    batch_size=32,
                    learning_rate_init=1e-3,
                    max_iter=config.max_iter,
                    early_stopping=config.early_stopping,
                    validation_fraction=config.validation_fraction,
                    random_state=config.seed,
                ),
            ),
        ]
    )
    sequential.fit(x_train, y_train, mlp__sample_weight=train_weights)

    baseline = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "logistic",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=config.seed,
                ),
            ),
        ]
    )
    baseline.fit(x_train, y_train)

    validation_score = sequential.predict_proba(x_validation)[:, 1]
    threshold = choose_threshold(y_validation, validation_score)

    def split_metrics(model: Pipeline) -> dict[str, BinaryMetrics]:
        return {
            "train": binary_metrics(
                y_train,
                model.predict_proba(x_train)[:, 1],
                threshold,
            ),
            "validation": binary_metrics(
                y_validation,
                model.predict_proba(x_validation)[:, 1],
                threshold,
            ),
            "test": binary_metrics(
                y_test,
                model.predict_proba(x_test)[:, 1],
                threshold,
            ),
        }

    mlp_metrics = split_metrics(sequential)
    baseline_metrics = split_metrics(baseline)

    mlp = sequential.named_steps["mlp"]
    history = tuple(
        TrainingHistoryPoint(
            iteration=index + 1,
            loss=loss,
            validation_score=(
                float(mlp.validation_scores_[index])
                if getattr(mlp, "validation_scores_", None) is not None
                and index < len(mlp.validation_scores_)
                else None
            ),
        )
        for index, loss in enumerate(getattr(mlp, "loss_curve_", []))
    )

    class_counts: dict[str, dict[str, int]] = {}
    for name, records_for_split in (
        ("train", train),
        ("validation", validation),
        ("test", test),
    ):
        _, labels = _arrays(records_for_split)
        class_counts[name] = {
            "negative": int((labels == 0).sum()),
            "positive": int((labels == 1).sum()),
        }

    test_failures: dict[str, datetime] = {}
    test_alarms: list[Alarm] = []
    profile_by_run: dict[str, str] = {}
    test_scores = sequential.predict_proba(x_test)[:, 1]
    for record, score in zip(test, test_scores):
        profile_by_run.setdefault(record.run_id, record.profile)
        if score >= threshold:
            test_alarms.append(Alarm(record.run_id, record.timestamp))
        if record.failure_time is not None:
            test_failures.setdefault(record.run_id, record.failure_time)

    evaluation_runs = []
    test_bounds: dict[str, tuple[datetime, datetime]] = {}
    for sample in dataset.telemetry:
        run_id = sample.get("run_id")
        if not isinstance(run_id, str) or run_id not in profile_by_run:
            continue
        timestamp = _parse_timestamp(sample["timestamp"])
        if run_id not in test_bounds:
            test_bounds[run_id] = (timestamp, timestamp)
        else:
            current_start, current_end = test_bounds[run_id]
            test_bounds[run_id] = (
                min(current_start, timestamp),
                max(current_end, timestamp),
            )
    for run_id in sorted(profile_by_run):
        if run_id not in test_bounds:
            raise ValueError(f"missing test telemetry bounds for run {run_id}")
        run_start, run_end = test_bounds[run_id]
        evaluation_runs.append(
            EvaluationRun(
                run_id,
                run_start,
                run_end,
                DatasetPartition.TEST,
            )
        )
    event_metrics = evaluate_events(
        evaluation_runs,
        test_alarms,
        [
            FailureEvent(run_id, timestamp)
            for run_id, timestamp in test_failures.items()
        ],
        EvaluationConfig(
            forecast_horizon_s=config.forecast_horizon_s,
            thermal_threshold_c=0,
            alarm_cooldown_s=config.event_cooldown_s,
        ),
    )

    by_profile: dict[str, object] = {}
    for profile in sorted(profile_by_run.values()):
        profile_records = [record for record in test if record.profile == profile]
        profile_y = np.asarray([record.target for record in profile_records])
        profile_x = np.asarray([record.features for record in profile_records])
        profile_scores = sequential.predict_proba(profile_x)[:, 1]
        by_profile[profile] = {
            "binary": asdict(
                binary_metrics(profile_y, profile_scores, threshold)
            ),
            "window_count": len(profile_records),
        }

    test_curves: dict[str, dict[str, object]] = {}
    for name, model in (
        ("sequential", sequential),
        ("baseline", baseline),
    ):
        scores = model.predict_proba(x_test)[:, 1]
        precision, recall, pr_thresholds = precision_recall_curve(y_test, scores)
        fpr, tpr, roc_thresholds = roc_curve(y_test, scores)
        test_curves[name] = {
            "pr_precision": _json_number_list(precision),
            "pr_recall": _json_number_list(recall),
            "pr_thresholds": _json_number_list(pr_thresholds),
            "roc_fpr": _json_number_list(fpr),
            "roc_tpr": _json_number_list(tpr),
            "roc_thresholds": _json_number_list(roc_thresholds),
        }

    return SequentialModelReport(
        config={
            **asdict(config),
            "feature_fields": list(DEFAULT_FEATURE_FIELDS),
            "normalization": "StandardScaler fitted only on train windows",
            "class_weight": "balanced inverse-frequency for sequential model",
            "threshold_selection": "maximum validation F1",
            "synthetic_unvalidated": True,
        },
        feature_count=x_train.shape[1],
        class_counts=class_counts,
        sequential_metrics=mlp_metrics,
        baseline_metrics=baseline_metrics,
        learning_history=history,
        validation_threshold=threshold,
        test_events={
            "overall": asdict(event_metrics),
            "by_profile": by_profile,
        },
        test_curves=test_curves,
    )


class PredictionArtifactError(RuntimeError):
    """Raised when an exported prediction artifact is missing or invalid."""


class InvalidPredictionInput(ValueError):
    """Raised when inference input does not satisfy the v1 prediction schema."""


@dataclass(frozen=True)
class PredictionArtifact:
    artifact_version: str
    model_version: str
    artifact_path: str
    artifact_sha256: str
    window_size_s: float
    forecast_horizon_s: float
    threshold: float
    feature_fields: tuple[str, ...]
    synthetic_unvalidated: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "artifact_version": self.artifact_version,
            "model_version": self.model_version,
            "artifact_path": self.artifact_path,
            "artifact_sha256": self.artifact_sha256,
            "window_size_s": self.window_size_s,
            "forecast_horizon_s": self.forecast_horizon_s,
            "threshold": self.threshold,
            "feature_fields": list(self.feature_fields),
            "synthetic_unvalidated": self.synthetic_unvalidated,
        }


def export_prediction_artifact(
    dataset: SyntheticDataset,
    config: SequentialTrainingConfig,
    output_dir: str | Path,
    *,
    artifact_version: str = "1.0.0",
) -> PredictionArtifact:
    """Train once, export the pipeline, threshold, and versioned metadata."""
    records = build_window_records(dataset, config)
    train = [record for record in records if record.partition == DatasetPartition.TRAIN]
    validation = [
        record for record in records if record.partition == DatasetPartition.VALIDATION
    ]
    if not train or not validation:
        raise ValueError("train and validation partitions must contain windows")

    x_train, y_train = _arrays(train)
    x_validation, y_validation = _arrays(validation)
    unique, counts = np.unique(y_train, return_counts=True)
    if len(unique) < 2:
        raise ValueError("training partition must contain both classes")
    class_weights = {
        int(label): len(y_train) / (len(unique) * count)
        for label, count in zip(unique, counts)
    }
    train_weights = np.asarray(
        [class_weights[int(label)] for label in y_train],
        dtype=float,
    )
    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=config.hidden_layer_sizes,
                    activation="relu",
                    solver="adam",
                    alpha=1e-3,
                    batch_size=32,
                    learning_rate_init=1e-3,
                    max_iter=config.max_iter,
                    early_stopping=config.early_stopping,
                    validation_fraction=config.validation_fraction,
                    random_state=config.seed,
                ),
            ),
        ]
    )
    pipeline.fit(x_train, y_train, mlp__sample_weight=train_weights)
    validation_scores = pipeline.predict_proba(x_validation)[:, 1]
    threshold = choose_threshold(y_validation, validation_scores)

    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    artifact_path = target / "prediction_model.joblib"
    package = {
        "artifact_version": artifact_version,
        "model_version": "synthetic-mlp-v1",
        "pipeline": pipeline,
        "threshold": threshold,
        "window_size_s": config.window_size_s,
        "forecast_horizon_s": config.forecast_horizon_s,
        "sampling_period_s": config.sampling_period_s,
        "feature_fields": list(DEFAULT_FEATURE_FIELDS),
        "synthetic_unvalidated": True,
    }
    temporary = artifact_path.with_suffix(".joblib.tmp")
    joblib.dump(package, temporary)
    temporary.replace(artifact_path)
    digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    artifact = PredictionArtifact(
        artifact_version=artifact_version,
        model_version="synthetic-mlp-v1",
        artifact_path=str(artifact_path),
        artifact_sha256=digest,
        window_size_s=config.window_size_s,
        forecast_horizon_s=config.forecast_horizon_s,
        threshold=threshold,
        feature_fields=tuple(DEFAULT_FEATURE_FIELDS),
        synthetic_unvalidated=True,
    )
    schema_path = target / "prediction_schema.json"
    schema = {
        "artifact": artifact.to_dict(),
        "input": {
            "type": "array",
            "item_count": (
                math.ceil(config.window_size_s / config.sampling_period_s) + 1
            ),
            "sampling_period_s": config.sampling_period_s,
            "sample_fields": {
                "timestamp": "timezone-aware ISO 8601 UTC",
                "observables": {
                    field: (
                        "boolean or null"
                        if field in {"ev_session_active", "thermal_derating_active"}
                        else "finite number or null"
                    )
                    for field in DEFAULT_FEATURE_FIELDS
                },
            },
        },
        "output": {
            "artifact_version": "string",
            "model_version": "string",
            "forecast_horizon_s": "number",
            "score": "number in [0, 1]",
            "predicted_class": "0 or 1",
            "threshold": "number in [0, 1]",
            "synthetic_unvalidated": True,
        },
        "limitations": [
            "synthetic_unvalidated",
            "not a real equipment protection limit",
            "future horizon is not a field-validated RUL estimate",
        ],
    }
    temporary_schema = schema_path.with_suffix(".json.tmp")
    with temporary_schema.open("w", encoding="utf-8", newline="\n") as stream:
        import json
        json.dump(schema, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    temporary_schema.replace(schema_path)
    return artifact


class PredictionService:
    """Load a versioned artifact and expose strict synthetic-only inference."""

    def __init__(self, artifact_path: str | Path) -> None:
        path = Path(artifact_path)
        if not path.is_file():
            raise PredictionArtifactError(f"prediction artifact not found: {path}")
        try:
            package = joblib.load(path)
        except Exception as exc:
            raise PredictionArtifactError(f"unable to load prediction artifact: {exc}") from exc
        required = {
            "artifact_version",
            "model_version",
            "pipeline",
            "threshold",
            "window_size_s",
            "forecast_horizon_s",
            "feature_fields",
            "synthetic_unvalidated",
        }
        if not isinstance(package, dict) or not required.issubset(package):
            raise PredictionArtifactError("prediction artifact has an invalid package schema")
        if not isinstance(package["pipeline"], Pipeline):
            raise PredictionArtifactError("prediction artifact pipeline has an invalid type")
        if package["synthetic_unvalidated"] is not True:
            raise PredictionArtifactError(
                "prediction artifact must explicitly remain synthetic_unvalidated"
            )
        self._path = path
        self._package = package
        self._artifact_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()

    @property
    def metadata(self) -> dict[str, object]:
        metadata = {
            key: (
                list(value) if isinstance(value, tuple) else value
            )
            for key, value in self._package.items()
            if key != "pipeline"
        }
        metadata["artifact_sha256"] = self._artifact_sha256
        return metadata

    def predict(self, samples: Sequence[Mapping[str, object]]) -> PredictionResult:
        if not isinstance(samples, Sequence) or isinstance(samples, (str, bytes)):
            raise InvalidPredictionInput("samples must be a sequence")
        window_size_s = float(self._package["window_size_s"])
        expected_interval = float(self._package.get("sampling_period_s", 1.0))
        expected_count = math.ceil(window_size_s / expected_interval) + 1
        if len(samples) != expected_count:
            raise InvalidPredictionInput(
                f"exactly {expected_count} timestamped samples are required"
            )

        timestamps: list[datetime] = []
        flat: list[float] = []
        last_values: dict[str, float] = {}
        for index, sample in enumerate(samples):
            if not isinstance(sample, Mapping):
                raise InvalidPredictionInput(f"sample {index} must be an object")
            timestamp = sample.get("timestamp")
            observables = sample.get("observables")
            if not isinstance(timestamp, str):
                raise InvalidPredictionInput(f"sample {index} timestamp is required")
            try:
                parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            except ValueError as exc:
                raise InvalidPredictionInput(
                    f"sample {index} timestamp is invalid ISO 8601"
                ) from exc
            if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
                raise InvalidPredictionInput(
                    f"sample {index} timestamp must be timezone-aware UTC"
                )
            if timestamps and parsed <= timestamps[-1]:
                raise InvalidPredictionInput(
                    "sample timestamps must be strictly increasing"
                )
            timestamps.append(parsed)
            if not isinstance(observables, Mapping):
                raise InvalidPredictionInput(
                    f"sample {index} observables must be an object"
                )
            for field in tuple(self._package["feature_fields"]):
                value = observables.get(field)
                if field in {"ev_session_active", "thermal_derating_active"}:
                    if value is None:
                        numeric = last_values.get(field, 0.0)
                    elif not isinstance(value, bool):
                        raise InvalidPredictionInput(
                            f"sample {index} field {field} must be boolean"
                        )
                    else:
                        numeric = 1.0 if value else 0.0
                else:
                    if value is None:
                        numeric = last_values.get(field, 0.0)
                    elif (
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(value)
                    ):
                        raise InvalidPredictionInput(
                            f"sample {index} field {field} must be finite"
                        )
                    else:
                        numeric = float(value)
                last_values[field] = numeric
                flat.append(numeric)

        elapsed = (timestamps[-1] - timestamps[0]).total_seconds()
        if not math.isclose(elapsed, window_size_s, abs_tol=1e-6):
            raise InvalidPredictionInput(
                "samples must exactly cover the configured window duration"
            )
        if any(
            not math.isclose(
                (later - earlier).total_seconds(),
                expected_interval,
                abs_tol=1e-6,
            )
            for earlier, later in zip(timestamps, timestamps[1:])
        ):
            raise InvalidPredictionInput(
                "sample timestamps do not match the model's fixed cadence"
            )
        array = np.asarray([flat], dtype=float)
        score = float(
            self._package["pipeline"].predict_proba(array)[0, 1]
        )
        threshold = float(self._package["threshold"])
        return PredictionResult(
            artifact_version=str(self._package["artifact_version"]),
            model_version=str(self._package["model_version"]),
            forecast_horizon_s=float(self._package["forecast_horizon_s"]),
            score=score,
            predicted_class=int(score >= threshold),
            threshold=threshold,
            synthetic_unvalidated=True,
        )
