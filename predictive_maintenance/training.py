"""Leakage-safe training utilities for the synthetic sequential model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
import math
from typing import Mapping, Sequence

import numpy as np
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
class SequentialTrainingConfig:
    seed: int = 42
    window_size_s: float = 30
    forecast_horizon_s: float = 120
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
            ("validation_fraction", self.validation_fraction),
            ("event_cooldown_s", self.event_cooldown_s),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be numeric")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and greater than zero")
        if not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must be in (0, 1)")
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
            desired_steps = int(math.ceil(config.window_size_s)) + 1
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
