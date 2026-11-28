import unittest
import uuid
import tempfile
from pathlib import Path
import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from predictive_maintenance.simulator import (
    DegradationMode,
    SyntheticRunConfig,
    generate_dataset,
)
from predictive_maintenance.training import (
    InvalidPredictionInput,
    PredictionArtifactError,
    PredictionService,
    SequentialTrainingConfig,
    build_window_records,
    export_prediction_artifact,
    train_sequential_model,
)
from predictive_maintenance.windowing import DatasetPartition


START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def run_config(index: int, profile: str, mode: DegradationMode):
    return SyntheticRunConfig(
        run_id=str(uuid.UUID(int=index, version=4)),
        asset_id=f"{profile}-asset-{index}",
        profile=profile,
        seed=index,
        started_at=START + timedelta(days=index),
        duration_s=120,
        physical_step_ms=250,
        sampling_period_ms=1000,
        prediction_horizon_s=30,
        degradation_mode=mode,
        degradation_onset_fraction=0.4,
        ambient_temperature_c=25,
        sensor_noise_stddev=0.1,
        nominal_power_kw=120,
        thermal_time_constant_s=20,
        temperature_rise_at_full_load_c=20,
        insulation_baseline_megaohm=50,
        esr_baseline_mohm=2,
        thermal_failure_threshold_c=130,
        esr_failure_ratio=3,
        insulation_failure_megaohm=1,
    )


def training_dataset():
    configs = []
    modes = (
        DegradationMode.NONE,
        DegradationMode.IGBT_THERMAL_FATIGUE,
        DegradationMode.DC_LINK_CAPACITOR,
        DegradationMode.INSULATION,
        DegradationMode.PHASE_IMBALANCE,
    )
    for index in range(20):
        configs.append(
            run_config(
                1000 + index,
                "ev_nb" if index % 2 else "solar_utility",
                modes[index % len(modes)],
            )
        )
    return generate_dataset(
        configs,
        train_fraction=0.5,
        validation_fraction=0.25,
    )


class SequentialTrainingTests(unittest.TestCase):
    def test_rejects_runs_with_a_sampling_cadence_mismatch(self):
        dataset = training_dataset()
        run_id = dataset.telemetry[0]["run_id"]
        telemetry = []
        for sample in dataset.telemetry:
            copied = dict(sample)
            if copied["run_id"] == run_id and copied["sample_index"] == 10:
                timestamp = datetime.fromisoformat(
                    copied["timestamp"].replace("Z", "+00:00")
                )
                copied["timestamp"] = (
                    timestamp + timedelta(milliseconds=500)
                ).isoformat(timespec="milliseconds").replace("+00:00", "Z")
            telemetry.append(copied)
        irregular_dataset = replace(dataset, telemetry=tuple(telemetry))
        with self.assertRaisesRegex(ValueError, "fixed sampling cadence"):
            build_window_records(
                irregular_dataset,
                SequentialTrainingConfig(window_size_s=30, forecast_horizon_s=30),
            )

    def test_builds_causal_windows_without_crossing_run_partitions(self):
        dataset = training_dataset()
        records = build_window_records(
            dataset,
            SequentialTrainingConfig(
                seed=7,
                window_size_s=30,
                forecast_horizon_s=30,
                max_iter=20,
            ),
        )
        self.assertTrue(records)
        seen: set[tuple[str, DatasetPartition]] = set()
        for record in records:
            seen.add((record.run_id, record.partition))
        self.assertEqual(len(seen), 20)
        self.assertTrue(
            all(record.features and len(record.features) > 30 for record in records)
        )

    def test_trains_and_reports_train_validation_test_metrics(self):
        dataset = training_dataset()
        report = train_sequential_model(
            dataset,
            SequentialTrainingConfig(
                seed=7,
                window_size_s=30,
                forecast_horizon_s=30,
                hidden_layer_sizes=(16,),
                max_iter=40,
                validation_fraction=0.2,
            ),
        )
        self.assertEqual(report.config["synthetic_unvalidated"], True)
        self.assertGreater(report.feature_count, 30)
        self.assertEqual(
            sum(report.class_counts["train"].values()),
            report.sequential_metrics["train"].sample_count,
        )
        self.assertGreaterEqual(
            report.sequential_metrics["train"].balanced_accuracy,
            0,
        )
        self.assertIn("test", report.sequential_metrics)
        self.assertIn("test", report.baseline_metrics)
        self.assertTrue(report.learning_history)
        self.assertGreater(report.validation_threshold, 0)
        self.assertLess(report.validation_threshold, 1)

    def test_reports_metrics_by_profile_and_events(self):
        dataset = training_dataset()
        report = train_sequential_model(
            dataset,
            SequentialTrainingConfig(
                seed=7,
                window_size_s=30,
                forecast_horizon_s=30,
                hidden_layer_sizes=(16,),
                max_iter=40,
            ),
        )
        self.assertIn("solar_utility", report.test_events["by_profile"])
        self.assertIn("ev_nb", report.test_events["by_profile"])
        self.assertIn("test_run_count", report.test_events["overall"])

    def test_learning_history_and_test_curves_are_exportable(self):
        dataset = training_dataset()
        report = train_sequential_model(
            dataset,
            SequentialTrainingConfig(
                seed=7,
                window_size_s=30,
                forecast_horizon_s=30,
                hidden_layer_sizes=(16,),
                max_iter=40,
            ),
        )
        for point in report.learning_history:
            self.assertGreaterEqual(point.loss, 0)
        for curve_name in ("sequential", "baseline"):
            curve = report.test_curves[curve_name]
            self.assertTrue(curve["pr_recall"])
            self.assertTrue(curve["roc_tpr"])

    def test_exports_versioned_artifact_and_runs_known_synthetic_case(self):
        dataset = training_dataset()
        config = SequentialTrainingConfig(
            seed=7,
            window_size_s=30,
            forecast_horizon_s=30,
            hidden_layer_sizes=(16,),
            max_iter=40,
        )
        with tempfile.TemporaryDirectory() as output:
            artifact = export_prediction_artifact(dataset, config, output)
            self.assertTrue(Path(artifact.artifact_path).is_file())
            self.assertEqual(artifact.artifact_version, "1.0.0")
            self.assertTrue(artifact.synthetic_unvalidated)
            self.assertEqual(len(artifact.artifact_sha256), 64)
            schema_path = Path(output) / "prediction_schema.json"
            self.assertTrue(schema_path.is_file())
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            self.assertEqual(schema["input"]["item_count"], 31)
            self.assertTrue(schema["output"]["synthetic_unvalidated"])

            manifest_runs = {
                run["run_id"]: run["eval_group"]
                for run in dataset.manifest["runs"]
            }
            test_run_id = next(
                run_id
                for run_id, partition in manifest_runs.items()
                if partition == "test"
            )
            samples = [
                sample
                for sample in dataset.telemetry
                if sample["run_id"] == test_run_id
            ][:31]
            service = PredictionService(artifact.artifact_path)
            result = service.predict(samples)
            self.assertGreaterEqual(result.score, 0)
            self.assertLessEqual(result.score, 1)
            self.assertIn(result.predicted_class, (0, 1))
            self.assertEqual(result.forecast_horizon_s, 30)
            self.assertTrue(result.synthetic_unvalidated)

    def test_missing_artifact_and_invalid_input_raise_explicit_errors(self):
        with tempfile.TemporaryDirectory() as output:
            with self.assertRaises(PredictionArtifactError):
                PredictionService(Path(output) / "missing.joblib")

        dataset = training_dataset()
        with tempfile.TemporaryDirectory() as output:
            artifact = export_prediction_artifact(
                dataset,
                SequentialTrainingConfig(
                    seed=7,
                    window_size_s=30,
                    forecast_horizon_s=30,
                    hidden_layer_sizes=(16,),
                    max_iter=40,
                ),
                output,
            )
            service = PredictionService(artifact.artifact_path)
            with self.assertRaises(InvalidPredictionInput):
                service.predict([])
            bad = [
                sample
                for sample in dataset.telemetry
                if sample["run_id"]
                == dataset.manifest["runs"][0]["run_id"]
            ][:31]
            bad[0] = {
                **bad[0],
                "observables": {
                    **bad[0]["observables"],
                    "env_temp_c": float("nan"),
                },
            }
            with self.assertRaises(InvalidPredictionInput):
                service.predict(bad)


if __name__ == "__main__":
    unittest.main()
