import unittest
import uuid
from datetime import datetime, timedelta, timezone

from predictive_maintenance.simulator import (
    DegradationMode,
    SyntheticRunConfig,
    generate_dataset,
)
from predictive_maintenance.training import (
    SequentialTrainingConfig,
    build_window_records,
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


if __name__ == "__main__":
    unittest.main()
