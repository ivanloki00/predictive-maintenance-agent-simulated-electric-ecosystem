import json
import tempfile
import unittest
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from predictive_maintenance.simulator import (
    DegradationMode,
    SyntheticRunConfig,
    generate_dataset,
    write_dataset,
)
from predictive_maintenance.tools import (
    PredictionTool,
    TelemetryHistoryTool,
    TelemetryStoreError,
    ToolInputError,
)
from predictive_maintenance.training import (
    PredictionService,
    SequentialTrainingConfig,
    export_prediction_artifact,
)


START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def build_dataset():
    modes = (
        DegradationMode.NONE,
        DegradationMode.IGBT_THERMAL_FATIGUE,
        DegradationMode.DC_LINK_CAPACITOR,
        DegradationMode.INSULATION,
        DegradationMode.PHASE_IMBALANCE,
        DegradationMode.NONE,
        DegradationMode.IGBT_THERMAL_FATIGUE,
        DegradationMode.INSULATION,
        DegradationMode.NONE,
        DegradationMode.DC_LINK_CAPACITOR,
    )
    runs = [
        SyntheticRunConfig(
            run_id=str(uuid.UUID(int=2000 + index, version=4)),
            asset_id=f"asset-{index}",
            profile="solar_utility" if index % 2 == 0 else "ev_nb",
            seed=2000 + index,
            started_at=START + timedelta(days=index),
            duration_s=90,
            physical_step_ms=250,
            sampling_period_ms=1000,
            prediction_horizon_s=20,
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
        for index, mode in enumerate(modes)
    ]
    return generate_dataset(
        runs,
        train_fraction=0.6,
        validation_fraction=0.2,
    )


class TelemetryHistoryToolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "telemetry.jsonl"
        self.rows = [
            {
                "asset_id": "asset-1",
                "run_id": "run-1",
                "schema_version": "1.0.0",
                "timestamp": f"2026-01-01T00:00:0{index}Z",
                "sample_index": index,
                "next_expected_interval_ms": 1000,
                "profile": "solar_utility",
                "observables": {"env_temp_c": 25 + index},
                "features": {},
                "quality": {"missing_fields": []},
            }
            for index in range(3)
        ]
        self.path.write_text(
            "".join(json.dumps(row) + "\n" for row in self.rows),
            encoding="utf-8",
        )
        self.tool = TelemetryHistoryTool(self.path, max_records=2)

    def tearDown(self):
        self.temp.cleanup()

    def test_queries_asset_and_inclusive_time_range_with_provenance(self):
        result = self.tool.query(
            "asset-1",
            "2026-01-01T00:00:01Z",
            "2026-01-01T00:00:02Z",
        )
        self.assertEqual(result.returned_count, 2)
        self.assertEqual(result.total_matching_count, 2)
        self.assertFalse(result.truncated)
        self.assertEqual(result.records[0].timestamp, self.rows[1]["timestamp"])
        self.assertEqual(result.records[0].source, "telemetry.jsonl")
        self.assertEqual(result.records[0].run_id, "run-1")

    def test_returns_latest_bounded_records_and_marks_truncation(self):
        result = self.tool.query(
            "asset-1",
            "2026-01-01T00:00:00Z",
            "2026-01-01T00:00:02Z",
            limit=2,
        )
        self.assertEqual(result.total_matching_count, 3)
        self.assertEqual(result.returned_count, 2)
        self.assertTrue(result.truncated)
        self.assertEqual(result.records[-1].sample_index, 2)

    def test_rejects_bad_asset_time_range_and_unbounded_limit(self):
        with self.assertRaises(ToolInputError):
            self.tool.query("", "2026-01-01T00:00:00Z", "2026-01-01T00:00:01Z")
        with self.assertRaises(ToolInputError):
            self.tool.query(
                "asset-1",
                "2026-01-01T00:00:02Z",
                "2026-01-01T00:00:01Z",
            )
        with self.assertRaises(ToolInputError):
            self.tool.query(
                "asset-1",
                "2026-01-01T00:00:00Z",
                "2026-01-01T00:00:02Z",
                limit=3,
            )

    def test_missing_file_or_corrupt_line_is_not_silently_ignored(self):
        missing = TelemetryHistoryTool(Path(self.temp.name) / "missing.jsonl")
        with self.assertRaises(TelemetryStoreError):
            missing.query("asset-1", "2026-01-01T00:00:00Z", "2026-01-01T00:00:02Z")
        self.path.write_text("{bad json}\n", encoding="utf-8")
        with self.assertRaisesRegex(TelemetryStoreError, "line 1"):
            self.tool.query(
                "asset-1",
                "2026-01-01T00:00:00Z",
                "2026-01-01T00:00:02Z",
            )


class PredictionToolTests(unittest.TestCase):
    def test_queries_exact_history_and_returns_versioned_prediction_provenance(self):
        dataset = build_dataset()
        config = SequentialTrainingConfig(
            seed=9,
            window_size_s=30,
            forecast_horizon_s=20,
            hidden_layer_sizes=(8,),
            max_iter=20,
        )
        test_run = next(
            run
            for run in dataset.manifest["runs"]
            if run["eval_group"] == "test"
        )
        rows = [
            row
            for row in dataset.telemetry
            if row["run_id"] == test_run["run_id"]
        ]
        with tempfile.TemporaryDirectory() as output:
            data_dir = Path(output) / "data"
            write_dataset(dataset, data_dir)
            artifact = export_prediction_artifact(dataset, config, Path(output) / "model")
            service = PredictionService(artifact.artifact_path)
            tool = PredictionTool(
                TelemetryHistoryTool(data_dir / "telemetry.jsonl"),
                service,
            )
            asset_id = rows[0]["asset_id"]
            result = tool.predict_asset(asset_id, rows[30]["timestamp"])
        self.assertEqual(result["asset_id"], asset_id)
        self.assertEqual(result["prediction"]["artifact_version"], "1.0.0")
        self.assertEqual(result["provenance"]["run_id"], test_run["run_id"])
        self.assertEqual(
            result["provenance"]["artifact_sha256"],
            artifact.artifact_sha256,
        )
        self.assertEqual(result["provenance"]["sample_count"], 31)
        self.assertTrue(result["provenance"]["synthetic_unvalidated"])

    def test_prediction_tool_fails_explicitly_for_insufficient_history(self):
        dataset = build_dataset()
        test_run = next(
            run
            for run in dataset.manifest["runs"]
            if run["eval_group"] == "test"
        )
        rows = [
            row
            for row in dataset.telemetry
            if row["run_id"] == test_run["run_id"]
        ]
        config = SequentialTrainingConfig(
            seed=9,
            window_size_s=30,
            forecast_horizon_s=20,
            hidden_layer_sizes=(8,),
            max_iter=20,
        )
        with tempfile.TemporaryDirectory() as output:
            data_dir = Path(output) / "data"
            write_dataset(dataset, data_dir)
            artifact = export_prediction_artifact(dataset, config, Path(output) / "model")
            tool = PredictionTool(
                TelemetryHistoryTool(data_dir / "telemetry.jsonl"),
                PredictionService(artifact.artifact_path),
            )
            with self.assertRaises(ToolInputError):
                tool.predict_asset(rows[0]["asset_id"], "2026-01-10T00:00:10Z")

    def test_prediction_tool_rejects_mixed_runs_and_irregular_sample_cadence(self):
        dataset = build_dataset()
        test_run = next(
            run
            for run in dataset.manifest["runs"]
            if run["eval_group"] == "test"
        )
        rows = [
            row
            for row in dataset.telemetry
            if row["run_id"] == test_run["run_id"]
        ]
        config = SequentialTrainingConfig(
            seed=9,
            window_size_s=30,
            forecast_horizon_s=20,
            hidden_layer_sizes=(8,),
            max_iter=20,
        )
        with tempfile.TemporaryDirectory() as output:
            data_dir = Path(output) / "data"
            write_dataset(dataset, data_dir)
            artifact = export_prediction_artifact(dataset, config, Path(output) / "model")
            service = PredictionService(artifact.artifact_path)
            telemetry_path = data_dir / "telemetry.jsonl"
            asset_id = rows[0]["asset_id"]
            as_of = rows[30]["timestamp"]
            lines = telemetry_path.read_text(encoding="utf-8").splitlines()
            test_lines = [
                index
                for index, line in enumerate(lines)
                if json.loads(line)["run_id"] == test_run["run_id"]
            ]

            mixed = json.loads(lines[test_lines[15]])
            mixed["run_id"] = "another-run"
            lines[test_lines[15]] = json.dumps(mixed)
            telemetry_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            tool = PredictionTool(TelemetryHistoryTool(telemetry_path), service)
            with self.assertRaisesRegex(ToolInputError, "one run"):
                tool.predict_asset(asset_id, as_of)

            mixed["run_id"] = test_run["run_id"]
            mixed["timestamp"] = (
                datetime.fromisoformat(rows[15]["timestamp"].replace("Z", "+00:00"))
                + timedelta(milliseconds=500)
            ).isoformat(timespec="milliseconds").replace("+00:00", "Z")
            lines[test_lines[15]] = json.dumps(mixed)
            telemetry_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fixed cadence"):
                tool.predict_asset(asset_id, as_of)


if __name__ == "__main__":
    unittest.main()
