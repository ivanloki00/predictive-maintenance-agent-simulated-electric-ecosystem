"""Train and export the reproducible synthetic sequential troubleshooting model."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import random
import uuid

from .simulator import (
    DegradationMode,
    SyntheticRunConfig,
    generate_dataset,
    write_dataset,
)
from .training import (
    SequentialTrainingConfig,
    export_prediction_artifact,
    train_sequential_model,
)


def build_training_runs(seed: int) -> list[SyntheticRunConfig]:
    run_id_rng = random.Random(seed)
    modes = (
        DegradationMode.NONE,
        DegradationMode.IGBT_THERMAL_FATIGUE,
        DegradationMode.DC_LINK_CAPACITOR,
        DegradationMode.INSULATION,
        DegradationMode.PHASE_IMBALANCE,
    )
    started_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
    runs: list[SyntheticRunConfig] = []
    for index in range(30):
        profile = "solar_utility" if index % 2 == 0 else "ev_nb"
        runs.append(
            SyntheticRunConfig(
                run_id=str(uuid.UUID(int=run_id_rng.getrandbits(128), version=4)),
                asset_id=f"{'FREESUN' if profile == 'solar_utility' else 'NB'}-TRAIN-{index + 1:02d}",
                profile=profile,
                seed=seed + index,
                started_at=started_at + timedelta(days=index),
                duration_s=300,
                physical_step_ms=250,
                sampling_period_ms=1000,
                prediction_horizon_s=120,
                degradation_mode=modes[index % len(modes)],
                degradation_onset_fraction=0.5,
                ambient_temperature_c=25,
                sensor_noise_stddev=0.5,
                nominal_power_kw=1000 if profile == "solar_utility" else 120,
                thermal_time_constant_s=75,
                temperature_rise_at_full_load_c=25,
                insulation_baseline_megaohm=50,
                esr_baseline_mohm=2,
                thermal_failure_threshold_c=135,
                esr_failure_ratio=3,
                insulation_failure_megaohm=0.1,
            )
        )
    return runs


def run_training(output_dir: Path, seed: int) -> dict[str, object]:
    runs = build_training_runs(seed)
    dataset = generate_dataset(
        runs,
        train_fraction=0.5,
        validation_fraction=0.25,
    )
    config = SequentialTrainingConfig(
        seed=seed,
        window_size_s=30,
        forecast_horizon_s=120,
        hidden_layer_sizes=(32, 16),
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.2,
        event_cooldown_s=30,
    )
    report = train_sequential_model(dataset, config)
    artifact = export_prediction_artifact(dataset, config, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_dataset(dataset, output_dir)
    payload = {
        **asdict(report),
        "prediction_artifact": artifact.to_dict(),
    }

    report_path = output_dir / "training_report.json"
    temporary = report_path.with_suffix(".json.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
        temporary.replace(report_path)
    except OSError:
        if temporary.exists():
            temporary.unlink()
        raise
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="directory for dataset, training report, and exports",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = run_training(args.output, args.seed)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
