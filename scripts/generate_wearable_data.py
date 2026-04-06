"""Generate synthetic wearable data for the Digital Twin Health platform."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker


ACTIVITIES = np.array(["rest", "walking", "running", "cycling", "sleeping"])
SLEEP_STAGES = np.array(["awake", "light", "deep", "rem"])
GENDERS = np.array(["female", "male", "non-binary"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic wearable time-series data.")
    parser.add_argument("--users", type=int, default=200, help="Number of users to simulate.")
    parser.add_argument("--days", type=int, default=90, help="Number of historical days to generate.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/wearable.csv"),
        help="Output CSV path.",
    )
    return parser.parse_args()


def activity_for_hour(hour: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    activity = np.full(hour.shape, "rest", dtype=object)

    sleep_mask = (hour >= 22) | (hour < 7)
    activity[sleep_mask] = "sleeping"

    daytime_mask = ~sleep_mask
    active_draw = rng.random(hour.shape)

    walking_mask = daytime_mask & (active_draw < 0.20)
    running_mask = daytime_mask & (active_draw >= 0.20) & (active_draw < 0.26)
    cycling_mask = daytime_mask & (active_draw >= 0.26) & (active_draw < 0.32)

    activity[walking_mask] = "walking"
    activity[running_mask] = "running"
    activity[cycling_mask] = "cycling"
    return activity


def sleep_stage_for_hour(hour: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    stage = np.full(hour.shape, np.nan, dtype=object)
    sleep_mask = (hour >= 22) | (hour < 7)
    if not sleep_mask.any():
        return stage

    probs = np.array([0.10, 0.45, 0.25, 0.20])
    stage[sleep_mask] = rng.choice(SLEEP_STAGES, size=sleep_mask.sum(), p=probs)
    return stage


def circadian_wave(hour_float: np.ndarray) -> np.ndarray:
    morning_peak = np.cos(2 * np.pi * (hour_float - 10) / 24)
    afternoon_peak = np.cos(2 * np.pi * (hour_float - 16) / 24)
    night_trough = -np.cos(2 * np.pi * (hour_float - 3) / 24)
    return 0.45 * morning_peak + 0.35 * afternoon_peak + 0.20 * night_trough


def build_user_profiles(user_ids: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    faker = Faker()
    Faker.seed(42)

    ages = rng.integers(21, 81, size=len(user_ids))
    bmi = np.round(rng.normal(26.5, 4.8, size=len(user_ids)).clip(17.5, 42.0), 1)
    genders = rng.choice(GENDERS, size=len(user_ids), p=[0.48, 0.48, 0.04])
    hypertensive = rng.random(len(user_ids)) < 0.20
    apnea = rng.random(len(user_ids)) < 0.05
    baseline_hr = rng.normal(72, 9, size=len(user_ids)).clip(52, 92)
    baseline_temp = rng.normal(35.3, 0.45, size=len(user_ids)).clip(33.4, 36.8)

    profiles = pd.DataFrame(
        {
            "user_id": user_ids,
            "age": ages,
            "bmi": bmi,
            "gender": genders,
            "is_hypertensive": hypertensive,
            "has_sleep_apnea": apnea,
            "baseline_hr": baseline_hr,
            "baseline_temp": baseline_temp,
            "profile_name": [faker.name() for _ in user_ids],
        }
    )
    return profiles


def inject_missing_values(df: pd.DataFrame, rng: np.random.Generator) -> None:
    metric_columns = [
        "heart_rate",
        "hrv_ms",
        "steps_per_min",
        "calories_burned",
        "spo2_percent",
        "skin_temp_celsius",
        "sleep_stage",
        "systolic_bp",
        "diastolic_bp",
        "stress_score",
    ]
    missing_mask = rng.random(len(df)) < 0.10
    for column in metric_columns:
        df.loc[missing_mask, column] = np.nan


def inject_outliers(df: pd.DataFrame, rng: np.random.Generator) -> None:
    outlier_mask = rng.random(len(df)) < 0.02
    if not outlier_mask.any():
        return

    idx = df.index[outlier_mask]
    df.loc[idx, "heart_rate"] = rng.choice([25, 240], size=len(idx))
    df.loc[idx, "spo2_percent"] = rng.choice([82, 88, 101], size=len(idx))
    df.loc[idx, "skin_temp_celsius"] = rng.choice([28.5, 39.8], size=len(idx))
    df.loc[idx, "steps_per_min"] = rng.choice([250, 320], size=len(idx))
    df.loc[idx, "stress_score"] = rng.choice([0, 100], size=len(idx))


def generate_dataset(users: int, days: int, rng: np.random.Generator) -> pd.DataFrame:
    user_ids = np.arange(1, users + 1)
    profiles = build_user_profiles(user_ids, rng)

    end = pd.Timestamp.now().floor("5min")
    periods = days * 24 * 12
    timestamps = pd.date_range(end=end, periods=periods, freq="5min")

    time_df = pd.DataFrame({"timestamp": timestamps})
    user_df = pd.DataFrame({"user_id": user_ids})
    df = user_df.merge(time_df, how="cross").merge(profiles, on="user_id", how="left")

    hour_float = (
        df["timestamp"].dt.hour
        + df["timestamp"].dt.minute / 60.0
    ).to_numpy()
    hours = df["timestamp"].dt.hour.to_numpy()
    activity = activity_for_hour(hours, rng)
    sleep_stage = sleep_stage_for_hour(hours, rng)
    circadian = circadian_wave(hour_float)

    stress_base = (
        58
        + 18 * (activity == "running")
        + 12 * (activity == "cycling")
        + 4 * (activity == "walking")
        - 10 * (activity == "sleeping")
        + rng.normal(0, 8, len(df))
    )
    stress_score = np.clip(stress_base, 0, 100)

    heart_rate = (
        df["baseline_hr"].to_numpy()
        + 11 * circadian
        + 10 * (activity == "walking")
        + 38 * (activity == "running")
        + 28 * (activity == "cycling")
        - 16 * (activity == "sleeping")
        + 0.12 * (stress_score - 50)
        + rng.normal(0, 4, len(df))
    )
    heart_rate = np.clip(heart_rate, 45, 180)

    hrv_ms = 85 - 0.5 * stress_score - 0.08 * heart_rate + rng.normal(0, 5, len(df))
    hrv_ms = np.clip(hrv_ms, 20, 100)

    steps = np.zeros(len(df))
    steps += (activity == "walking") * rng.integers(60, 121, size=len(df))
    steps += (activity == "running") * rng.integers(130, 201, size=len(df))
    steps += (activity == "cycling") * rng.integers(40, 91, size=len(df))
    steps = np.where(activity == "sleeping", 0, steps)

    calories = (
        1.2
        + 0.04 * heart_rate
        + 0.03 * steps
        + 0.8 * (activity == "running")
        + 0.6 * (activity == "cycling")
        + rng.normal(0, 0.3, len(df))
    )
    calories = np.clip(calories, 0.8, 18.0)

    spo2 = 97.8 - 0.015 * (heart_rate - 70) + rng.normal(0, 0.6, len(df))
    apnea_mask = df["has_sleep_apnea"].to_numpy() & (activity == "sleeping") & (rng.random(len(df)) < 0.18)
    spo2[apnea_mask] -= rng.uniform(2.5, 5.5, size=apnea_mask.sum())
    spo2 = np.clip(spo2, 92, 100)

    skin_temp = (
        df["baseline_temp"].to_numpy()
        + 0.35 * (activity == "running")
        + 0.25 * (activity == "cycling")
        - 0.15 * (activity == "sleeping")
        + rng.normal(0, 0.18, len(df))
    )
    skin_temp = np.clip(skin_temp, 33.0, 37.5)

    systolic = (
        112
        + 0.45 * df["age"].to_numpy()
        + 0.7 * (df["bmi"].to_numpy() - 25)
        + 18 * df["is_hypertensive"].to_numpy()
        + 6 * (activity == "running")
        + 4 * (activity == "cycling")
        + rng.normal(0, 6, len(df))
    )
    systolic = np.clip(systolic, 100, 160)

    diastolic = (
        72
        + 0.22 * df["age"].to_numpy()
        + 0.4 * (df["bmi"].to_numpy() - 25)
        + 10 * df["is_hypertensive"].to_numpy()
        + 3 * (activity == "running")
        + rng.normal(0, 4, len(df))
    )
    diastolic = np.clip(diastolic, 60, 100)

    df["heart_rate"] = np.round(heart_rate, 1)
    df["hrv_ms"] = np.round(hrv_ms, 1)
    df["steps_per_min"] = steps.astype(float)
    df["calories_burned"] = np.round(calories, 2)
    df["spo2_percent"] = np.round(spo2, 1)
    df["skin_temp_celsius"] = np.round(skin_temp, 2)
    df["activity_type"] = activity
    df["sleep_stage"] = sleep_stage
    df["systolic_bp"] = np.round(systolic).astype(float)
    df["diastolic_bp"] = np.round(diastolic).astype(float)
    df["stress_score"] = np.round(stress_score, 1)

    inject_missing_values(df, rng)
    inject_outliers(df, rng)

    return df[
        [
            "user_id",
            "timestamp",
            "heart_rate",
            "hrv_ms",
            "steps_per_min",
            "calories_burned",
            "spo2_percent",
            "skin_temp_celsius",
            "activity_type",
            "sleep_stage",
            "systolic_bp",
            "diastolic_bp",
            "stress_score",
            "age",
            "bmi",
            "gender",
        ]
    ]


def print_summary(df: pd.DataFrame) -> None:
    missing_pct = df.isna().mean().mean() * 100
    print(f"Generated {len(df):,} records for {df['user_id'].nunique()} users.")
    print(
        "Time range:",
        df["timestamp"].min(),
        "to",
        df["timestamp"].max(),
    )
    print(f"Average missingness across columns: {missing_pct:.2f}%")
    print("Activity distribution:")
    print(df["activity_type"].value_counts(normalize=True).mul(100).round(2).to_string())
    print("Key metric summary:")
    print(
        df[
            [
                "heart_rate",
                "hrv_ms",
                "steps_per_min",
                "spo2_percent",
                "stress_score",
                "systolic_bp",
            ]
        ]
        .describe()
        .round(2)
        .to_string()
    )


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(42)
    dataset = generate_dataset(users=args.users, days=args.days, rng=rng)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(args.output, index=False)
    print(f"Saved synthetic wearable data to {args.output}")
    print_summary(dataset)


if __name__ == "__main__":
    main()
