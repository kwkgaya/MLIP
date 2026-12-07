# AI-GENERATED: written by Claude (Anthropic) for the student, not by the student.
"""Data overview, quality analysis and exploratory figures."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from . import config
from .data import MONTHS, clean, inconsistent_temperature, load_raw, period


def _save(name):
    plt.tight_layout()
    plt.savefig(config.FIGURE_DIR / f"{name}.png", dpi=150)
    plt.close()


def run() -> dict:
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    raw = load_raw()
    df = clean(raw)
    y = df[config.TARGET].astype(int)

    summary = {
        "shape": list(raw.shape),
        "dtypes": raw.dtypes.astype(str).to_dict(),
        "missing_pct": (raw.isna().mean() * 100).round(2)[lambda s: s > 0].to_dict(),
        "duplicates": int(raw.duplicated().sum()),
        "bad_temp_rows": int(inconsistent_temperature(raw).sum()),
        "temp_max_before": float(raw["temp"].max()),
        "temp_max_after": float(df["temp"].max()),
        "incident_rate": float(y.mean()),
    }
    raw.head(10).T.to_string(config.RESULTS_DIR / "head10.txt")
    raw.describe().T.round(2).to_string(config.RESULTS_DIR / "numeric_summary.txt")
    raw.describe(exclude="number").T.to_string(
        config.RESULTS_DIR / "categorical_summary.txt")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    sns.histplot(raw["temp"], bins=60, ax=axes[0]).set_title("temp before cleaning (°C)")
    sns.histplot(df["temp"], bins=60, ax=axes[1]).set_title("temp after cleaning (°C)")
    axes[0].set_yscale("log")
    axes[1].set_yscale("log")
    _save("cleaning_temperature")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for flag, label in [(0, "no incident"), (1, "incident")]:
        sns.kdeplot(df.loc[y == flag, "on_train_forecast"], ax=axes[0],
                    label=label, clip=(0, 500))
    axes[0].set_title("Forecast passengers on train")
    axes[0].legend()
    by_station = y.groupby(df["location"]).mean().sort_values()
    by_station.plot.barh(ax=axes[1], title="Incident rate by station")
    axes[1].axvline(y.mean(), color="black", ls="--")
    _save("distributions")

    columns = ["dwell_time", "on_train_bookings", "on_train_forecast",
               "off_train_forecast", "temp", "feels_like", "humidity",
               "wind_speed", "rain_1h", config.TARGET]
    plt.figure(figsize=(7.5, 5.5))
    sns.heatmap(df[columns].astype(float).corr(), annot=True, fmt=".2f",
                cmap="vlag", center=0, annot_kws={"size": 7})
    plt.title("Correlation matrix")
    _save("correlation")

    monthly = y.groupby(period(df)).mean()
    labels = [f"{MONTHS[p % 12][:3]} {str(p // 12)[2:]}" for p in monthly.index]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].plot(labels, monthly.values, marker="o")
    axes[0].tick_params(axis="x", rotation=90)
    axes[0].set_title("Monthly incident rate")
    y.groupby(df["location_hour"]).mean().plot(ax=axes[1], marker="o",
                                               title="Incident rate by hour")
    _save("trends")

    passengers = df["on_train_forecast"] + df["off_train_forecast"]
    cross = passengers / df["dwell_time"].clip(lower=1)
    quintiles = y.groupby(pd.qcut(cross, 5, labels=False)).mean()
    summary["cross_feature_rate_by_quintile"] = [round(v, 3) for v in quintiles]
    summary["station_rate_min_max"] = [float(by_station.min()), float(by_station.max())]
    summary["station_counts"] = df["location"].value_counts().to_dict()

    (config.RESULTS_DIR / "eda.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
