# AI-GENERATED: written by Claude (Anthropic) for the student, not by the student.
"""Data ingestion, schema validation, quality checks, cleaning and splitting."""
import pandas as pd

from . import config

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
TEXT_COLUMNS = ["origin", "dest", "location", "weather_main", "month", "day",
                "location_part_of_day", "origin_part_of_day",
                "dest_part_of_day", "train_route_id", "train_class"]
NUMERIC_COLUMNS = ["dwell_time", "on_train_bookings", "on_train_forecast",
                   "off_train_bookings", "off_train_forecast", "temp",
                   "feels_like", "temp_min", "temp_max", "pressure",
                   "humidity", "wind_speed", "rain_1h", "snow_1h",
                   "clouds_all", "year", "location_hour", "train_service",
                   "train_amplitude_record"]


def validate_schema(df: pd.DataFrame, require_target: bool = True) -> None:
    """Raise ValueError if columns are missing, mistyped or out of range."""
    required = TEXT_COLUMNS + NUMERIC_COLUMNS
    if require_target:
        required = required + [config.TARGET]
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    wrong = [c for c in NUMERIC_COLUMNS
             if not pd.api.types.is_numeric_dtype(df[c])]
    if wrong:
        raise ValueError(f"Non-numeric columns: {wrong}")
    if not df["location_hour"].between(0, 23).all():
        raise ValueError("location_hour must be between 0 and 23")
    if not df["month"].isin(MONTHS).all():
        raise ValueError("Unknown month name")


def load_raw(path=config.DATA_PATH) -> pd.DataFrame:
    """Load the CSV, drop the saved row index and validate the schema."""
    df = pd.read_csv(path).drop(columns=["Unnamed: 0"], errors="ignore")
    validate_schema(df)
    return df


def inconsistent_temperature(df: pd.DataFrame) -> pd.Series:
    """Flag rows whose temp lies outside their own [temp_min, temp_max]."""
    tolerance = 0.01
    return ((df["temp"] < df["temp_min"] - tolerance)
            | (df["temp"] > df["temp_max"] + tolerance))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Consistency fix: replace impossible temp with the min/max midpoint.

    It uses only values from the same row, so it cannot leak information
    between training and test data and is safe to apply before splitting.
    """
    out = df.copy()
    bad = inconsistent_temperature(out)
    out.loc[bad, "temp"] = (out.loc[bad, "temp_min"]
                            + out.loc[bad, "temp_max"]) / 2
    return out


def period(df: pd.DataFrame) -> pd.Series:
    """Sortable month number (year * 12 + month index)."""
    return df["year"] * 12 + df["month"].map({m: i for i, m in enumerate(MONTHS)})


def temporal_split(df: pd.DataFrame):
    """Return (X_train, X_test, y_train, y_test), each in time order."""
    ordered = df.assign(_p=period(df)).sort_values("_p", kind="stable")
    year, month = config.TEST_START
    is_test = ordered["_p"] >= year * 12 + month - 1
    ordered = ordered.drop(columns="_p")
    X, y = ordered.drop(columns=config.TARGET), ordered[config.TARGET].astype(int)
    return X[~is_test], X[is_test], y[~is_test], y[is_test]
