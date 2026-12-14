import pandas as pd
import numpy as np

SENSOR_COLUMNS = ["TP2", "Oil_temperature", "Motor_current"]

def load_and_clean_data(file_or_path):
    """Load the supplied MetroPT-style CSV and perform basic cleaning."""
    df = pd.read_csv(file_or_path)

    # Remove common exported DataFrame index columns.
    index_columns = [c for c in df.columns if c.lower().startswith("unnamed")]
    if index_columns:
        df = df.drop(columns=index_columns)

    if "timestamp" not in df.columns:
        raise ValueError("The CSV must contain a 'timestamp' column.")

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        format="%d-%m-%Y %H:%M",
        errors="coerce"
    )

    # Convert measurement columns to numeric where possible.
    for col in df.columns:
        if col != "timestamp":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["timestamp"])
    required = [c for c in SENSOR_COLUMNS if c in df.columns]
    if len(required) != len(SENSOR_COLUMNS):
        missing = sorted(set(SENSOR_COLUMNS) - set(df.columns))
        raise ValueError(f"Missing required sensor columns: {missing}")

    df = df.dropna(subset=SENSOR_COLUMNS)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df

def evenly_sample(df, max_rows=30000):
    """Keep chronological coverage while limiting model runtime."""
    if len(df) <= max_rows:
        return df.copy()
    positions = np.linspace(0, len(df) - 1, max_rows, dtype=int)
    return df.iloc[positions].reset_index(drop=True)
