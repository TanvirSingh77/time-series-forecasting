import pandas as pd
import numpy as np
from pathlib import Path
from .utils import setup_logging


def load_sales_data(path, logger=None):
    logger = logger or setup_logging()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Sales dataset not found at {path}")

    df = pd.read_excel(path, engine="openpyxl")
    df.columns = [str(col).strip().lower() for col in df.columns]
    expected_columns = {"state", "date", "total", "category"}
    if not expected_columns.issubset(set(df.columns)):
        raise ValueError(f"Input file must contain columns: {expected_columns}")

    # Rename columns
    df = df.rename(columns={
        "state": "state",
        "date": "date",
        "total": "sales",
        "category": "category"
    })

    # Convert date to datetime
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "state"])

    # Clean sales column: remove commas and convert to float
    df["sales"] = df["sales"].astype(str).str.replace(",", "").astype(float)

    # Convert state to string
    df["state"] = df["state"].astype(str).str.strip()

    logger.info("Loaded dataset with %d rows", len(df))
    return df[["date", "state", "sales", "category"]]


def clean_sales_data(df, logger=None):
    logger = logger or setup_logging()
    df = df.copy()
    initial_count = len(df)
    df = df.drop_duplicates(subset=["state", "date"])
    df = df.sort_values(["state", "date"]).reset_index(drop=True)
    logger.info("Dropped %d duplicate rows and sorted data", initial_count - len(df))

    cleaned_states = []
    output = []
    for state, group in df.groupby("state"):
        state_df = group.set_index("date").asfreq("D")
        state_df["state"] = state
        state_df["category"] = group["category"].mode()[0] if not group["category"].empty else "Unknown"  # Fill category if missing

        # Handle missing sales values
        state_df["sales"] = state_df["sales"].interpolate(method="time", limit_direction="both")
        median_value = state_df["sales"].median()
        state_df["sales"] = state_df["sales"].fillna(median_value)

        # Handle outliers
        q1 = state_df["sales"].quantile(0.25)
        q3 = state_df["sales"].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        state_df["sales"] = state_df["sales"].clip(lower=lower_bound, upper=upper_bound)

        state_df = state_df.reset_index()
        output.append(state_df)
        cleaned_states.append(state)
        logger.info(
            "State=%s cleaned rows=%d start=%s end=%s",
            state,
            len(state_df),
            state_df["date"].min().date(),
            state_df["date"].max().date(),
        )

    result = pd.concat(output, ignore_index=True)
    result = result.sort_values(["state", "date"]).reset_index(drop=True)
    logger.info("Completed preprocessing for %d states", len(cleaned_states))
    return result


def get_state_list(df):
    return sorted(df["state"].unique().tolist())

