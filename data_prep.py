"""Data cleaning and feature engineering for FootLens Analytics."""
import numpy as np
import pandas as pd


def rating_num(s):
    """Extract the first numeric rating from a text value."""
    return pd.to_numeric(s.astype(str).str.extract(r"([-+]?\d*\.?\d+)")[0], errors="coerce")


def row_mean(data, cols):
    """Calculate row-wise means using only columns present in the dataset."""
    cols = [c for c in cols if c in data.columns]
    if not cols:
        return pd.Series(np.nan, index=data.index)
    return data[cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)


def prepare(df):
    """Clean raw records and derive the measures used by the dashboard."""
    # Work on a copy so the source dataframe remains unchanged.
    df = df.copy()

    # Remove accidental whitespace from column headings.
    df.columns = df.columns.str.strip()

    # Trim text fields and standardise common missing-value strings as NaN.
    for c in df.columns:
        if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c]):
            s = df[c].astype(str).str.strip()
            df[c] = s.where(~s.str.lower().isin(["nan", "none", ""]), np.nan)

    # Standardise injury labels so case variants are counted as one injury type.
    if "Injury" in df.columns:
        df["Injury"] = df["Injury"].astype("string").str.strip().str.lower()

    # Convert core numerical fields to numeric values; invalid entries become missing.
    for c in ["Age", "FIFA rating", "GD"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Parse injury and return dates for date arithmetic and month grouping.
    for c in ["Date of Injury", "Date of return"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")

    # Extract numeric values from player-rating text columns.
    for c in df.columns:
        if "Player_rating" in c:
            df[c] = rating_num(df[c])

    # Identify the three-match windows used for team goal-difference averages.
    bg = [f"Match{i}_before_injury_GD" for i in range(1, 4)]
    dg = [f"Match{i}_missed_match_GD" for i in range(1, 4)]
    ag = [f"Match{i}_after_injury_GD" for i in range(1, 4)]

    # Identify player-rating columns before injury and after returning.
    br = [f"Match{i}_before_injury_Player_rating" for i in range(1, 4)]
    ar = [f"Match{i}_after_injury_Player_rating" for i in range(1, 4)]

    # Calculate time between injury and return; negative durations are invalid.
    df["Injury Duration"] = (df["Date of return"] - df["Date of Injury"]).dt.days
    df.loc[df["Injury Duration"] < 0, "Injury Duration"] = np.nan

    # Average team goal difference across the before, absence, and after windows.
    df["Avg GD Before"] = row_mean(df, bg)
    df["Avg GD During"] = row_mean(df, dg)
    df["Avg GD After"] = row_mean(df, ag)

    # Define performance drop as before-injury average GD minus absence average GD.
    df["Team Performance Drop"] = df["Avg GD Before"] - df["Avg GD During"]

    # Average player ratings before injury and after returning.
    df["Avg Rating Before"] = row_mean(df, br)
    df["Avg Rating After"] = row_mean(df, ar)

    # Calculate the change in player rating after recovery.
    df["Rating Change"] = df["Avg Rating After"] - df["Avg Rating Before"]

    # Extract calendar month fields for seasonal injury-pattern analysis.
    df["Injury Month"] = df["Date of Injury"].dt.month_name()
    df["Month Number"] = df["Date of Injury"].dt.month

    # Categorise the observed team performance drop; this is not medical severity.
    df["Impact Level"] = df["Team Performance Drop"].apply(
        lambda x: "Unknown" if pd.isna(x) else "High" if x > .75 else "Moderate" if x > .25 else "Low"
    )
    return df
