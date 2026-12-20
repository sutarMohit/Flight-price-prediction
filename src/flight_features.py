import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class FlightFeatureEngineer(BaseEstimator, TransformerMixin):
    """Convert the raw flight-fare columns into model-ready date/time/duration features."""

    def fit(self, X, y=None):
        return self

    @staticmethod
    def _to_minutes(value):
        if pd.isna(value):
            return np.nan
        s = str(value).strip().lower()
        hours = re.search(r'(\d+)\s*h', s)
        minutes = re.search(r'(\d+)\s*m', s)
        # Also accept strings such as "2h 50m" and "170"
        if hours or minutes:
            return (int(hours.group(1)) * 60 if hours else 0) + (int(minutes.group(1)) if minutes else 0)
        if re.fullmatch(r'\d+(\.0+)?', s):
            return float(s)
        return np.nan

    @staticmethod
    def _clock_parts(value):
        if pd.isna(value):
            return np.nan, np.nan
        s = str(value).strip()
        # Dataset values commonly look like "22:20" or "1:10 AM 22 Mar"
        match = re.search(r'(\d{1,2}):(\d{2})', s)
        if not match:
            return np.nan, np.nan
        hour, minute = int(match.group(1)), int(match.group(2))
        # Convert explicit AM/PM clock values to 24-hour time.
        ampm = re.search(r'\b(AM|PM)\b', s, flags=re.I)
        if ampm:
            marker = ampm.group(1).upper()
            hour = hour % 12
            if marker == "PM":
                hour += 12
        if hour > 23 or minute > 59:
            return np.nan, np.nan
        return hour, minute

    def transform(self, X):
        df = X.copy()
        # Normalize expected column names without requiring a particular capitalization.
        df.columns = [str(c).strip() for c in df.columns]

        out = pd.DataFrame(index=df.index)

        for col in ["Airline", "Source", "Destination", "Total_Stops", "Additional_Info", "Route"]:
            if col in df.columns:
                out[col] = df[col].astype("object")

        if "Date_of_Journey" in df.columns:
            dates = pd.to_datetime(df["Date_of_Journey"], dayfirst=True, errors="coerce")
            out["Journey_Day"] = dates.dt.day
            out["Journey_Month"] = dates.dt.month
            out["Journey_Weekday"] = dates.dt.dayofweek
            out["Journey_Year"] = dates.dt.year

        for source_col, prefix in [("Dep_Time", "Dep"), ("Arrival_Time", "Arrival")]:
            if source_col in df.columns:
                parts = df[source_col].apply(self._clock_parts)
                out[f"{prefix}_Hour"] = parts.apply(lambda x: x[0])
                out[f"{prefix}_Minute"] = parts.apply(lambda x: x[1])

        if "Duration" in df.columns:
            out["Duration_Minutes"] = df["Duration"].apply(self._to_minutes)

        if "Total_Stops" in df.columns:
            stops = df["Total_Stops"].astype(str).str.lower().str.strip()
            mapping = {"non-stop": 0, "non stop": 0}
            numeric = stops.str.extract(r'(\d+)')[0]
            out["Stops_Count"] = numeric.astype(float)
            out.loc[stops.isin(mapping), "Stops_Count"] = 0

        if "Route" in df.columns:
            route = df["Route"].fillna("").astype(str)
            # Keep route as a categorical signal, and add a simple route-length feature.
            out["Route_Leg_Count"] = route.apply(
                lambda s: max(0, len([p for p in re.split(r'[\s>→-]+', s) if p and p.upper() not in {"NA", "NAN"}]) - 1)
            )

        # Ensure expected columns are present even if a supplied dataset omits one.
        for col in ["Airline", "Source", "Destination", "Total_Stops", "Additional_Info", "Route"]:
            if col not in out.columns:
                out[col] = "Unknown"

        return out
