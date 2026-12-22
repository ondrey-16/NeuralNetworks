"""Budowanie okien czasowych, etykiet i chronologicznych podziałów danych."""

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "weather" / "train"

def load_csv(filename):
    df = pd.read_csv(DATA_PATH / filename, sep=";")
    df["datetime"] = pd.to_datetime(df["datetime"], format="%d.%m.%Y %H:%M", errors="raise")
    
    return df.set_index("datetime").sort_index()

temperature = load_csv("temperature_train.csv") - 273.15
humidity = load_csv("humidity_train.csv")
pressure = load_csv("pressure_train.csv")
wind = load_csv("wind_speed_train.csv")

def build_dataset(cities=None):
    if cities is None:
        cities = temperature.columns

    X_all = []
    y_temp_all = []
    y_wind_all = []
    dates_all = []

    for city in cities:
        daily = daily_aggregate(city)

        X, y_temp, y_wind, dates = create_time_windows(daily)

        X_all.append(X)
        y_temp_all.append(y_temp)
        y_wind_all.append(y_wind)
        dates_all.extend(dates)

    return (
        np.concatenate(X_all),
        np.concatenate(y_temp_all),
        np.concatenate(y_wind_all),
        pd.DatetimeIndex(dates_all)
    )

def daily_aggregate(city):
    hourly = pd.DataFrame({
        "temp": temperature[city],
        "humidity": humidity[city],
        "pressure": pressure[city],
        "wind": wind[city]
    })

    hourly = hourly.sort_index().asfreq("h")

    daily = hourly.resample("D").agg(
        temp_mean = ("temp", "mean"),
        humidity_mean = ("humidity", "mean"),
        pressure_mean=("pressure", "mean"),
        wind_mean=("wind", "mean"),
        wind_max = ("wind", "max"),
    )

    counts = hourly.resample("D").count()

    daily.loc[counts["temp"] < 24, "temp_mean"] = np.nan

    daily.loc[counts["humidity"] < 24, "humidity_mean"] = np.nan

    daily.loc[counts["pressure"] < 24, "pressure_mean"] = np.nan

    daily.loc[counts["wind"] < 24, ["wind_mean", "wind_max"]] = np.nan

    daily["strong_wind"] = ((daily["wind_max"] >= 6).astype(float)
                            .where(daily["wind_max"].notna()))

    return daily


FEATURES = [
    "temp_mean",
    "humidity_mean",
    "pressure_mean",
    "wind_mean",
    "wind_max"
]

def create_time_windows(df):
    X = []
    y_temp = []
    y_wind = []
    dates = []

    for i in range(len(df) - 4):
        inputs = df.iloc[i:i + 3][FEATURES]

        target = df.iloc[i + 4]

        if inputs.isna().any().any():
            continue

        if pd.isna(target["temp_mean"]):
            continue

        if pd.isna(target["strong_wind"]):
            continue

        X.append(inputs.to_numpy().flatten())

        y_temp.append(target["temp_mean"])
        y_wind.append(target["strong_wind"])

        dates.append(target.name)

    return (
        np.asarray(X, dtype=np.float32).reshape(-1, 15),
        np.asarray(y_temp, dtype=np.float32),
        np.asarray(y_wind, dtype=np.int64),
        pd.DatetimeIndex(dates)
    )