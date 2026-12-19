"""Huấn luyện mô hình baseline theo thời gian, đánh giá và dự báo tháng 12/2026 cho DT14."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
# Thư mục gốc của dự án và các thư mục lưu dữ liệu, mô hình, kết quả.
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models" / "baseline"
RESULT_DIR = ROOT / "results" / "baseline"
DATA_END = pd.Timestamp("2026-11-30 23:00:00")
# Cả ba tập chia theo thời gian cố định và không chồng lấn nhau.
SPLITS = {
    "train": ("2000-01-01", "2018-12-31"),
    "validation": ("2019-01-01", "2022-12-31"),
    "test": ("2023-01-01", "2026-11-30"),
}
RF_N_ESTIMATORS = (100, 200, 300)
RF_MAX_DEPTHS: tuple[int | None, ...] = (10, 20, None)

# Các biến mục tiêu dùng cho dữ liệu thời tiết theo ngày.
DAILY_TARGETS = (
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "rain_sum",
    "precipitation_hours",
    "sunshine_duration",
    "shortwave_radiation_sum",
    "wind_speed_10m_max",
    "wind_dir_sin",
    "wind_dir_cos",
)
DAILY_FEATURES = (
    *DAILY_TARGETS[:6],
    "daylight_duration",
    *DAILY_TARGETS[6:],
    "month_sin",
    "month_cos",
    "doy_sin",
    "doy_cos",
)
HOURLY_TARGETS = (
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "pressure_msl",
    "cloud_cover",
    "wind_speed_10m",
    "shortwave_radiation",
    "rain_log1p",
    "wind_dir_sin",
    "wind_dir_cos",
)
HOURLY_FEATURES = (
    *HOURLY_TARGETS[:7],
    "rain_log1p",
    "wind_dir_sin",
    "wind_dir_cos",
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
)
KNOWN_FUTURE = {
    "daily": ("daylight_duration", "month_sin", "month_cos", "doy_sin", "doy_cos"),
    "hourly": ("hour_sin", "hour_cos", "doy_sin", "doy_cos"),
}
SPECS = {
    "daily": {
        "file": "DT14_ERA5_Daily.csv",
        "time_column": "date",
        "frequency": "D",
        "lookback": 30,
        "horizon": 31,
        "features": DAILY_FEATURES,
        "targets": DAILY_TARGETS,
        "primary_target": "temperature_2m_mean",
    },
    "hourly": {
        "file": "DT14_ERA5_Hourly.csv",
        "time_column": "time",
        "frequency": "h",
        "lookback": 72,
        "horizon": 744,
        "features": HOURLY_FEATURES,
        "targets": HOURLY_TARGETS,
        "primary_target": "temperature_2m",
    },
}
PHYSICAL_BOUNDS = {
    "relative_humidity_2m": (0.0, 100.0),
    "cloud_cover": (0.0, 100.0),
    "wind_speed_10m": (0.0, None),
    "shortwave_radiation": (0.0, None),
    "rain_log1p": (0.0, 7.0),
    "rain_sum": (0.0, None),
    "precipitation_hours": (0.0, 24.0),
    "sunshine_duration": (0.0, 86400.0),
    "shortwave_radiation_sum": (0.0, None),
    "wind_speed_10m_max": (0.0, None),
    "wind_dir_sin": (-1.0, 1.0),
    "wind_dir_cos": (-1.0, 1.0),
}


@dataclass
class Dataset:
    frequency: str
    spec: dict[str, Any]
    times: pd.Series
    features: pd.DataFrame
    scaler: StandardScaler
    scaled: np.ndarray
    target_indices: np.ndarray
    split_bounds: dict[str, tuple[int, int]]

    @property
    def target_names(self) -> tuple[str, ...]:
        return self.spec["targets"]

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self.spec["features"]

    @property
    def output_target_names(self) -> tuple[str, ...]:
        return tuple("rain" if name == "rain_log1p" else name for name in self.target_names)


def temporal_split_bounds(times: pd.Series | pd.DatetimeIndex, frequency: str) -> dict[str, tuple[int, int]]:
    """Trả về khoảng chỉ số nửa mở cho các tập train, validation và test cố định."""
    if frequency not in SPECS:
        raise ValueError(f"frequency must be one of {tuple(SPECS)}, got {frequency!r}")

    index = pd.DatetimeIndex(times)
    if not index.is_monotonic_increasing or index.has_duplicates:
        raise ValueError("timestamps must be strictly increasing and unique")

    step = pd.Timedelta(days=1) if frequency == "daily" else pd.Timedelta(hours=1)
    bounds = {
        name: (
            int(index.searchsorted(pd.Timestamp(start))),
            int(index.searchsorted(pd.Timestamp(end) + pd.Timedelta(days=1))),
        )
        for name, (start, end) in SPLITS.items()
    }
    if bounds["train"][1] != bounds["validation"][0]:
        raise ValueError("train and validation timestamps must be contiguous")
    if bounds["validation"][1] != bounds["test"][0]:
        raise ValueError("validation and test timestamps must be contiguous")
    for name, (start, end) in bounds.items():
        if start >= end:
            raise ValueError(f"{name} split contains no timestamps")
    if index[bounds["train"][0]] != pd.Timestamp(SPLITS["train"][0]):
        raise ValueError("dataset does not begin at the required train date")
    if index[bounds["test"][1] - 1] != DATA_END.floor("D") + pd.Timedelta(hours=23 if frequency == "hourly" else 0):
        raise ValueError("dataset does not end at 2026-11-30")
    if not index.to_series().diff().dropna().eq(step).all():
        raise ValueError("timestamps must be continuous at the expected frequency")
    return bounds


def build_feature_frame(data: pd.DataFrame, frequency: str) -> pd.DataFrame:
    """Tạo đặc trưng theo đúng các phép biến đổi đã định nghĩa trong notebook EDA."""
    if frequency not in SPECS:
        raise ValueError(f"frequency must be one of {tuple(SPECS)}, got {frequency!r}")
    times = data[SPECS[frequency]["time_column"]]
    day_of_year = times.dt.day_of_year

    if frequency == "daily":
        features = data[
            [
                "temperature_2m_mean",
                "temperature_2m_max",
                "temperature_2m_min",
                "rain_sum",
                "precipitation_hours",
                "sunshine_duration",
                "daylight_duration",
                "shortwave_radiation_sum",
                "wind_speed_10m_max",
            ]
        ].copy()
        direction = np.deg2rad(data["wind_direction_10m_dominant"])
        features["wind_dir_sin"] = np.sin(direction)
        features["wind_dir_cos"] = np.cos(direction)
        features["month_sin"] = np.sin(2 * np.pi * times.dt.month / 12)
        features["month_cos"] = np.cos(2 * np.pi * times.dt.month / 12)
    else:
        features = data[
            [
                "temperature_2m",
                "relative_humidity_2m",
                "dew_point_2m",
                "pressure_msl",
                "cloud_cover",
                "wind_speed_10m",
                "shortwave_radiation",
            ]
        ].copy()
        rain = pd.to_numeric(data["rain"], errors="raise")
        if (rain < 0).any():
            raise ValueError("rain must be non-negative before applying log1p")
        features["rain_log1p"] = np.log1p(rain)
        direction = np.deg2rad(data["wind_direction_10m"])
        features["wind_dir_sin"] = np.sin(direction)
        features["wind_dir_cos"] = np.cos(direction)
        features["hour_sin"] = np.sin(2 * np.pi * times.dt.hour / 24)
        features["hour_cos"] = np.cos(2 * np.pi * times.dt.hour / 24)

    features["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    features["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    features = features.loc[:, SPECS[frequency]["features"]]
    if not np.isfinite(features.to_numpy(dtype=np.float64)).all():
        raise ValueError(f"{frequency} feature values contain missing or non-finite data")
    return features


def load_dataset(frequency: str, data_path: Path | None = None) -> Dataset:
    """Nạp dữ liệu lịch sử đến 30/11/2026; loại bỏ hoàn toàn các bản ghi sau thời điểm này."""
    if frequency not in SPECS:
        raise ValueError(f"frequency must be one of {tuple(SPECS)}, got {frequency!r}")
    spec = SPECS[frequency]
    time_column = spec["time_column"]
    path = data_path or DATA_DIR / spec["file"]
    data = pd.read_csv(path, encoding="utf-8-sig", parse_dates=[time_column])
    data[time_column] = pd.to_datetime(data[time_column])
    if data[time_column].dt.tz is not None:
        data[time_column] = data[time_column].dt.tz_localize(None)
    data = data.loc[data[time_column] <= DATA_END].sort_values(time_column).reset_index(drop=True)

    features = build_feature_frame(data, frequency)
    times = data[time_column]
    bounds = temporal_split_bounds(times, frequency)
    train_end = bounds["train"][1]
    # Scaler chỉ được fit trên tập train để tránh rò rỉ dữ liệu từ validation/test.
    scaler = StandardScaler()
    scaler.fit(features.iloc[:train_end].to_numpy(dtype=np.float64))
    scaled = scaler.transform(features.to_numpy(dtype=np.float64)).astype(np.float32)
    target_indices = np.array([features.columns.get_loc(name) for name in spec["targets"]])
    return Dataset(frequency, spec, times, features, scaler, scaled, target_indices, bounds)


def make_windows(
    scaled_features: np.ndarray,
    target_indices: np.ndarray,
    lookback: int,
    start: int,
    end: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo mẫu dự báo một bước sao cho thời điểm mục tiêu thuộc khoảng [start, end)."""
    target_rows = np.arange(max(start, lookback), end, dtype=np.int64)
    if not len(target_rows):
        raise ValueError(f"no target timestamps in range [{start}, {end})")
    windows = np.lib.stride_tricks.sliding_window_view(
        scaled_features, lookback, axis=0
    )
    x = windows[target_rows - lookback].transpose(0, 2, 1).reshape(len(target_rows), -1)
    y = scaled_features[target_rows][:, target_indices]
    return np.ascontiguousarray(x, dtype=np.float32), np.ascontiguousarray(y), target_rows


def _target_values(dataset: Dataset, scaled_targets: np.ndarray) -> np.ndarray:
    # Đưa dự đoán về thang đo ban đầu, sau đó áp ràng buộc vật lý và biến đổi lượng mưa.
    indices = dataset.target_indices
    values = scaled_targets.astype(np.float64) * dataset.scaler.scale_[indices] + dataset.scaler.mean_[indices]
    result = values.copy()
    for column, name in enumerate(dataset.target_names):
        if name in PHYSICAL_BOUNDS:
            low, high = PHYSICAL_BOUNDS[name]
            result[..., column] = np.clip(
                result[..., column],
                -np.inf if low is None else low,
                np.inf if high is None else high,
            )
        if name == "rain_log1p":
            result[..., column] = np.expm1(np.clip(result[..., column], 0.0, 7.0))
    return result


def _actual_values(dataset: Dataset, row_indices: np.ndarray) -> np.ndarray:
    # Chuyển giá trị thực sang đơn vị vật lý để tính metric và xuất CSV.
    values = dataset.features.iloc[row_indices, dataset.target_indices].to_numpy(dtype=np.float64)
    actual = values.copy()
    for column, name in enumerate(dataset.target_names):
        if name == "rain_log1p":
            actual[:, column] = np.expm1(actual[:, column])
    return actual


def _metric_rows(
    dataset: Dataset,
    model_name: str,
    actual: np.ndarray,
    predictions: np.ndarray,
    split: str,
    fit_seconds: float,
) -> list[dict[str, Any]]:
    rows = []
    for column, target in enumerate(dataset.output_target_names):
        error = actual[:, column] - predictions[:, column]
        total = np.sum((actual[:, column] - actual[:, column].mean()) ** 2)
        rows.append(
            {
                "model": model_name,
                "split": split,
                "target": target,
                "samples": len(actual),
                "fit_seconds": fit_seconds,
                "MAE": float(np.mean(np.abs(error))),
                "RMSE": float(np.sqrt(np.mean(error**2))),
                "R2": float(1 - np.sum(error**2) / total) if total > 0 else float("nan"),
            }
        )
    return rows


def _normalized_mae(actual_scaled: np.ndarray, predicted_scaled: np.ndarray) -> float:
    return float(np.mean(np.abs(actual_scaled - predicted_scaled)))


def _make_forest(
    frequency: str,
    n_estimators: int,
    max_depth: int | None,
    *,
    warm_start: bool = False,
) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=5,
        max_features=0.33 if frequency == "daily" else 0.1,
        max_samples=None if frequency == "daily" else 30000,
        random_state=42,
        n_jobs=-1,
        warm_start=warm_start,
    )


def _fit_random_forest_grid(
    dataset: Dataset,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
) -> tuple[dict[str, Any], RandomForestRegressor, list[dict[str, Any]], float]:
    # Giảm mẫu validation khi cần, nhưng giữ thứ tự thời gian để grid có chi phí hợp lý.
    validation_stride = max(1, int(np.ceil(len(x_validation) / 5000)))
    x_selection = x_validation[::validation_stride]
    y_selection = y_validation[::validation_stride]
    rows: list[dict[str, Any]] = []
    best: tuple[float, dict[str, Any]] | None = None
    best_model: RandomForestRegressor | None = None

    for depth in RF_MAX_DEPTHS:
        model = _make_forest(dataset.frequency, RF_N_ESTIMATORS[0], depth, warm_start=True)
        cumulative_seconds = 0.0
        for n_estimators in RF_N_ESTIMATORS:
            model.set_params(n_estimators=n_estimators)
            started = time.perf_counter()
            model.fit(x_train, y_train)
            cumulative_seconds += time.perf_counter() - started
            score = _normalized_mae(y_selection, model.predict(x_selection))
            params = {"n_estimators": n_estimators, "max_depth": depth}
            rows.append(
                {
                    **params,
                    "max_depth": "None" if depth is None else depth,
                    "validation_stride": validation_stride,
                    "validation_samples": len(y_selection),
                    "validation_nMAE": score,
                    "cumulative_fit_seconds": cumulative_seconds,
                }
            )
            print(f"RF grid {dataset.frequency} {params}: nMAE={score:.5f}", flush=True)
            if best is None or score < best[0]:
                best = (score, params)
                best_model = model

    if best is None or best_model is None:
        raise RuntimeError("Random Forest validation grid produced no model")
    del model, best_model
    gc.collect()
    refit_started = time.perf_counter()
    best_model = _make_forest(
        dataset.frequency,
        best[1]["n_estimators"],
        best[1]["max_depth"],
    ).fit(x_train, y_train)
    elapsed = float(
        sum(
            row["cumulative_fit_seconds"]
            for row in rows
            if row["n_estimators"] == RF_N_ESTIMATORS[-1]
        )
        + time.perf_counter()
        - refit_started
    )
    return best[1], best_model, rows, elapsed


def _future_known_scaled(
    dataset: Dataset,
    future_times: pd.DatetimeIndex,
    scaler: StandardScaler,
) -> np.ndarray:
    spec = dataset.spec
    future = pd.DataFrame(0.0, index=np.arange(len(future_times)), columns=spec["features"])
    doy = future_times.day_of_year
    if dataset.frequency == "daily":
        future["month_sin"] = np.sin(2 * np.pi * future_times.month / 12)
        future["month_cos"] = np.cos(2 * np.pi * future_times.month / 12)
    else:
        future["hour_sin"] = np.sin(2 * np.pi * future_times.hour / 24)
        future["hour_cos"] = np.cos(2 * np.pi * future_times.hour / 24)
    future["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    future["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    if dataset.frequency == "daily":
        daylight_index = dataset.features.columns.get_loc("daylight_duration")
        seasonal_daylight = (
            dataset.features.iloc[: dataset.split_bounds["test"][1], daylight_index]
            .groupby(dataset.times.iloc[: dataset.split_bounds["test"][1]].dt.day_of_year)
            .mean()
        )
        daylight = seasonal_daylight.reindex(doy)
        if daylight.isna().any():
            raise ValueError("cannot derive all future daylight_duration values from history")
        future["daylight_duration"] = daylight.to_numpy()

    return scaler.transform(future.to_numpy(dtype=np.float64)).astype(np.float32)


def recursive_forecast(
    model: Any,
    history_scaled: np.ndarray,
    future_known_scaled: np.ndarray,
    target_indices: np.ndarray,
    target_names: tuple[str, ...],
    scaler_mean: np.ndarray,
    scaler_scale: np.ndarray,
    lookback: int,
) -> np.ndarray:
    """Dự báo đệ quy từ ngữ cảnh lịch sử và các đặc trưng thời gian đã biết trong tương lai."""
    history = np.asarray(history_scaled, dtype=np.float32).copy()
    if history.ndim != 2 or not len(history):
        raise ValueError("history_scaled must be a non-empty 2-D feature array")
    if history.shape[1] != future_known_scaled.shape[1]:
        raise ValueError("history and future known rows must have the same feature count")
    if history.shape[0] < lookback:
        raise ValueError("history is shorter than the model lookback")
    if len(future_known_scaled) == 0:
        raise ValueError("future_known_scaled must contain at least one future row")

    forecasts = np.empty((len(future_known_scaled), len(target_indices)), dtype=np.float64)
    for step, known_row in enumerate(future_known_scaled):
        prediction = np.asarray(model.predict(history[-lookback:].reshape(1, -1))).reshape(-1)
        if prediction.size != len(target_indices):
            raise ValueError("model prediction count does not match target feature count")
        raw = prediction * scaler_scale[target_indices] + scaler_mean[target_indices]
        for column, name in enumerate(target_names):
            low, high = PHYSICAL_BOUNDS.get(name, (None, None))
            raw[column] = np.clip(
                raw[column],
                -np.inf if low is None else low,
                np.inf if high is None else high,
            )
        forecasts[step] = raw
        next_row = known_row.copy()
        next_row[target_indices] = (raw - scaler_mean[target_indices]) / scaler_scale[target_indices]
        history = np.vstack((history, next_row))
    for column, name in enumerate(target_names):
        if name == "rain_log1p":
            forecasts[:, column] = np.expm1(np.clip(forecasts[:, column], 0.0, 7.0))
    return forecasts


def _forecast_timestamps(dataset: Dataset) -> pd.DatetimeIndex:
    spec = dataset.spec
    periods = spec["horizon"] + 1
    result = pd.date_range(dataset.times.iloc[-1], periods=periods, freq=spec["frequency"])[1:]
    expected_end = pd.Timestamp("2026-12-31 23:00:00" if dataset.frequency == "hourly" else "2026-12-31")
    if result[0] != pd.Timestamp("2026-12-01") or result[-1] != expected_end:
        raise ValueError(f"{dataset.frequency} forecast timestamps do not match December 2026")
    return result


def _predict_scaled(model: Any, x: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict(x), dtype=np.float32)


def _ensure_output_directories(frequency: str, overwrite: bool) -> tuple[Path, Path]:
    model_dir = MODEL_DIR / frequency
    result_dir = RESULT_DIR / frequency
    occupied = any(path.is_dir() and any(path.iterdir()) for path in (model_dir, result_dir))
    if occupied and not overwrite:
        raise FileExistsError(
            f"Baseline outputs already exist for {frequency}; pass overwrite=True to replace them"
        )
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    return model_dir, result_dir


def run_experiment(frequency: str, *, overwrite: bool = False) -> dict[str, Any]:
    """Huấn luyện LR/RF, chọn mô hình bằng validation, đánh giá test, rồi refit và dự báo tháng 12."""
    if frequency not in SPECS:
        raise ValueError(f"frequency must be one of {tuple(SPECS)}, got {frequency!r}")
    dataset = load_dataset(frequency)
    model_dir, result_dir = _ensure_output_directories(frequency, overwrite)
    # Tạo cửa sổ lịch sử cho từng tập; chỉ trượt một bước theo timestamp mục tiêu.
    split_windows = {
        name: make_windows(dataset.scaled, dataset.target_indices, dataset.spec["lookback"], *bounds)
        for name, bounds in dataset.split_bounds.items()
    }
    x_train, y_train, train_rows = split_windows["train"]
    x_validation, y_validation, validation_rows = split_windows["validation"]
    x_test, _, test_rows = split_windows["test"]
    counts = {name: len(values[0]) for name, values in split_windows.items()}
    print(f"{frequency} số mẫu: {counts}; số đặc trưng sau cửa sổ: {x_train.shape[1]}", flush=True)

    training_metrics: list[dict[str, Any]] = []
    validation_metrics: list[dict[str, Any]] = []
    test_metrics: list[dict[str, Any]] = []
    validation_scores: dict[str, float] = {}
    fit_seconds: dict[str, float] = {}

    started = time.perf_counter()
    linear = LinearRegression()
    linear.fit(x_train, y_train)
    fit_seconds["Linear Regression"] = time.perf_counter() - started

    train_stride = max(1, int(np.ceil(len(x_train) / 10000)))
    linear_train_prediction = _target_values(dataset, _predict_scaled(linear, x_train[::train_stride]))
    train_actual = _actual_values(dataset, train_rows[::train_stride])
    training_metrics.extend(
        _metric_rows(dataset, "Linear Regression", train_actual, linear_train_prediction, "train", fit_seconds["Linear Regression"])
    )
    linear_val_scaled = _predict_scaled(linear, x_validation)
    linear_val = _target_values(dataset, linear_val_scaled)
    val_actual = _actual_values(dataset, validation_rows)
    validation_metrics.extend(
        _metric_rows(dataset, "Linear Regression", val_actual, linear_val, "validation", fit_seconds["Linear Regression"])
    )
    validation_scores["Linear Regression"] = _normalized_mae(y_validation, linear_val_scaled)

    best_rf_params, random_forest, grid_rows, grid_seconds = _fit_random_forest_grid(
        dataset, x_train, y_train, x_validation, y_validation
    )
    fit_seconds["Random Forest grid"] = grid_seconds
    rf_val_scaled = _predict_scaled(random_forest, x_validation)
    rf_val = _target_values(dataset, rf_val_scaled)
    validation_metrics.extend(
        _metric_rows(dataset, "Random Forest", val_actual, rf_val, "validation", grid_seconds)
    )
    validation_scores["Random Forest"] = _normalized_mae(y_validation, rf_val_scaled)

    rf_train_prediction = _target_values(dataset, _predict_scaled(random_forest, x_train[::train_stride]))
    training_metrics.extend(
        _metric_rows(dataset, "Random Forest", train_actual, rf_train_prediction, "train", grid_seconds)
    )

    selected_name = min(validation_scores, key=validation_scores.get)
    print(f"{frequency} validation nMAE: {validation_scores}; mô hình được chọn={selected_name}", flush=True)

    # Đánh giá test chỉ sau khi cấu hình đã được chọn trên validation.
    linear_test_scaled = _predict_scaled(linear, x_test)
    linear_test = _target_values(dataset, linear_test_scaled)
    test_actual = _actual_values(dataset, test_rows)
    test_metrics.extend(
        _metric_rows(dataset, "Linear Regression", test_actual, linear_test, "test", fit_seconds["Linear Regression"])
    )
    rf_test_scaled = _predict_scaled(random_forest, x_test)
    rf_test = _target_values(dataset, rf_test_scaled)
    test_metrics.extend(
        _metric_rows(dataset, "Random Forest", test_actual, rf_test, "test", grid_seconds)
    )

    pd.DataFrame(training_metrics).to_csv(result_dir / "training_metrics.csv", index=False)
    pd.DataFrame(validation_metrics).to_csv(result_dir / "validation_metrics.csv", index=False)
    pd.DataFrame(test_metrics).to_csv(result_dir / "test_metrics.csv", index=False)
    pd.DataFrame(grid_rows).to_csv(result_dir / "rf_grid_search.csv", index=False)

    test_frame = pd.DataFrame({"timestamp": dataset.times.iloc[test_rows].to_numpy()})
    for column, target in enumerate(dataset.output_target_names):
        test_frame[f"actual_{target}"] = test_actual[:, column]
        test_frame[f"linear_regression_{target}"] = linear_test[:, column]
        test_frame[f"random_forest_{target}"] = rf_test[:, column]
    test_frame.to_csv(result_dir / "test_predictions.csv", index=False)

    importance = pd.DataFrame({
        "lag": np.repeat(np.arange(dataset.spec["lookback"], 0, -1), len(dataset.feature_names)),
        "feature": np.tile(dataset.feature_names, dataset.spec["lookback"]),
        "importance": random_forest.feature_importances_,
    })
    importance.to_csv(result_dir / "feature_importance.csv", index=False)

    del (
        split_windows,
        x_train,
        y_train,
        train_rows,
        x_validation,
        y_validation,
        validation_rows,
        x_test,
        test_rows,
        linear_val_scaled,
        rf_val_scaled,
        linear_test_scaled,
        rf_test_scaled,
        linear_test,
        rf_test,
        test_actual,
        test_frame,
        linear,
        random_forest,
    )
    gc.collect()
    # Sau khi chốt mô hình bằng validation và test, fit lại trên toàn bộ dữ liệu hợp lệ.
    final_scaler = StandardScaler().fit(dataset.features.to_numpy(dtype=np.float64))
    final_scaled = final_scaler.transform(dataset.features.to_numpy(dtype=np.float64)).astype(np.float32)
    x_all, y_all, _ = make_windows(
        final_scaled,
        dataset.target_indices,
        dataset.spec["lookback"],
        0,
        len(final_scaled),
    )
    if selected_name == "Linear Regression":
        final_model: Any = LinearRegression()
    else:
        final_model = _make_forest(
            frequency,
            best_rf_params["n_estimators"],
            best_rf_params["max_depth"],
        )
    final_started = time.perf_counter()
    final_model.fit(x_all, y_all)
    final_fit_seconds = time.perf_counter() - final_started

    future_times = _forecast_timestamps(dataset)
    # Các đặc trưng lịch được biết trước được tạo cho toàn bộ tháng 12.
    known_final = _future_known_scaled(dataset, future_times, final_scaler)
    # Với từng bước tương lai, kết quả dự đoán trước được đưa trở lại ngữ cảnh lịch sử.
    final_predictions = recursive_forecast(
        final_model,
        final_scaled[-dataset.spec["lookback"] :],
        known_final,
        dataset.target_indices,
        dataset.target_names,
        final_scaler.mean_,
        final_scaler.scale_,
        dataset.spec["lookback"],
    )
    forecast_frame = pd.DataFrame({"timestamp": future_times})
    for column, target in enumerate(dataset.output_target_names):
        forecast_frame[target] = final_predictions[:, column]
    forecast_frame.to_csv(result_dir / "forecast_december_2026.csv", index=False)

    bundle = {
        "model": final_model,
        "scaler": final_scaler,
        "frequency": frequency,
        "feature_columns": list(dataset.feature_names),
        "target_columns": list(dataset.target_names),
        "output_target_columns": list(dataset.output_target_names),
        "lookback": dataset.spec["lookback"],
        "forecast_horizon": dataset.spec["horizon"],
        "trained_from": str(dataset.times.iloc[0].date()),
        "trained_through": str(dataset.times.iloc[-1]),
        "rf_hyperparameters": best_rf_params,
        "selected_model": selected_name,
    }
    joblib.dump(bundle, model_dir / "model_final.joblib", compress=3)

    metadata = {
        "frequency": frequency,
        "selected_model": selected_name,
        "selection_metric": "mean validation MAE in standardized target space",
        "validation_scores": validation_scores,
        "best_random_forest_parameters": best_rf_params,
        "split_ranges": SPLITS,
        "sample_counts": counts,
        "feature_columns": list(dataset.feature_names),
        "target_columns": list(dataset.output_target_names),
        "known_future_features": list(KNOWN_FUTURE[frequency]),
        "lookback": dataset.spec["lookback"],
        "forecast_horizon": dataset.spec["horizon"],
        "training_data_start": str(dataset.times.iloc[0].date()),
        "training_data_end": str(dataset.times.iloc[-1]),
        "final_fit_seconds": final_fit_seconds,
        "evaluation_fit_seconds": fit_seconds,
        "scaler_fit": "train split for evaluation; full valid history for final model",
        "forecast_start": str(future_times[0]),
        "forecast_end": str(future_times[-1]),
        "timezone": "local ERA5 time (UTC+07:00)",
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    (model_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {
        "frequency": frequency,
        "selected_model": selected_name,
        "metadata": metadata,
        "training_metrics": pd.DataFrame(training_metrics),
        "validation_metrics": pd.DataFrame(validation_metrics),
        "test_metrics": pd.DataFrame(test_metrics),
        "forecast": forecast_frame,
        "model_path": model_dir / "model_final.joblib",
        "result_dir": result_dir,
    }


def load_results(frequency: str) -> dict[str, Any]:
    """Nạp lần chạy đã hoàn thành và kiểm tra forecast có đúng phạm vi tháng 12 hay không."""
    if frequency not in SPECS:
        raise ValueError(f"frequency must be one of {tuple(SPECS)}, got {frequency!r}")
    model_dir = MODEL_DIR / frequency
    result_dir = RESULT_DIR / frequency
    metadata_path = model_dir / "metadata.json"
    model_path = model_dir / "model_final.joblib"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"baseline metadata not found: {metadata_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"final model not found: {model_path}")

    tables = {
        name: pd.read_csv(result_dir / f"{name}.csv")
        for name in (
            "training_metrics",
            "validation_metrics",
            "test_metrics",
            "rf_grid_search",
            "test_predictions",
            "feature_importance",
        )
    }
    forecast_path = result_dir / "forecast_december_2026.csv"
    forecast = pd.read_csv(forecast_path, parse_dates=["timestamp"])
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected_horizon = SPECS[frequency]["horizon"]
    expected_training_end = pd.Timestamp(
        "2026-11-30 23:00:00" if frequency == "hourly" else "2026-11-30"
    )
    expected_end = pd.Timestamp(
        "2026-12-31 23:00:00" if frequency == "hourly" else "2026-12-31"
    )
    expected_targets = {
        "rain" if name == "rain_log1p" else name
        for name in SPECS[frequency]["targets"]
    }
    expected_columns = {"timestamp", *expected_targets}
    if metadata.get("frequency") != frequency:
        raise ValueError(f"saved metadata frequency does not match {frequency}")
    if metadata.get("forecast_horizon") != expected_horizon:
        raise ValueError(f"saved metadata horizon does not match {expected_horizon}")
    if pd.Timestamp(metadata.get("training_data_end")) != expected_training_end:
        raise ValueError("final model was not trained through 2026-11-30")
    if len(forecast) != expected_horizon:
        raise ValueError(f"{frequency} forecast has {len(forecast)} rows, expected {expected_horizon}")
    if set(forecast.columns) != expected_columns:
        raise ValueError("saved forecast target columns do not match the model specification")
    if forecast["timestamp"].iloc[0] != pd.Timestamp("2026-12-01"):
        raise ValueError(f"{frequency} forecast does not start on 2026-12-01")
    if forecast["timestamp"].iloc[-1] != expected_end:
        raise ValueError(f"{frequency} forecast does not end on {expected_end}")
    expected_step = pd.Timedelta(hours=1) if frequency == "hourly" else pd.Timedelta(days=1)
    if not pd.DatetimeIndex(forecast["timestamp"]).to_series().diff().dropna().eq(expected_step).all():
        raise ValueError("saved forecast timestamps are not continuous")
    if not np.isfinite(forecast.drop(columns="timestamp").to_numpy(dtype=np.float64)).all():
        raise ValueError("saved forecast contains non-finite target values")
    return {
        "frequency": frequency,
        "metadata": metadata,
        "tables": tables,
        "forecast": forecast,
        "model_path": model_path,
        "result_dir": result_dir,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frequency", choices=(*SPECS, "all"), default="all")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    frequencies = tuple(SPECS) if args.frequency == "all" else (args.frequency,)
    for frequency in frequencies:
        result = run_experiment(frequency, overwrite=args.overwrite)
        print(
            f"{frequency} complete: selected {result['selected_model']}; "
            f"forecast saved to {result['result_dir'] / 'forecast_december_2026.csv'}",
            flush=True,
        )


if __name__ == "__main__":
    main()
