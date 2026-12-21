"""Các bước dùng chung khi huấn luyện mô hình chuỗi thời gian nhiều bước."""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf
from sklearn.preprocessing import StandardScaler

if __package__:
    from . import baseline_models as baseline
else:
    import baseline_models as baseline


SEED = 42
# Mẫu huấn luyện lấy cửa sổ thưa hơn dữ liệu đánh giá để tránh tạo quá nhiều
# mẫu gần nhau, đồng thời vẫn đủ dữ liệu cho mô hình học chuỗi dài.
TRAIN_STRIDE = {"daily": 7, "hourly": 24}


def make_sequence_windows(
    scaled_features: np.ndarray,
    target_indices: np.ndarray,
    known_future_indices: np.ndarray,
    lookback: int,
    horizon: int,
    start: int,
    end: int,
    stride: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tạo các cửa sổ lịch sử, lịch tương lai đã biết và mục tiêu.

    Mỗi cửa sổ dùng vị trí ``i`` làm thời điểm bắt đầu dự báo. Hệ quả là:
    - ``history`` chứa ``lookback`` mốc trước ``i``.
    - ``known_future`` chứa đặc trưng lịch đã biết trước trong khoảng ``i`` tới
      ``i + horizon - 1``.
    - ``targets`` chứa giá trị thời tiết cần dự báo trong cùng khoảng horizon.
    """
    if lookback < 1 or horizon < 1 or stride < 1:
        raise ValueError("lookback, horizon, and stride must be positive")
    if scaled_features.ndim != 2:
        raise ValueError("scaled_features must be a 2-D array")
    if start < 0 or end > len(scaled_features) or start >= end:
        raise ValueError("window bounds must define a non-empty range")

    # Không cho phép cửa sổ lịch sử chạy ra trước dữ liệu hoặc cửa sổ mục tiêu
    # vượt ra sau giới hạn tập train/validation/test.
    first_origin = max(start, lookback)
    last_origin = end - horizon
    origins = np.arange(first_origin, last_origin + 1, stride, dtype=np.int64)
    if not len(origins):
        raise ValueError("the selected date range is too short for these windows")

    # Mỗi origin tạo một chuỗi lịch sử có số chiều
    # (lookback, feature_count); float32 giúp tiết kiệm bộ nhớ và GPU.
    history = np.stack(
        [scaled_features[i - lookback : i] for i in origins]
    ).astype(np.float32)
    # Chỉ lấy các cột trong KNOWN_FUTURE, ví dụ giờ/tháng/ngày dài.
    known_future = np.stack(
        [
            scaled_features[i : i + horizon][:, known_future_indices]
            for i in origins
        ]
    ).astype(np.float32)
    targets = np.stack(
        [
            scaled_features[i : i + horizon][:, target_indices]
            for i in origins
        ]
    ).astype(np.float32)
    return history, known_future, targets, origins


def inverse_targets(
    scaled_targets: np.ndarray,
    scaler: StandardScaler,
    target_names: tuple[str, ...],
    target_indices: np.ndarray,
) -> np.ndarray:
    """Chuyển dự báo về đơn vị thời tiết ban đầu.

    Ngược lại phép chuẩn hóa: x_scaled * scale + mean. Sau đó có thể cắt giá trị
    theo giới hạn vật lý và biến đổi ngược rain_log1p thành lượng mưa thực tế.
    """
    # Chuẩn hóa được fit trên dữ liệu train hoặc full history tùy giai đoạn chạy.
    values = (
        np.asarray(scaled_targets, dtype=np.float64)
        * scaler.scale_[target_indices]
        + scaler.mean_[target_indices]
    )
    result = values.copy()
    for column, name in enumerate(target_names):
        # Cắt nhiệt độ, độ ẩm, áp suất... theo khoảng vật lý hợp lý nếu file
        # baseline đã khai báo PHYSICAL_BOUNDS cho biến đó.
        low, high = baseline.PHYSICAL_BOUNDS.get(name, (None, None))
        result[..., column] = np.clip(
            result[..., column],
            -np.inf if low is None else low,
            np.inf if high is None else high,
        )
        if name == "rain_log1p":
            result[..., column] = np.expm1(
                np.clip(result[..., column], 0.0, 7.0)
            )
    return result


def _metric_table(
    dataset: baseline.Dataset,
    model_name: str,
    actual_scaled: np.ndarray,
    predicted_scaled: np.ndarray,
    split: str,
    fit_seconds: float,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    # Chuyển cả thực tế và dự báo về thang đo gốc trước khi tính MAE/RMSE/R2.
    actual = inverse_targets(
        actual_scaled,
        dataset.scaler,
        dataset.target_names,
        dataset.target_indices,
    )
    predicted = inverse_targets(
        predicted_scaled,
        dataset.scaler,
        dataset.target_names,
        dataset.target_indices,
    )
    rows = baseline._metric_rows(
        dataset,
        model_name,
        actual.reshape(-1, actual.shape[-1]),
        predicted.reshape(-1, predicted.shape[-1]),
        split,
        fit_seconds,
    )
    return pd.DataFrame(rows), actual, predicted


def _prediction_frame(
    times: pd.Series,
    origins: np.ndarray,
    actual: np.ndarray,
    predicted: np.ndarray,
    targets: tuple[str, ...],
    model_prefix: str,
) -> pd.DataFrame:
    # Tách từng origin thành các dòng theo từng mốc forecast để thuận tiện
    # lưu CSV và so sánh thực tế dự báo.
    horizon = actual.shape[1]
    target_times = times.to_numpy()[origins[:, None] + np.arange(horizon)]
    frame = pd.DataFrame(
        {
            "forecast_origin": np.repeat(times.iloc[origins].to_numpy(), horizon),
            "timestamp": target_times.reshape(-1),
        }
    )
    for column, target in enumerate(targets):
        frame[f"actual_{target}"] = actual[:, :, column].reshape(-1)
        frame[f"{model_prefix}_{target}"] = predicted[:, :, column].reshape(-1)
    return frame


def _ensure_output_directories(
    model_dir: Path, result_dir: Path, overwrite: bool
) -> None:
    # Phòng ngừa ghi đè nhầm artifact cũ; --overwrite là cơ chế cho phép chủ
    # động thay thế toàn bộ thư mục kết quả hiện có.
    occupied = any(
        path.is_dir() and any(path.iterdir()) for path in (model_dir, result_dir)
    )
    if occupied and not overwrite:
        raise FileExistsError(
            f"outputs already exist for {model_dir.parent.name}; "
            "pass overwrite=True to replace them"
        )
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)


def run_experiment(
    frequency: str,
    model_name: str,
    model_builder: Callable[[int, int, int, int, int], tf.keras.Model],
    model_dir: Path,
    result_dir: Path,
    *,
    epochs: int = 30,
    batch_size: int = 32,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Huấn luyện, đánh giá và tạo forecast tháng 12 cho một mô hình.

    Quy trình gồm hai giai đoạn:
    1. Chia dữ liệu train/validation/test theo cấu hình baseline để chọn epoch tốt.
    2. Fit lại mô hình trên toàn bộ lịch sử đến 30/11/2026 với epoch đã chọn,
       rồi dự báo 31 ngày hoặc 744 giờ của tháng 12.
    """
    if frequency not in baseline.SPECS:
        raise ValueError(f"frequency must be one of {tuple(baseline.SPECS)}")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")

    # Xóa đồ thị Keras cũ để không giữ tensor hoặc biến trainable của lần chạy
    # trước trong cùng tiến trình notebook.
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    dataset = baseline.load_dataset(frequency)
    model_dir = model_dir / frequency
    result_dir = result_dir / frequency
    _ensure_output_directories(model_dir, result_dir, overwrite)

    spec = dataset.spec
    lookback = spec["lookback"]
    horizon = spec["horizon"]
    # Đánh dấu các cột lịch đã biết trước bằng chỉ số trong tensor đặc trưng.
    known_indices = np.array(
        [
            dataset.features.columns.get_loc(name)
            for name in baseline.KNOWN_FUTURE[frequency]
        ],
        dtype=np.int64,
    )

    train_stride = TRAIN_STRIDE[frequency]
    evaluation_stride = horizon
    # Train dùng stride thưa để tăng số lượng cửa sổ nhưng giảm lệch giữa các
    # mẫu liên tiếp; validation/test lấy origin theo đúng từng horizon.
    train_x, train_known, train_y, _ = make_sequence_windows(
        dataset.scaled,
        dataset.target_indices,
        known_indices,
        lookback,
        horizon,
        *dataset.split_bounds["train"],
        train_stride,
    )
    train_window_count = len(train_y)
    validation_x, validation_known, validation_y, validation_origins = (
        make_sequence_windows(
            dataset.scaled,
            dataset.target_indices,
            known_indices,
            lookback,
            horizon,
            *dataset.split_bounds["validation"],
            evaluation_stride,
        )
    )
    test_x, test_known, test_y, test_origins = make_sequence_windows(
        dataset.scaled,
        dataset.target_indices,
        known_indices,
        lookback,
        horizon,
        *dataset.split_bounds["test"],
        evaluation_stride,
    )

    model = model_builder(
        lookback,
        len(dataset.feature_names),
        horizon,
        len(known_indices),
        len(dataset.target_names),
    )
    # EarlyStopping tránh overfit bằng cách dừng dựa trên val_loss. Mỗi khi
    # plateau, ReduceLROnPlateau giảm learning rate để tiếp tục tinh chỉnh.
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", patience=2, factor=0.5, min_lr=1e-5
        ),
    ]
    started = time.perf_counter()
    history = model.fit(
        [train_x, train_known],
        train_y,
        validation_data=([validation_x, validation_known], validation_y),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        callbacks=callbacks,
        verbose=2,
    )
    evaluation_seconds = time.perf_counter() - started
    # Epoch có val_loss thấp nhất trên lần đánh giá đầu là epoch dùng lại cho
    # mô hình cuối fit trên toàn bộ dữ liệu lịch sử.
    best_epoch = int(np.argmin(history.history["val_loss"])) + 1

    validation_prediction = model.predict(
        [validation_x, validation_known], batch_size=batch_size, verbose=0
    )
    test_prediction = model.predict(
        [test_x, test_known], batch_size=batch_size, verbose=0
    )
    validation_metrics, _, _ = _metric_table(
        dataset,
        model_name,
        validation_y,
        validation_prediction,
        "validation",
        evaluation_seconds,
    )
    test_metrics, test_actual, test_prediction_values = _metric_table(
        dataset,
        model_name,
        test_y,
        test_prediction,
        "test",
        evaluation_seconds,
    )
    validation_metrics.to_csv(result_dir / "validation_metrics.csv", index=False)
    test_metrics.to_csv(result_dir / "test_metrics.csv", index=False)
    pd.DataFrame(history.history).assign(
        epoch=np.arange(1, len(history.history["loss"]) + 1)
    ).to_csv(result_dir / "training_history.csv", index=False)
    _prediction_frame(
        dataset.times,
        test_origins,
        test_actual,
        test_prediction_values,
        dataset.output_target_names,
        model_name.lower(),
    ).to_csv(result_dir / "test_predictions.csv", index=False)

    del model, train_x, train_known, train_y, validation_x, validation_known
    del validation_y, test_x, test_known, test_y, validation_prediction, test_prediction
    tf.keras.backend.clear_session()

    # Giai đoạn cuối fit lại scaler trên toàn bộ lịch sử, không dùng scaler train
    # để forecast có thang chuẩn phản ánh toàn bộ dữ liệu đến 30/11/2026.
    final_scaler = StandardScaler().fit(
        dataset.features.to_numpy(dtype=np.float64)
    )
    final_scaled = final_scaler.transform(
        dataset.features.to_numpy(dtype=np.float64)
    ).astype(np.float32)
    final_x, final_known, final_y, _ = make_sequence_windows(
        final_scaled,
        dataset.target_indices,
        known_indices,
        lookback,
        horizon,
        0,
        len(final_scaled),
        train_stride,
    )

    tf.keras.utils.set_random_seed(SEED)
    final_model = model_builder(
        lookback,
        len(dataset.feature_names),
        horizon,
        len(known_indices),
        len(dataset.target_names),
    )
    started = time.perf_counter()
    final_model.fit(
        [final_x, final_known],
        final_y,
        epochs=best_epoch,
        batch_size=batch_size,
        shuffle=True,
        verbose=2,
    )
    final_fit_seconds = time.perf_counter() - started
    del final_x, final_known, final_y

    future_times = baseline._forecast_timestamps(dataset)
    future_known_all = baseline._future_known_scaled(
        dataset, future_times, final_scaler
    )
    # future_known có batch dimension vì Keras nhận tensor đầu vào dạng batch.
    future_known = future_known_all[:, known_indices][np.newaxis, ...]
    forecast_scaled = final_model.predict(
        [final_scaled[-lookback:][np.newaxis, ...], future_known],
        batch_size=batch_size,
        verbose=0,
    )[0]
    forecast_values = inverse_targets(
        forecast_scaled,
        final_scaler,
        dataset.target_names,
        dataset.target_indices,
    )
    forecast = pd.DataFrame({"timestamp": future_times})
    for column, target in enumerate(dataset.output_target_names):
        forecast[target] = forecast_values[:, column]
    forecast.to_csv(result_dir / "forecast_december_2026.csv", index=False)

    model_path = model_dir / "model_final.keras"
    final_model.save(model_path)
    joblib.dump(final_scaler, model_dir / "scaler_final.joblib", compress=3)
    metadata = {
        "frequency": frequency,
        "model": model_name,
        "architecture": final_model.name,
        "split_ranges": baseline.SPLITS,
        "sample_counts": {
            "train_windows": train_window_count,
            "validation_origins": len(validation_origins),
            "test_origins": len(test_origins),
        },
        "training_stride": train_stride,
        "evaluation_origin_stride": evaluation_stride,
        "lookback": lookback,
        "forecast_horizon": horizon,
        "known_future_features": list(baseline.KNOWN_FUTURE[frequency]),
        "feature_columns": list(dataset.feature_names),
        "target_columns": list(dataset.output_target_names),
        "best_epoch": best_epoch,
        "batch_size": batch_size,
        "training_data_start": str(dataset.times.iloc[0].date()),
        "training_data_end": str(dataset.times.iloc[-1]),
        "forecast_start": str(future_times[0]),
        "forecast_end": str(future_times[-1]),
        "timezone": "local ERA5 time (UTC+07:00)",
        "evaluation_scaler_fit": "train split",
        "final_scaler_fit": "full history through 2026-11-30",
        "evaluation_fit_seconds": evaluation_seconds,
        "final_fit_seconds": final_fit_seconds,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "tensorflow": tf.__version__,
        },
    }
    (model_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {
        "frequency": frequency,
        "metadata": metadata,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "forecast": forecast,
        "model_path": model_path,
        "result_dir": result_dir,
    }


def load_results(
    frequency: str,
    model_name: str,
    model_dir: Path,
    result_dir: Path,
) -> dict[str, Any]:
    """Nạp artifact đã lưu và kiểm tra forecast tháng 12.

    Hàm kiểm tra kỹ tên mô hình, tần suất, horizon, timestamp, tên cột và giá trị
    hữu hạn để phát hiện artifact không khớp thay vì âm thầm đọc dữ liệu sai.
    """
    if frequency not in baseline.SPECS:
        raise ValueError(f"frequency must be one of {tuple(baseline.SPECS)}")
    model_dir = model_dir / frequency
    result_dir = result_dir / frequency
    metadata_path = model_dir / "metadata.json"
    model_path = model_dir / "model_final.keras"
    scaler_path = model_dir / "scaler_final.joblib"
    forecast_path = result_dir / "forecast_december_2026.csv"
    for path in (metadata_path, model_path, scaler_path, forecast_path):
        if not path.is_file():
            raise FileNotFoundError(f"model artifact not found: {path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    forecast = pd.read_csv(forecast_path, parse_dates=["timestamp"])
    expected_times = pd.date_range(
        "2026-12-01",
        periods=baseline.SPECS[frequency]["horizon"],
        freq=baseline.SPECS[frequency]["frequency"],
    )
    if metadata.get("model") != model_name:
        raise ValueError(f"saved artifact is not a {model_name} model")
    if metadata.get("frequency") != frequency:
        raise ValueError(f"saved metadata frequency does not match {frequency}")
    if metadata.get("forecast_horizon") != len(expected_times):
        raise ValueError("saved forecast horizon does not match the model settings")
    if not pd.DatetimeIndex(forecast["timestamp"]).equals(expected_times):
        raise ValueError("saved forecast does not cover the full December range")
    expected_columns = {"timestamp", *metadata["target_columns"]}
    if set(forecast.columns) != expected_columns:
        raise ValueError("saved forecast columns do not match model targets")
    if not np.isfinite(
        forecast.drop(columns="timestamp").to_numpy(dtype=np.float64)
    ).all():
        raise ValueError("saved forecast contains non-finite values")
    return {
        "frequency": frequency,
        "metadata": metadata,
        "forecast": forecast,
        "model_path": model_path,
        "scaler_path": scaler_path,
        "result_dir": result_dir,
    }
