"""Huấn luyện GRU dự báo trực tiếp nhiều bước cho dữ liệu DT14 theo ngày và giờ."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf
import joblib
from sklearn.preprocessing import StandardScaler

# Hỗ trợ cả hai cách gọi: dạng package (`python -m src.gru_models`)
# và chạy trực tiếp file từ thư mục `src`.
if __package__:
    from . import baseline_models as baseline
else:
    import baseline_models as baseline


ROOT = Path(__file__).resolve().parents[1]
# Tách artifact GRU khỏi baseline để không ghi đè mô hình hoặc kết quả cũ.
MODEL_DIR = ROOT / "models" / "gru"
RESULT_DIR = ROOT / "results" / "gru"
# Cố định seed để các lần chạy có thể tái lập tốt hơn.
SEED = 42
# Số đơn vị ẩn trong tầng GRU và tầng Dense sau encoder.
GRU_UNITS = 32
# Giảm chồng lặp cửa sổ huấn luyện: một mẫu mỗi tuần cho daily,
# một mẫu mỗi ngày cho hourly.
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
    """Tạo cửa sổ lịch sử, lịch tương lai đã biết và mục tiêu trong [start, end)."""
    # Kiểm tra cấu hình và phạm vi để tránh tạo cửa sổ rỗng hoặc lệch chỉ số.
    if lookback < 1 or horizon < 1 or stride < 1:
        raise ValueError("lookback, horizon, and stride must be positive")
    if scaled_features.ndim != 2:
        raise ValueError("scaled_features must be a 2-D array")
    if start < 0 or end > len(scaled_features) or start >= end:
        raise ValueError("window bounds must define a non-empty range inside scaled_features")

    # Mỗi origin là chỉ số đầu tiên cần dự báo. Các bước mục tiêu của một mẫu
    # bắt đầu từ origin và kết thúc trước origin + horizon.
    first_origin = max(start, lookback)
    last_origin = end - horizon
    origins = np.arange(first_origin, last_origin + 1, stride, dtype=np.int64)
    if not len(origins):
        raise ValueError(f"range [{start}, {end}) is too short for the requested windows")

    # Đầu vào lịch sử có dạng (số_mẫu, lookback, số_đặc_trưng).
    x = np.stack([scaled_features[i - lookback : i] for i in origins])
    # Chỉ lấy các biến tương lai biết trước (ví dụ giờ/ngày trong năm),
    # không đưa thời tiết quan sát được trong tương lai vào mô hình.
    known = np.stack(
        [scaled_features[i : i + horizon, known_future_indices] for i in origins]
    )
    # Mục tiêu có đủ horizon timestamp cho từng origin; dự báo là direct,
    # không lấy dự đoán bước trước để tạo đầu vào bước tiếp theo.
    targets = np.stack(
        [scaled_features[i : i + horizon, :][:, target_indices] for i in origins]
    )
    # Mảng contiguous và float32 phù hợp với TensorFlow, giảm chi phí chuyển đổi.
    return (
        np.ascontiguousarray(x, dtype=np.float32),
        np.ascontiguousarray(known, dtype=np.float32),
        np.ascontiguousarray(targets, dtype=np.float32),
        origins,
    )


def _make_model(
    lookback: int,
    feature_count: int,
    horizon: int,
    known_future_count: int,
    target_count: int,
) -> tf.keras.Model:
    # Encoder nén lookback bước lịch sử thành một vector ngữ cảnh.
    history = tf.keras.Input(shape=(lookback, feature_count), name="history")
    # Đặc trưng lịch tương lai được cung cấp cho mọi bước trong chân trời.
    known_future = tf.keras.Input(
        shape=(horizon, known_future_count), name="known_future"
    )
    context = tf.keras.layers.GRU(GRU_UNITS, name="history_encoder")(history)
    # Nối lịch tương lai đã biết với vector ngữ cảnh lịch sử trước khi dự báo.
    future_context = tf.keras.layers.Flatten(name="flatten_future_calendar")(
        known_future
    )
    context = tf.keras.layers.Concatenate()([context, future_context])
    context = tf.keras.layers.Dense(GRU_UNITS, activation="relu")(context)
    # Một lần gọi mạng trả về tất cả target ở tất cả bước tương lai.
    outputs = tf.keras.layers.Dense(horizon * target_count, name="forecast_flat")(
        context
    )
    outputs = tf.keras.layers.Reshape((horizon, target_count), name="forecast")(
        outputs
    )

    model = tf.keras.Model(
        inputs=(history, known_future), outputs=outputs, name="dt14_direct_gru"
    )
    # MAE trên dữ liệu đã chuẩn hóa giúp các biến có đơn vị khác nhau
    # đóng góp cân bằng hơn vào hàm mất mát.
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="mae",
        metrics=["mae"],
    )
    return model


def _inverse_targets(
    scaled_targets: np.ndarray,
    scaler: StandardScaler,
    target_names: tuple[str, ...],
    target_indices: np.ndarray,
) -> np.ndarray:
    # Hoàn tác StandardScaler cho từng biến mục tiêu để metrics/CSV dùng
    # đúng đơn vị gốc như độ C, mm, %, km/h.
    values = (
        np.asarray(scaled_targets, dtype=np.float64) * scaler.scale_[target_indices]
        + scaler.mean_[target_indices]
    )
    result = values.copy()
    for column, name in enumerate(target_names):
        # Giới hạn các biến theo ràng buộc vật lý đã dùng trong baseline.
        low, high = baseline.PHYSICAL_BOUNDS.get(name, (None, None))
        result[..., column] = np.clip(
            result[..., column],
            -np.inf if low is None else low,
            np.inf if high is None else high,
        )
        if name == "rain_log1p":
            # Mưa hourly được huấn luyện ở log1p; đổi ngược thành mm sau scaling.
            result[..., column] = np.expm1(
                np.clip(result[..., column], 0.0, 7.0)
            )
    return result


def _metric_table(
    dataset: baseline.Dataset,
    actual_scaled: np.ndarray,
    predicted_scaled: np.ndarray,
    split: str,
    fit_seconds: float,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    # Đưa cả actual lẫn dự báo về đơn vị gốc trước khi tính MAE/RMSE/R².
    actual = _inverse_targets(
        actual_scaled,
        dataset.scaler,
        dataset.target_names,
        dataset.target_indices,
    )
    predicted = _inverse_targets(
        predicted_scaled,
        dataset.scaler,
        dataset.target_names,
        dataset.target_indices,
    )
    # Gộp origin và các bước horizon thành trục mẫu để dùng chung helper metrics.
    flat_actual = actual.reshape(-1, actual.shape[-1])
    flat_predicted = predicted.reshape(-1, predicted.shape[-1])
    rows = baseline._metric_rows(
        dataset, "GRU", flat_actual, flat_predicted, split, fit_seconds
    )
    return pd.DataFrame(rows), actual, predicted


def _prediction_frame(
    times: pd.Series,
    origins: np.ndarray,
    actual: np.ndarray,
    predicted: np.ndarray,
    output_target_names: tuple[str, ...],
) -> pd.DataFrame:
    # Mỗi origin có một dãy timestamp tương lai liên tục dài bằng horizon.
    horizon = actual.shape[1]
    target_times = times.to_numpy()[origins[:, None] + np.arange(horizon)]
    # Lưu origin và timestamp mục tiêu để có thể lọc/so sánh từng chân trời test.
    frame = pd.DataFrame(
        {
            "forecast_origin": np.repeat(times.iloc[origins].to_numpy(), horizon),
            "timestamp": target_times.reshape(-1),
        }
    )
    # Tách actual và GRU theo từng biến, thuận tiện cho phân tích và biểu đồ.
    for column, output_name in enumerate(output_target_names):
        frame[f"actual_{output_name}"] = actual[:, :, column].reshape(-1)
        frame[f"gru_{output_name}"] = predicted[:, :, column].reshape(-1)
    return frame


def _ensure_output_directories(
    frequency: str, overwrite: bool
) -> tuple[Path, Path]:
    # Không âm thầm ghi đè kết quả trước đó; chỉ cho phép khi người dùng
    # truyền rõ --overwrite.
    model_dir = MODEL_DIR / frequency
    result_dir = RESULT_DIR / frequency
    occupied = any(
        path.is_dir() and any(path.iterdir()) for path in (model_dir, result_dir)
    )
    if occupied and not overwrite:
        raise FileExistsError(
            f"GRU outputs already exist for {frequency}; pass overwrite=True to replace them"
        )
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    return model_dir, result_dir


def _predict(
    model: tf.keras.Model,
    x: np.ndarray,
    known_future: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    # Đóng gói dự báo để mọi lần gọi dùng cùng batch_size và kiểu dữ liệu.
    return np.asarray(
        model.predict([x, known_future], batch_size=batch_size, verbose=0),
        dtype=np.float32,
    )


def run_experiment(
    frequency: str,
    *,
    epochs: int = 30,
    batch_size: int = 32,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Huấn luyện, đánh giá, fit mô hình cuối và dự báo cho một tần suất."""
    # Không cho phép cấu hình tần suất hoặc số epoch không hợp lệ.
    if frequency not in baseline.SPECS:
        raise ValueError(f"frequency must be one of {tuple(baseline.SPECS)}")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")

    # Xóa graph cũ và cố định seed trước mỗi thí nghiệm để hạn chế
    # trạng thái còn sót từ lần huấn luyện trước.
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    # Pipeline baseline dùng chung cách đọc dữ liệu, feature engineering,
    # split thời gian và scaler chỉ fit trên train cho giai đoạn đánh giá.
    dataset = baseline.load_dataset(frequency)
    model_dir, result_dir = _ensure_output_directories(frequency, overwrite)
    lookback = dataset.spec["lookback"]
    horizon = dataset.spec["horizon"]
    # Xác định vị trí các đặc trưng tương lai được phép dùng làm đầu vào.
    known_future_indices = np.array(
        [
            dataset.features.columns.get_loc(name)
            for name in baseline.KNOWN_FUTURE[frequency]
        ],
        dtype=np.int64,
    )
    # Đánh giá mỗi chân trời ở các origin không chồng lặp để metric phản ánh
    # dự báo trọn 31 ngày/744 giờ trên các đoạn test độc lập.
    train_stride = TRAIN_STRIDE[frequency]
    evaluation_stride = horizon

    # Tạo cửa sổ huấn luyện chỉ từ khoảng train. Stride giúp giới hạn số mẫu,
    # đặc biệt với dữ liệu hourly có hàng trăm nghìn timestamp.
    train_x, train_known, train_y, _ = make_sequence_windows(
        dataset.scaled,
        dataset.target_indices,
        known_future_indices,
        lookback,
        horizon,
        *dataset.split_bounds["train"],
        train_stride,
    )
    train_window_count = len(train_y)
    # Validation và test dùng stride bằng horizon, tránh đếm lặp timestamp
    # khi nhiều dự báo nhiều bước chồng lên nhau.
    validation_x, validation_known, validation_y, validation_origins = (
        make_sequence_windows(
            dataset.scaled,
            dataset.target_indices,
            known_future_indices,
            lookback,
            horizon,
            *dataset.split_bounds["validation"],
            evaluation_stride,
        )
    )
    test_x, test_known, test_y, test_origins = make_sequence_windows(
        dataset.scaled,
        dataset.target_indices,
        known_future_indices,
        lookback,
        horizon,
        *dataset.split_bounds["test"],
        evaluation_stride,
    )

    # Dựng GRU và theo dõi loss validation để chọn epoch tốt nhất.
    model = _make_model(
        lookback,
        len(dataset.feature_names),
        horizon,
        len(known_future_indices),
        len(dataset.target_names),
    )
    callbacks = [
        # Dừng sớm nếu validation không cải thiện; khôi phục trọng số tốt nhất.
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        # Giảm learning rate khi validation loss chững lại.
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", patience=2, factor=0.5, min_lr=1e-5
        ),
    ]
    # Huấn luyện có validation; shuffle chỉ xáo trộn các cửa sổ train,
    # không làm đảo thứ tự bên trong từng chuỗi.
    fit_started = time.perf_counter()
    training_history = model.fit(
        [train_x, train_known],
        train_y,
        validation_data=([validation_x, validation_known], validation_y),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        callbacks=callbacks,
        verbose=2,
    )
    evaluation_fit_seconds = time.perf_counter() - fit_started
    # Epoch có val_loss thấp nhất sẽ được dùng khi fit lại trên toàn lịch sử.
    best_epoch = int(np.argmin(training_history.history["val_loss"])) + 1

    # Dự báo riêng từng split và tính metrics bằng đơn vị vật lý.
    validation_prediction_scaled = _predict(
        model, validation_x, validation_known, batch_size
    )
    test_prediction_scaled = _predict(model, test_x, test_known, batch_size)
    validation_metrics, _, _ = _metric_table(
        dataset,
        validation_y,
        validation_prediction_scaled,
        "validation",
        evaluation_fit_seconds,
    )
    test_metrics, test_actual, test_prediction = _metric_table(
        dataset,
        test_y,
        test_prediction_scaled,
        "test",
        evaluation_fit_seconds,
    )

    # Lưu metric, lịch sử loss và dự báo test để notebook có thể đọc lại
    # mà không cần huấn luyện lại mô hình.
    validation_metrics.to_csv(result_dir / "validation_metrics.csv", index=False)
    test_metrics.to_csv(result_dir / "test_metrics.csv", index=False)
    pd.DataFrame(training_history.history).assign(
        epoch=np.arange(1, len(training_history.history["loss"]) + 1)
    ).to_csv(result_dir / "training_history.csv", index=False)
    _prediction_frame(
        dataset.times,
        test_origins,
        test_actual,
        test_prediction,
        dataset.output_target_names,
    ).to_csv(result_dir / "test_predictions.csv", index=False)

    # Giải phóng tensor/mô hình đánh giá trước khi tạo mô hình cuối,
    # hữu ích khi chạy trên máy chỉ có CPU hoặc bộ nhớ hạn chế.
    del (
        model,
        train_x,
        train_known,
        train_y,
        validation_x,
        validation_known,
        validation_y,
        validation_prediction_scaled,
        test_x,
        test_known,
        test_y,
        test_prediction_scaled,
    )
    tf.keras.backend.clear_session()

    # Khi đã hoàn tất đánh giá, fit scaler mới trên toàn bộ dữ liệu hợp lệ
    # đến 30/11/2026 để mô hình dự báo tháng 12 tận dụng toàn bộ lịch sử.
    final_scaler = StandardScaler().fit(
        dataset.features.to_numpy(dtype=np.float64)
    )
    final_scaled = final_scaler.transform(
        dataset.features.to_numpy(dtype=np.float64)
    ).astype(np.float32)
    final_x, final_known, final_y, _ = make_sequence_windows(
        final_scaled,
        dataset.target_indices,
        known_future_indices,
        lookback,
        horizon,
        0,
        len(final_scaled),
        train_stride,
    )

    # Fit một mô hình mới trên toàn bộ lịch sử, dùng số epoch đã chọn từ
    # validation; validation/test không bị dùng trong bước chọn cấu hình.
    tf.keras.utils.set_random_seed(SEED)
    final_model = _make_model(
        lookback,
        len(dataset.feature_names),
        horizon,
        len(known_future_indices),
        len(dataset.target_names),
    )
    final_started = time.perf_counter()
    final_model.fit(
        [final_x, final_known],
        final_y,
        epochs=best_epoch,
        batch_size=batch_size,
        shuffle=True,
        verbose=2,
    )
    final_fit_seconds = time.perf_counter() - final_started
    del final_x, final_known, final_y

    # Tạo timestamps và đặc trưng lịch cho tháng 12; thời tiết tương lai
    # không được sử dụng làm đầu vào.
    future_times = baseline._forecast_timestamps(dataset)
    future_known_all = baseline._future_known_scaled(
        dataset, future_times, final_scaler
    )
    future_known = future_known_all[:, known_future_indices][np.newaxis, ...]
    # GRU phát dự báo đồng thời cho toàn chân trời.
    forecast_scaled = _predict(
        final_model,
        final_scaled[-lookback:][np.newaxis, ...],
        future_known,
        batch_size,
    )[0]
    forecast_values = _inverse_targets(
        forecast_scaled,
        final_scaler,
        dataset.target_names,
        dataset.target_indices,
    )
    forecast = pd.DataFrame({"timestamp": future_times})
    for column, target in enumerate(dataset.output_target_names):
        forecast[target] = forecast_values[:, column]
    # Lưu dự báo ở đơn vị gốc, kèm model, scaler và metadata tái lập.
    forecast.to_csv(result_dir / "forecast_december_2026.csv", index=False)

    model_path = model_dir / "model_final.keras"
    final_model.save(model_path)
    scaler_path = model_dir / "scaler_final.joblib"
    joblib.dump(final_scaler, scaler_path, compress=3)
    # Metadata ghi cấu hình, phạm vi dữ liệu, số mẫu, thời gian chạy và
    # phiên bản thư viện dùng để tạo artifact.
    metadata = {
        "frequency": frequency,
        "model": "GRU",
        "architecture": "GRU encoder with direct multi-step dense output",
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
        "gru_units": GRU_UNITS,
        "training_data_start": str(dataset.times.iloc[0].date()),
        "training_data_end": str(dataset.times.iloc[-1]),
        "forecast_start": str(future_times[0]),
        "forecast_end": str(future_times[-1]),
        "timezone": "local ERA5 time (UTC+07:00)",
        "evaluation_scaler_fit": "train split",
        "final_scaler_fit": "full history through 2026-11-30",
        "evaluation_fit_seconds": evaluation_fit_seconds,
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


def load_results(frequency: str) -> dict[str, Any]:
    """Đọc artifact GRU và xác thực forecast bao phủ trọn tháng 12/2026."""
    # Chặn tần suất sai trước khi ghép đường dẫn artifact.
    if frequency not in baseline.SPECS:
        raise ValueError(f"frequency must be one of {tuple(baseline.SPECS)}")
    model_dir = MODEL_DIR / frequency
    result_dir = RESULT_DIR / frequency
    metadata_path = model_dir / "metadata.json"
    model_path = model_dir / "model_final.keras"
    scaler_path = model_dir / "scaler_final.joblib"
    forecast_path = result_dir / "forecast_december_2026.csv"
    # Báo lỗi rõ ràng nếu thiếu bất kỳ file nào cần thiết.
    for path in (metadata_path, model_path, scaler_path, forecast_path):
        if not path.is_file():
            raise FileNotFoundError(f"GRU artifact not found: {path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    forecast = pd.read_csv(forecast_path, parse_dates=["timestamp"])
    # Tạo lịch timestamp chuẩn theo spec để kiểm tra đầu/cuối, bước thời gian
    # và số bản ghi, thay vì chỉ dựa vào số dòng.
    expected_times = pd.date_range(
        "2026-12-01",
        periods=baseline.SPECS[frequency]["horizon"],
        freq=baseline.SPECS[frequency]["frequency"],
    )
    # Kiểm tra tính nhất quán giữa metadata, forecast và cấu hình hiện tại.
    if metadata.get("frequency") != frequency:
        raise ValueError(f"saved metadata frequency does not match {frequency}")
    if metadata.get("forecast_horizon") != len(expected_times):
        raise ValueError("saved metadata forecast horizon is incorrect")
    if not pd.DatetimeIndex(forecast["timestamp"]).equals(expected_times):
        raise ValueError(
            "saved GRU forecast timestamps are not the full December 2026 range"
        )
    expected_columns = {"timestamp", *metadata["target_columns"]}
    if set(forecast.columns) != expected_columns:
        raise ValueError("saved GRU forecast target columns do not match metadata")
    # Không trả kết quả hỏng nếu CSV có NaN hoặc vô cực.
    if not np.isfinite(
        forecast.drop(columns="timestamp").to_numpy(dtype=np.float64)
    ).all():
        raise ValueError("saved GRU forecast contains non-finite target values")
    return {
        "frequency": frequency,
        "metadata": metadata,
        "forecast": forecast,
        "model_path": model_path,
        "result_dir": result_dir,
    }


def main() -> None:
    # CLI cho phép chạy daily, hourly hoặc cả hai, tùy chỉnh số epoch,
    # batch size và yêu cầu ghi đè artifact cũ.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frequency", choices=(*baseline.SPECS, "all"), default="all")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    frequencies = (
        tuple(baseline.SPECS) if args.frequency == "all" else (args.frequency,)
    )
    # Chạy tuần tự để tránh cùng lúc chiếm nhiều bộ nhớ TensorFlow.
    for frequency in frequencies:
        result = run_experiment(
            frequency,
            epochs=args.epochs,
            batch_size=args.batch_size,
            overwrite=args.overwrite,
        )
        print(
            f"{frequency} GRU complete: forecast saved to "
            f"{result['result_dir'] / 'forecast_december_2026.csv'}",
            flush=True,
        )


if __name__ == "__main__":
    main()