"""Mô hình LSTM đơn giản để dự báo thời tiết nhiều bước."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import tensorflow as tf

if __package__:
    from . import sequence_model_common as common
else:
    import sequence_model_common as common


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "lstm"
RESULT_DIR = ROOT / "results" / "lstm"
LSTM_UNITS = 32


def build_model(
    lookback: int,
    feature_count: int,
    horizon: int,
    known_future_count: int,
    target_count: int,
) -> tf.keras.Model:
    """Tạo LSTM đọc lịch sử rồi dự báo tất cả bước trong một lần.

    - ``history`` chứa lookback mốc thời tiết trong quá khứ.
    - ``known_future`` chứa đặc trưng lịch đã biết trước.
    - LSTM nén lịch sử thành vector trạng thái.
    - Future/calendar được flatten và ghép với trạng thái lịch sử.
    - Dense cuối sinh một vector horizon * target_count rồi reshape thành chuỗi.
    """
    history = tf.keras.Input(
        shape=(lookback, feature_count), name="history"
    )
    known_future = tf.keras.Input(
        shape=(horizon, known_future_count), name="known_future"
    )

    history_summary = tf.keras.layers.LSTM(
        LSTM_UNITS, name="history_encoder"
    )(history)
    future_calendar = tf.keras.layers.Flatten(
        name="flatten_future_calendar"
    )(known_future)
    combined = tf.keras.layers.Concatenate(name="combine_inputs")(
        [history_summary, future_calendar]
    )
    hidden = tf.keras.layers.Dense(32, activation="relu", name="hidden")(
        combined
    )
    flat_forecast = tf.keras.layers.Dense(
        horizon * target_count, name="forecast_flat"
    )(hidden)
    forecast = tf.keras.layers.Reshape(
        (horizon, target_count), name="forecast"
    )(flat_forecast)

    model = tf.keras.Model(
        inputs=[history, known_future],
        outputs=forecast,
        name="dt14_lstm_direct_forecast",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="mae",
        metrics=["mae"],
    )
    return model


def run_experiment(
    frequency: str,
    *,
    epochs: int = 30,
    batch_size: int = 32,
    overwrite: bool = False,
) -> dict[str, Any]:
    # Wrapper truyền kiến trúc LSTM và thư mục lưu riêng cho quy trình dùng chung.
    return common.run_experiment(
        frequency,
        "LSTM",
        build_model,
        MODEL_DIR,
        RESULT_DIR,
        epochs=epochs,
        batch_size=batch_size,
        overwrite=overwrite,
    )


def load_results(frequency: str) -> dict[str, Any]:
    # Kiểm tra/đọc lại metadata, scaler, forecast và hai model artifact đã lưu.
    return common.load_results(frequency, "LSTM", MODEL_DIR, RESULT_DIR)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--frequency", choices=("daily", "hourly", "all"), default="all"
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    frequencies = (
        ("daily", "hourly")
        if args.frequency == "all"
        else (args.frequency,)
    )
    for frequency in frequencies:
        result = run_experiment(
            frequency,
            epochs=args.epochs,
            batch_size=args.batch_size,
            overwrite=args.overwrite,
        )
        print(
            f"{frequency} LSTM complete: forecast saved to "
            f"{result['result_dir'] / 'forecast_december_2026.csv'}",
            flush=True,
        )


if __name__ == "__main__":
    main()