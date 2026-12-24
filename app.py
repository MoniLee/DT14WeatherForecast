from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st


# Dùng đường dẫn tuyệt đối tính từ vị trí app.py để chạy ứng dụng từ thư mục
# nào cũng tìm được dữ liệu và kết quả đã huấn luyện.
ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
VIETNAM_TZ = ZoneInfo("Asia/Ho_Chi_Minh")

# Thư mục, màu sắc và tên mô hình phải khớp với cấu trúc results/<model>/<tần suất>.
MODEL_CONFIG = {
    "Baseline": {
        "directory": RESULTS_DIR / "baseline",
        "color": "#3271D7",
    },
    "LSTM": {
        "directory": RESULTS_DIR / "lstm",
        "color": "#338276",
    },
    "GRU": {
        "directory": RESULTS_DIR / "gru",
        "color": "#F4A62A",
    },
    "Conv1D": {
        "directory": RESULTS_DIR / "conv1d",
        "color": "#805AD5",
    },
}

MODEL_LABELS = {
    "Baseline": "Mô hình cơ sở",
    "LSTM": "LSTM",
    "GRU": "GRU",
    "Conv1D": "Conv1D",
}

# Chỉ các biến có trong artifact forecast tương ứng mới được đưa vào bộ chọn.
DAILY_TARGETS = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "rain_sum",
    "precipitation_hours",
    "wind_speed_10m_max",
]

HOURLY_TARGETS = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "pressure_msl",
    "cloud_cover",
    "wind_speed_10m",
    "shortwave_radiation",
    "rain",
]

TARGET_LABELS = {
    "temperature_2m_mean": "Nhiệt độ trung bình",
    "temperature_2m_max": "Nhiệt độ cao nhất",
    "temperature_2m_min": "Nhiệt độ thấp nhất",
    "rain_sum": "Tổng lượng mưa",
    "precipitation_hours": "Số giờ có mưa",
    "wind_speed_10m_max": "Tốc độ gió tối đa",
    "temperature_2m": "Nhiệt độ",
    "relative_humidity_2m": "Độ ẩm tương đối",
    "dew_point_2m": "Điểm sương",
    "pressure_msl": "Áp suất mực nước biển",
    "cloud_cover": "Mây che phủ",
    "wind_speed_10m": "Tốc độ gió",
    "shortwave_radiation": "Bức xạ mặt trời",
    "rain": "Lượng mưa",
}

# Thiết lập khung rộng trước khi tạo bất kỳ phần tử giao diện nào.
st.set_page_config(
    page_title="DT14 — Dự báo thời tiết",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded",
)

@st.cache_data
def load_forecast(model_name: str, frequency: str) -> pd.DataFrame:
    """Đọc forecast CSV đã lưu và chuẩn hóa timestamp về múi giờ Việt Nam."""
    path = MODEL_CONFIG[model_name]["directory"] / frequency / "forecast_december_2026.csv"
    if not path.is_file():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    timestamp = pd.to_datetime(frame["timestamp"], errors="coerce")
    if timestamp.dt.tz is None:
        timestamp = timestamp.dt.tz_localize(VIETNAM_TZ)
    else:
        timestamp = timestamp.dt.tz_convert(VIETNAM_TZ)
    frame["timestamp"] = timestamp
    return frame


@st.cache_data
def load_metrics(model_name: str, frequency: str) -> pd.DataFrame:
    """Đọc các chỉ số trên tập test của mô hình và tần suất được chọn."""
    path = MODEL_CONFIG[model_name]["directory"] / frequency / "test_metrics.csv"
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def model_is_available(model_name: str, frequency: str) -> bool:
    """Chỉ cho phép so sánh mô hình khi có cả forecast lẫn metrics."""
    forecast = load_forecast(model_name, frequency)
    metrics = load_metrics(model_name, frequency)
    return not forecast.empty and not metrics.empty


@st.cache_data
def load_latest_weather(frequency: str) -> tuple[pd.DataFrame, str]:
    """Nạp CSV ERA5 gốc để hiển thị thời điểm quan trắc cuối cùng đã lưu.

    Đây là dữ liệu cục bộ được tải trước bằng script Open-Meteo, không phải
    yêu cầu API mới tại mỗi lần dashboard tự làm mới.
    """
    if frequency == "daily":
        name = "DT14_ERA5_Daily.csv"
        time_column = "date"
    else:
        name = "DT14_ERA5_Hourly.csv"
        time_column = "time"

    frame = pd.read_csv(ROOT / "data" / name)
    frame[time_column] = pd.to_datetime(frame[time_column], errors="coerce", utc=True)
    frame["timestamp_local"] = frame[time_column].dt.tz_convert(VIETNAM_TZ)
    return frame, time_column


def format_vietnam(timestamp: datetime) -> str:
    """Định dạng thời điểm theo UTC+7; timestamp không có múi giờ được hiểu là giờ Việt Nam."""
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=VIETNAM_TZ)
    return timestamp.astimezone(VIETNAM_TZ).strftime("%d/%m/%Y %H:%M")


def build_shared_timestamps(now: datetime, frequency: str, horizon: int) -> pd.DatetimeIndex:
    """Tạo trục thời gian dự phòng nếu chưa có mô hình nào cung cấp forecast."""
    if frequency == "daily":
        start = (now.astimezone(VIETNAM_TZ).replace(hour=0, minute=0, second=0, microsecond=0)
                 + timedelta(days=1))
        return pd.date_range(start=start, periods=horizon, freq="D")

    start = (now.astimezone(VIETNAM_TZ).replace(minute=0, second=0, microsecond=0)
             + timedelta(hours=1))
    return pd.date_range(start=start, periods=horizon, freq="h")


def target_unit(target: str) -> tuple[str, str]:
    """Ánh xạ tên cột dữ liệu sang đơn vị và nhãn dễ đọc trên giao diện."""
    if "temperature" in target or "dew_point" in target:
        return "°C", TARGET_LABELS[target]
    if "humidity" in target:
        return "%", TARGET_LABELS[target]
    if "pressure" in target:
        return "hPa", TARGET_LABELS[target]
    if "cloud" in target:
        return "%", TARGET_LABELS[target]
    if "wind" in target:
        return "km/h", TARGET_LABELS[target]
    if "rain" in target:
        return "mm", TARGET_LABELS[target]
    if "radiation" in target:
        return "W/m²", TARGET_LABELS[target]
    if "precipitation" in target:
        return "giờ", TARGET_LABELS[target]
    return "", TARGET_LABELS.get(target, target.replace("_", " "))


def get_metric_row(model_name: str, frequency: str, target: str) -> pd.DataFrame:
    """Lọc đúng hàng metric tập test theo mô hình và biến thời tiết.

    Baseline hiển thị Random Forest để thống nhất với forecast baseline được
    lưu; các mô hình chuỗi dùng hàng có tên khớp với tên mô hình.
    """
    metrics = load_metrics(model_name, frequency)
    if metrics.empty:
        return pd.DataFrame()

    selected = metrics[
        (metrics["split"].astype(str).str.lower() == "test")
        & (metrics["target"].astype(str) == target)
    ]
    if model_name == "Baseline":
        selected = selected[selected["model"].astype(str) == "Random Forest"]
    elif "model" in selected:
        selected = selected[selected["model"].astype(str).str.lower() == model_name.lower()]
    return selected


def build_chart_data(
    forecast_frames: dict[str, pd.DataFrame],
    target: str,
    timestamps: pd.DatetimeIndex,
    frequency: str,
) -> pd.DataFrame:
    """Căn chỉnh dự báo của các mô hình theo trục thời gian địa phương."""
    time_format = "%d/%m" if frequency == "daily" else "%d/%m %H:%M"
    chart_data: dict[str, object] = {
        "Thời gian": [timestamp.strftime(time_format) for timestamp in timestamps]
    }

    for model_name, frame in forecast_frames.items():
        indexed = (
            frame.assign(timestamp=pd.to_datetime(frame["timestamp"], errors="coerce"))
            .dropna(subset=["timestamp"])
            .drop_duplicates("timestamp", keep="last")
            .set_index("timestamp")[target]
        )
        chart_data[MODEL_LABELS[model_name]] = indexed.reindex(timestamps).to_numpy()

    return pd.DataFrame(chart_data)


def build_line_chart_option(
    chart_data: pd.DataFrame,
    model_names: list[str],
    unit: str,
    *,
    show_symbols: bool,
) -> dict[str, object]:
    """Create a themed ECharts line chart from the aligned forecast data."""
    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "line"}},
        "legend": {"top": 0, "type": "scroll"},
        "dataset": {"source": chart_data},
        "grid": {"left": 56, "right": 22, "top": 38, "bottom": 58},
        "xAxis": {
            "type": "category",
            "name": "Thời gian (UTC+7)",
            "nameLocation": "middle",
            "nameGap": 34,
            "axisLabel": {"hideOverlap": True},
            "boundaryGap": False,
        },
        "yAxis": {
            "type": "value",
            "name": unit,
            "scale": True,
            "splitLine": {"lineStyle": {"color": "#E8EDF4"}},
        },
        "series": [
            {
                "type": "line",
                "name": MODEL_LABELS[model_name],
                "encode": {"x": "Thời gian", "y": MODEL_LABELS[model_name]},
                "showSymbol": show_symbols,
                "symbol": "circle",
                "symbolSize": 6,
                "lineStyle": {
                    "width": 2,
                    "color": MODEL_CONFIG[model_name]["color"],
                },
                "itemStyle": {"color": MODEL_CONFIG[model_name]["color"]},
            }
            for model_name in model_names
        ],
    }


# Sidebar điều khiển tần suất, tập mô hình so sánh và biến thời tiết cần xem.
# Checkbox mặc định chọn Baseline/LSTM; mô hình thiếu artifact sẽ được báo rõ.
with st.sidebar:
    st.markdown("## DT14")
    st.caption("Dự báo thời tiết")
    st.space("small")

    frequency_label = st.segmented_control(
        "Tần suất dự báo",
        options=["Hằng ngày", "Theo giờ"],
        default="Hằng ngày",
        required=True,
        key="time_resolution",
        width="stretch",
    )
    frequency = "daily" if frequency_label == "Hằng ngày" else "hourly"

    st.markdown("#### So sánh mô hình")
    selected_models = []
    for model_name in ("Baseline", "LSTM", "GRU", "Conv1D"):
        model_key = f"model_v2_{model_name}"
        checked = st.checkbox(
            MODEL_LABELS[model_name],
            value=model_name in ("Baseline", "LSTM"),
            key=model_key,
        )
        if checked:
            if model_is_available(model_name, frequency):
                selected_models.append(model_name)
            else:
                st.caption(
                    f"{MODEL_LABELS[model_name]} chưa có dữ liệu cho chế độ này."
                )

    if not selected_models:
        st.warning("Hãy chọn ít nhất một mô hình có dữ liệu.")

    target_options = DAILY_TARGETS if frequency == "daily" else HOURLY_TARGETS
    if st.session_state.get("weather_variable") not in target_options:
        st.session_state["weather_variable"] = target_options[0]
    target = st.selectbox(
        "Yếu tố thời tiết",
        target_options,
        key="weather_variable",
        format_func=lambda target_name: TARGET_LABELS[target_name],
    )

    st.space("large")
    st.caption("Buôn Ma Thuột · Việt Nam · UTC+7")
    st.caption(f"Nguồn dữ liệu: ERA5 {frequency_label.lower()}")


@st.fragment(run_every=timedelta(seconds=30))
def render_dashboard(frequency: str, target: str, selected_models: list[str]) -> None:
    """Render the current summary, model scores, and forecast horizons."""
    now = datetime.now(VIETNAM_TZ)
    current_text = format_vietnam(now)

    forecast_frames = {}
    unavailable = []
    for model_name in selected_models:
        frame = load_forecast(model_name, frequency)
        if frame.empty or target not in frame.columns:
            unavailable.append(model_name)
            continue
        forecast_frames[model_name] = frame

    # Use one model's timestamps as the shared axis; chart data is reindexed
    # against it so models with a missing timestamp do not shift out of alignment.
    first_available = next(iter(forecast_frames.values()), pd.DataFrame())
    if first_available.empty:
        horizon = 31 if frequency == "daily" else 744
        timestamps = build_shared_timestamps(now, frequency, horizon)
    else:
        timestamps = pd.DatetimeIndex(
            pd.to_datetime(first_available["timestamp"], errors="coerce")
        ).dropna()

    if frequency == "hourly":
        card_timestamp = now.replace(minute=0, second=0, microsecond=0)
    else:
        card_timestamp = now.replace(hour=0, minute=0, second=0, microsecond=0)
    next_timestamps = timestamps[timestamps > card_timestamp]
    next_forecast_text = (
        next_timestamps[0].strftime("%d/%m %Hh")
        if len(next_timestamps)
        else "Chưa có"
    )

    latest_weather, _ = load_latest_weather(frequency)
    latest_row = latest_weather.iloc[-1]
    latest_timestamp = latest_row["timestamp_local"]
    latest_source_text = (
        latest_timestamp.strftime("%d/%m %Hh")
        if pd.notna(latest_timestamp)
        else "Chưa có"
    )

    unit, weather_label = target_unit(target)
    current_values = {}
    for model_name, frame in forecast_frames.items():
        matching_values = frame.loc[frame["timestamp"] == card_timestamp, target]
        if not matching_values.empty:
            current_values[model_name] = float(matching_values.iloc[0])

    primary_model = next(
        (
            model_name
            for model_name in ("LSTM", "Baseline", *forecast_frames.keys())
            if model_name in current_values
        ),
        None,
    )
    primary_value = (
        current_values[primary_model] if primary_model else float("nan")
    )
    display_value = "Chưa có" if pd.isna(primary_value) else f"{primary_value:.1f}{unit}"

    title_col, source_col, timezone_col = st.columns(
        [6, 1.35, 0.8],
        vertical_alignment="center",
    )
    with title_col:
        st.title("Dự báo thời tiết Buôn Ma Thuột")
        st.caption(
            f"Dự báo {frequency_label.lower()} · Cập nhật: {current_text} (UTC+7)"
        )
    with source_col:
        st.badge(f"ERA5 {frequency_label.lower()}", color="blue")
    with timezone_col:
        st.badge("UTC+7", color="gray")

    with st.container(border=True):
        summary_columns = st.columns([1.2, 1, 1, 1], gap="medium")
        summary_columns[0].metric(
            f"{weather_label} hiện tại",
            display_value,
            help=f"Giá trị hiện tại từ {MODEL_LABELS[primary_model]}."
            if primary_model
            else "Không có giá trị hiện tại từ các mô hình đã chọn.",
        )
        summary_columns[1].metric("Dự báo tiếp theo", next_forecast_text)
        summary_columns[2].metric("Quan trắc gần nhất", latest_source_text)
        summary_columns[3].metric(
            "Mô hình chính",
            MODEL_LABELS[primary_model] if primary_model else "Chưa có",
        )

    upcoming_count = 7 if frequency == "daily" else 8
    upcoming_start = (
        card_timestamp + timedelta(hours=1)
        if frequency == "hourly"
        else card_timestamp
    )
    upcoming_timestamps = timestamps[timestamps >= upcoming_start][:upcoming_count]
    upcoming_caption = (
        f"{weather_label} {unit} · {upcoming_count} "
        f"{'ngày' if frequency == 'daily' else 'giờ'} tới"
    )
    with st.card("Dự báo sắp tới", caption=upcoming_caption):
        if forecast_frames and len(upcoming_timestamps):
            upcoming_data = build_chart_data(
                forecast_frames,
                target,
                upcoming_timestamps,
                frequency,
            )
            st.echarts_chart(
                build_line_chart_option(
                    upcoming_data,
                    list(forecast_frames),
                    unit,
                    show_symbols=True,
                ),
                height=280,
                alt=(
                    f"Dự báo {weather_label.lower()} tại Buôn Ma Thuột trong "
                    f"{upcoming_count} {'ngày' if frequency == 'daily' else 'giờ'} "
                    "theo các mô hình đã chọn"
                ),
            )
        else:
            st.info("Không có dữ liệu dự báo cho chế độ và mô hình đã chọn.")

    st.subheader("Hiệu suất mô hình")
    st.caption("MAE và RMSE càng thấp càng tốt; R² càng gần 1 càng tốt.")
    model_names = list(forecast_frames)
    for start in range(0, len(model_names), 2):
        columns = st.columns(2, gap="medium")
        for column, model_name in zip(columns, model_names[start : start + 2]):
            row = get_metric_row(model_name, frequency, target)
            if row.empty:
                metric_values = ("Chưa có", "Chưa có", "Chưa có")
            else:
                metric_values = (
                    f'{float(row.iloc[0]["MAE"]):.2f}',
                    f'{float(row.iloc[0]["RMSE"]):.2f}',
                    f'{float(row.iloc[0]["R2"]):.3f}',
                )
            card_title = (
                "Hiệu suất mô hình cơ sở"
                if model_name == "Baseline"
                else f"Hiệu suất mô hình {model_name}"
            )
            with column.card(
                card_title,
                caption="Kết quả trên tập kiểm tra",
            ):
                metric_columns = st.columns(3, gap="small")
                metric_columns[0].metric(
                    "MAE",
                    metric_values[0],
                    help="Sai số tuyệt đối trung bình; càng thấp càng tốt.",
                )
                metric_columns[1].metric(
                    "RMSE",
                    metric_values[1],
                    help="Căn bậc hai sai số bình phương trung bình; càng thấp càng tốt.",
                )
                metric_columns[2].metric(
                    "R²",
                    metric_values[2],
                    help="Hệ số xác định; càng gần 1 càng tốt.",
                )

    if unavailable:
        st.info(
            "Mô hình chưa có dữ liệu: "
            + ", ".join(MODEL_LABELS[name] for name in unavailable)
        )

    full_caption = (
        f"{weather_label} {unit} · toàn bộ mốc dự báo "
        f"· {frequency_label.lower()}"
    )
    with st.card("Toàn bộ dự báo", caption=full_caption):
        if forecast_frames and len(timestamps):
            full_data = build_chart_data(
                forecast_frames,
                target,
                timestamps,
                frequency,
            )
            st.echarts_chart(
                build_line_chart_option(
                    full_data,
                    list(forecast_frames),
                    unit,
                    show_symbols=False,
                ),
                height=320,
                alt=(
                    f"Toàn bộ dự báo {weather_label.lower()} tại Buôn Ma Thuột "
                    "theo các mô hình đã chọn"
                ),
            )
        else:
            st.info("Chọn ít nhất một mô hình có dữ liệu để hiển thị dự báo.")


render_dashboard(frequency, target, selected_models)
