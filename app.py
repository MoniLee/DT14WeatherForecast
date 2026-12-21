from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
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
        "color": "#F4A62A",
    },
    "LSTM": {
        "directory": RESULTS_DIR / "lstm",
        "color": "#4A90E2",
    },
    "GRU": {
        "directory": RESULTS_DIR / "gru",
        "color": "#38A169",
    },
    "Conv1D": {
        "directory": RESULTS_DIR / "conv1d",
        "color": "#805AD5",
    },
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

COLORS = {
    "navy": "#17233C",
    "text": "#4A5568",
    "muted": "#8A94A6",
    "border": "#E8EDF4",
    "soft": "#EEF5FD",
    "blue": "#4A90E2",
}


# Thiết lập khung rộng trước khi tạo bất kỳ phần tử giao diện nào.
st.set_page_config(
    page_title="DT14 Weather Forecast",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS tùy chỉnh giao diện; các màu được lấy từ COLORS để đồng nhất giữa các thẻ
# và biểu đồ. CSS được nhúng để không cần thêm tệp giao diện riêng.
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif;
    }}
    .stApp {{
        background: #C9DDF4;
    }}
    [data-testid="stSidebar"] {{
        background: #87ACD4;
        border-right: 1px solid rgba(255,255,255,.12);
    }}
    [data-testid="stSidebar"] * {{
        color: #FFFFFF;
    }}
    [data-testid="stSidebar"] .stCaption,
    [data-testid="stSidebar"] small {{
        color: #344054;
    }}
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] {{
        color: #FFFFFF !important;
    }}
    [data-testid="stSidebar"] [data-baseweb="radio"] div {{
        color: #FFFFFF !important;
    }}
    [data-testid="stSidebar"] [role="radiogroup"] {{
        background: rgba(255,255,255,.72);
        border: 1px solid rgba(23,35,60,.12);
        border-radius: 10px;
        padding: 3px;
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] {{
        width: 100%;
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label {{
        margin: 0 2px;
        padding: 5px 10px;
        border-radius: 8px;
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {{
        background: #2F70C9;
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) * {{
        color: #FFFFFF !important;
    }}
    [data-testid="stSidebar"] [data-baseweb="select"] * {{
        color: #FFFFFF;
    }}
    [data-testid="stSidebar"] [data-baseweb="select"] div {{
        background: #587DA6;
        border-color: rgba(255,255,255,.32);
        color: #FFFFFF;
    }}
    [data-testid="stSidebar"] [data-testid="stCheckbox"] > label {{
        background: rgba(255,255,255,.72);
        border: 1px solid rgba(23,35,60,.10);
    }}
    [data-testid="stSidebar"] [data-testid="stCheckbox"] p {{
        color: #FFFFFF;
    }}
    [data-testid="stSidebar"] [data-testid="stCheckbox"] > label {{
        background: rgba(255,255,255,.10);
        border: 1px solid rgba(255,255,255,.18);
        border-radius: 10px;
        padding: 7px 9px;
        margin: 2px 0;
    }}
    [data-testid="stSidebar"] [data-testid="stCheckbox"] p {{
        font-size: 13px;
        font-weight: 600;
    }}
    [data-testid="stSidebar"] hr {{
        border-color: rgba(255,255,255,.20);
    }}
    .main-shell {{
        width: 100%;
        max-width: 1180px;
        margin: 14px auto;
        background: #FFFFFF;
        border-radius: 24px;
        padding: 24px;
        box-shadow: 0 16px 44px rgba(64,102,145,.14);
    }}
    .topbar {{
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 16px;
        margin-bottom: 18px;
    }}
    .topbar h1 {{
        margin: 0;
        color: {COLORS["navy"]};
        font-size: 21px;
        letter-spacing: -0.35px;
    }}
    .topbar p {{
        margin: 5px 0 0;
        color: {COLORS["muted"]};
        font-size: 12px;
    }}
    .brand {{
        width: 42px;
        height: 42px;
        border-radius: 13px;
        background: {COLORS["blue"]};
        display: grid;
        place-items: center;
        color: white;
        font-size: 20px;
    }}
    .card {{
        background: #FFFFFF;
        border: 1px solid {COLORS["border"]};
        border-radius: 16px;
        padding: 16px;
        box-shadow: 0 7px 20px rgba(76,112,154,.055);
        height: 100%;
    }}
    .card-title {{
        color: {COLORS["text"]};
        font-size: 13px;
        font-weight: 700;
        margin: 0 0 12px;
    }}
    .metric-grid {{
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 8px;
    }}
    .metric-box {{
        min-width: 0;
        background: {COLORS["soft"]};
        border-radius: 12px;
        padding: 12px 8px;
        text-align: center;
    }}
    .metric-value {{
        color: {COLORS["navy"]};
        font-size: clamp(17px, 1.5vw, 22px);
        font-weight: 700;
        line-height: 1.2;
        overflow-wrap: anywhere;
    }}
    .metric-label {{
        color: {COLORS["muted"]};
        font-size: 11px;
        margin-top: 4px;
    }}
    .weather-card {{
        min-height: 280px;
        border-radius: 18px;
        background: linear-gradient(145deg, #91B9E2, #69A0D6);
        padding: 20px;
        color: #FFFFFF;
        box-sizing: border-box;
    }}
    .weather-card .value {{
        margin-top: 58px;
        font-size: clamp(42px, 5vw, 60px);
        line-height: 1;
        font-weight: 700;
        letter-spacing: -2px;
    }}
    .weather-card .label {{
        margin-top: 8px;
        font-size: 14px;
        color: #EFF6FF;
    }}
    .weather-card .subline {{
        margin-top: 44px;
        font-size: 12px;
        color: #EFF6FF;
    }}
    @media (max-width: 900px) {{
        .main-shell {{
            padding: 16px;
            border-radius: 18px;
        }}
        .topbar {{
            align-items: center;
        }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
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
        return "°C", "Temperature"
    if "humidity" in target:
        return "%", "Humidity"
    if "pressure" in target:
        return "hPa", "Pressure"
    if "cloud" in target:
        return "%", "Cloud cover"
    if "wind" in target:
        return "km/h", "Wind"
    if "rain" in target:
        return "mm", "Rainfall"
    if "radiation" in target:
        return "W/m²", "Solar radiation"
    if "precipitation" in target:
        return "hours", "Precipitation hours"
    return "", target.replace("_", " ").title()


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


# Sidebar điều khiển tần suất, tập mô hình so sánh và biến thời tiết cần xem.
# Checkbox mặc định chọn Baseline/LSTM; mô hình chưa có artifact sẽ bị loại khỏi
# danh sách và được báo ngay bên cạnh tên mô hình.
with st.sidebar:
    st.markdown(
        """
        <div style="display:flex;align-items:center;gap:10px;margin:2px 0 20px;">
            <div style="width:40px;height:40px;border-radius:12px;background:#2F70C9;
                        display:grid;place-items:center;font-size:19px;">DT</div>
            <div>
                <div style="font-size:15px;font-weight:700;">DT14 Weather</div>
                <div style="font-size:11px;opacity:.78;">Forecast Dashboard</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**TIME RESOLUTION**")
    frequency_label = st.radio(
        "Time resolution",
        options=["Daily", "Hourly"],
        index=0,
        horizontal=True,
        key="time_resolution",
        label_visibility="collapsed",
    )
    frequency = str(frequency_label).lower() if frequency_label else "daily"

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("**MODEL COMPARISON**")
    selected_models = []
    for model_name in ("Baseline", "LSTM", "GRU", "Conv1D"):
        model_key = f"model_v2_{model_name}"
        if model_key not in st.session_state:
            st.session_state[model_key] = model_name in ("Baseline", "LSTM")
        checked = st.checkbox(
            model_name,
            value=st.session_state[model_key],
            key=model_key,
        )
        if checked:
            if model_is_available(model_name, frequency):
                selected_models.append(model_name)
            else:
                st.caption(f"{model_name}: unavailable")

    if not selected_models:
        st.warning("Select at least one available model.")

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("**WEATHER VARIABLE**")
    target_options = DAILY_TARGETS if frequency == "daily" else HOURLY_TARGETS
    target = st.selectbox(
        "Weather variable",
        target_options,
        label_visibility="collapsed",
    )


@st.fragment(run_every=timedelta(seconds=30))
def render_dashboard(frequency: str, target: str, selected_models: list[str]) -> None:
    """Vẽ thẻ thời tiết, dự báo ngắn hạn, metrics và toàn bộ forecast."""
    now = datetime.now(VIETNAM_TZ)
    current_text = format_vietnam(now)

    # Bỏ mô hình thiếu file forecast hoặc không dự báo biến đang chọn, tránh lỗi
    # khi tạo biểu đồ với các artifact chưa hoàn thiện.
    forecast_frames = {}
    unavailable = []
    for model_name in selected_models:
        frame = load_forecast(model_name, frequency)
        if frame.empty or target not in frame.columns:
            unavailable.append(model_name)
            continue
        forecast_frames[model_name] = frame

    # Ưu tiên trục timestamp lấy từ forecast đã lưu để các mô hình được căn chỉnh.
    # Chỉ dựng trục theo thời gian hiện tại khi không có forecast nào khả dụng.
    first_available = next(iter(forecast_frames.values()), pd.DataFrame())
    if first_available.empty:
        horizon = 31 if frequency == "daily" else 744
        timestamps = build_shared_timestamps(now, frequency, horizon)
    else:
        horizon = len(first_available)
        timestamps = pd.DatetimeIndex(
            pd.to_datetime(first_available["timestamp"], errors="coerce")
        )

    if frequency == "hourly":
        card_timestamp = now.replace(minute=0, second=0, microsecond=0)
    else:
        card_timestamp = now.replace(hour=0, minute=0, second=0, microsecond=0)
    next_timestamps = timestamps[timestamps > card_timestamp]
    next_forecast_text = (
        format_vietnam(next_timestamps[0].to_pydatetime())
        if len(next_timestamps)
        else "N/A"
    )

    # Quan trắc mới nhất ở đây là dòng cuối trong CSV ERA5 cục bộ.
    latest_weather, _ = load_latest_weather(frequency)
    latest_row = latest_weather.iloc[-1]
    latest_timestamp = latest_row["timestamp_local"]

    unit, weather_label = target_unit(target)
    current_values = {}
    for model_name, frame in forecast_frames.items():
        matching_values = frame.loc[frame["timestamp"] == card_timestamp, target]
        if not matching_values.empty:
            current_values[model_name] = float(matching_values.iloc[0])

    # Chọn LSTM làm giá trị chính nếu có; nếu không thì dùng Baseline rồi đến
    # mô hình đầu tiên khả dụng. Thẻ này chỉ hiển thị giá trị tại thời điểm hiện
    # tại, không phải phép tính trung bình giữa các mô hình.
    primary_value = current_values.get(
        "LSTM",
        current_values.get(
            "Baseline",
            next(iter(current_values.values()), float("nan")),
        ),
    )

    st.markdown('<div class="main-shell">', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="topbar">
            <div>
                <h1>Buon Ma Thuot Weather Overview</h1>
                <p>{frequency.title()} forecast • Reference: {current_text} (UTC+7)</p>
            </div>
            <div class="brand" title="UTC+7">&#9728;</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([0.29, 0.71], gap="medium")

    with left:
        # Thẻ tổng quan hiển thị dự báo cho mốc hiện tại và dữ liệu nguồn gần nhất.
        display_value = "N/A" if pd.isna(primary_value) else f"{primary_value:.1f}{unit}"
        st.markdown(
            f"""
            <div class="weather-card">
                <div style="display:flex;justify-content:space-between;font-size:11px;">
                    <span>ERA5 {frequency.title()}</span>
                    <span>UTC+7</span>
                </div>
                <div class="value">{display_value}</div>
                <div class="label">{weather_label}</div>
                <div class="subline">
                    Next forecast: {next_forecast_text}<br>
                    Last source data: {format_vietnam(latest_timestamp.to_pydatetime())}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        with st.container(border=True):
            st.markdown('<p class="card-title">Upcoming Forecast</p>', unsafe_allow_html=True)

            # Hiển thị 7 ngày hoặc 8 giờ sắp tới, không lấy cố định từ đầu tháng.
            upcoming_count = 7 if frequency == "daily" else 8
            upcoming_start = (
                card_timestamp + timedelta(hours=1)
                if frequency == "hourly"
                else card_timestamp
            )
            upcoming_timestamps = timestamps[timestamps >= upcoming_start][
                :upcoming_count
            ]
            upcoming_fig = go.Figure()
            for model_name, frame in forecast_frames.items():
                upcoming_frame = frame[frame["timestamp"].isin(upcoming_timestamps)]
                upcoming_fig.add_trace(
                    go.Scatter(
                        x=upcoming_frame["timestamp"],
                        y=upcoming_frame[target],
                        mode="lines+markers",
                        name=model_name,
                        line={"color": MODEL_CONFIG[model_name]["color"], "width": 3},
                        marker={"size": 7},
                        hovertemplate=f"{model_name}<br>%{{x|%d/%m/%Y %H:%M}}<br>%{{y:.2f}} {unit}<extra></extra>",
                    )
                )

            upcoming_fig.update_layout(
                height=280,
                margin={"l": 48, "r": 20, "t": 12, "b": 48},
                paper_bgcolor="white",
                plot_bgcolor="white",
                font={"family": "Inter", "color": COLORS["text"]},
                legend={"orientation": "h", "y": 1.02, "x": 1, "xanchor": "right"},
                hovermode="x unified",
                xaxis={
                    "title": "Time (UTC+7)",
                    "gridcolor": "#EDF2F7",
                    "tickformat": "%d/%m %H:%M" if frequency == "hourly" else "%d/%m",
                },
                yaxis={
                    "title": unit,
                    "gridcolor": "#EDF2F7",
                    "zeroline": False,
                },
            )
            st.plotly_chart(upcoming_fig, use_container_width=True)

    st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)

    if forecast_frames:
        metric_columns = st.columns(len(forecast_frames), gap="medium")
    else:
        metric_columns = []

    for column, (model_name, _) in zip(metric_columns, forecast_frames.items()):
        # MAE/RMSE càng thấp càng tốt; R² càng gần 1 càng tốt. Nếu artifact
        # chưa có hàng phù hợp thì hiển thị N/A thay vì tự suy đoán giá trị.
        row = get_metric_row(model_name, frequency, target)
        with column:
            with st.container(border=True):
                st.markdown(
                    f'<p class="card-title">{model_name} Model Metrics</p>',
                    unsafe_allow_html=True,
                )
                if row.empty:
                    metric_values = ("N/A", "N/A", "N/A")
                else:
                    metric_values = (
                        f'{float(row.iloc[0]["MAE"]):.2f}',
                        f'{float(row.iloc[0]["RMSE"]):.2f}',
                        f'{float(row.iloc[0]["R2"]):.3f}',
                    )
                st.markdown(
                    f"""
                    <div class="metric-grid">
                        <div class="metric-box"><div class="metric-value">{metric_values[0]}</div><div class="metric-label">MAE</div></div>
                        <div class="metric-box"><div class="metric-value">{metric_values[1]}</div><div class="metric-label">RMSE</div></div>
                        <div class="metric-box"><div class="metric-value">{metric_values[2]}</div><div class="metric-label">R²</div></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    if unavailable:
        st.info("Unavailable models: " + ", ".join(unavailable))

    st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            '<p class="card-title">Full Multi-step Forecast • Baseline, LSTM, GRU & Conv1D</p>'
            if len(forecast_frames) == 4
            else '<p class="card-title">Full Multi-step Forecast • Selected Models</p>',
            unsafe_allow_html=True,
        )

        # Biểu đồ cuối dùng toàn bộ horizon đã xuất: 31 mốc daily hoặc 744 mốc
        # hourly; mỗi đường là một mô hình đang được chọn.
        full_fig = go.Figure()
        for model_name, frame in forecast_frames.items():
            full_fig.add_trace(
                go.Scatter(
                    x=timestamps[:len(frame)],
                    y=frame[target],
                    mode="lines",
                    name=model_name,
                    line={"color": MODEL_CONFIG[model_name]["color"], "width": 2},
                    hovertemplate=f"{model_name}<br>%{{x|%d/%m/%Y %H:%M}}<br>%{{y:.2f}} {unit}<extra></extra>",
                )
            )

        full_fig.update_layout(
            height=310,
            margin={"l": 48, "r": 20, "t": 12, "b": 48},
            paper_bgcolor="white",
            plot_bgcolor="white",
            font={"family": "Inter", "color": COLORS["text"]},
            legend={"orientation": "h", "y": 1.02, "x": 1, "xanchor": "right"},
            hovermode="x unified",
            xaxis={
                "title": "Time (UTC+7)",
                "gridcolor": "#EDF2F7",
                "tickformat": "%d/%m %H:%M" if frequency == "hourly" else "%d/%m",
            },
            yaxis={
                "title": unit,
                "gridcolor": "#EDF2F7",
                "zeroline": False,
            },
        )
        st.plotly_chart(full_fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


render_dashboard(frequency, target, selected_models)
