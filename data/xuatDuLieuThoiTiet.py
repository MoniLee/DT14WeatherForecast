import openmeteo_requests
import pandas as pd
import requests_cache
from retry_requests import retry

# ==========================================
# 1. SETUP API CLIENT
# ==========================================

cache_session = requests_cache.CachedSession(
    ".cache",
    expire_after=-1
)

retry_session = retry(
    cache_session,
    retries=5,
    backoff_factor=0.2
)

openmeteo = openmeteo_requests.Client(
    session=retry_session
)

# ==========================================
# 2. API CONFIGURATION
# ==========================================

url = "https://archive-api.open-meteo.com/v1/archive"

hourly_variables = [
    "temperature_2m",
    "rain",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "weather_code",
    "pressure_msl",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation"
]

daily_variables = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "rain_sum",
    "precipitation_hours",
    "sunshine_duration",
    "daylight_duration",
    "sunset",
    "sunrise",
    "shortwave_radiation_sum",
    "wind_speed_10m_max",
    "wind_direction_10m_dominant"
]

params = {
    "latitude": 12.6675,
    "longitude": 108.0378,

    "start_date": "2000-01-01",
    "end_date": "2026-12-11",

    "hourly": hourly_variables,
    "daily": daily_variables,

    "models": "era5",
    "timezone": "Asia/Ho_Chi_Minh",

    "temperature_unit": "celsius",
    "wind_speed_unit": "kmh",
    "precipitation_unit": "mm"
}

# ==========================================
# 3. DOWNLOAD DATA
# ==========================================

print("Downloading weather data...")

responses = openmeteo.weather_api(
    url,
    params=params
)

response = responses[0]

print("Coordinates:", response.Latitude(), response.Longitude())
print("Elevation:", response.Elevation())
print("Timezone:", response.Timezone().decode())

# ==========================================
# 4. PROCESS HOURLY DATA
# ==========================================

hourly = response.Hourly()

hourly_data = {}

hourly_data["time"] = pd.date_range(
    start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
    periods=hourly.Variables(0).ValuesAsNumpy().size,
    freq=pd.Timedelta(seconds=hourly.Interval())
).tz_convert("Asia/Ho_Chi_Minh")

for i, variable in enumerate(hourly_variables):
    hourly_data[variable] = (
        hourly.Variables(i).ValuesAsNumpy()
    )

hourly_dataframe = pd.DataFrame(hourly_data)

# ==========================================
# 5. PROCESS DAILY DATA
# ==========================================

daily = response.Daily()

daily_data = {}

daily_data["date"] = pd.date_range(
    start=pd.to_datetime(daily.Time(), unit="s", utc=True),
    periods=daily.Variables(0).ValuesAsNumpy().size,
    freq=pd.Timedelta(seconds=daily.Interval())
).tz_convert("Asia/Ho_Chi_Minh")

for i, variable in enumerate(daily_variables):

    values = daily.Variables(i)

    if variable in ["sunrise", "sunset"]:
        daily_data[variable] = pd.to_datetime(
            values.ValuesInt64AsNumpy(),
            unit="s",
            utc=True
        ).tz_convert("Asia/Ho_Chi_Minh")

    else:
        daily_data[variable] = values.ValuesAsNumpy()

daily_dataframe = pd.DataFrame(daily_data)

# ==========================================
# 6. EXPORT CSV
# ==========================================

hourly_dataframe.to_csv(
    "DT14_ERA5_Hourly.csv",
    index=False,
    encoding="utf-8-sig"
)

daily_dataframe.to_csv(
    "DT14_ERA5_Daily.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 7. DATA VALIDATION
# ==========================================

print("\n========== DOWNLOAD SUCCESS ==========")

print("\nHOURLY DATA")
print("Rows:", len(hourly_dataframe))
print("Columns:", len(hourly_dataframe.columns))
print("Missing values:")
print(hourly_dataframe.isnull().sum())

print("\nDAILY DATA")
print("Rows:", len(daily_dataframe))
print("Columns:", len(daily_dataframe.columns))
print("Missing values:")
print(daily_dataframe.isnull().sum())

print("\nSaved files:")
print("DT14_ERA5_Hourly.csv")
print("DT14_ERA5_Daily.csv")

print("\nHourly preview:")
print(hourly_dataframe.head())

print("\nDaily preview:")
print(daily_dataframe.head())
