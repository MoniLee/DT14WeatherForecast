# DT14 Weather Forecast

## 1. Giới thiệu tổng quan dự án

DT14 Weather Forecast là dự án phân tích và dự báo thời tiết tại Buôn Ma Thuột,
Việt Nam, sử dụng dữ liệu lịch sử ERA5 từ Open-Meteo. Dự án xử lý dữ liệu theo
hai độ phân giải ngày và giờ, huấn luyện các mô hình dự báo chuỗi thời gian,
đánh giá kết quả và cung cấp dashboard tương tác.

Dữ liệu đầu vào hiện có trong `data/`, còn mô hình, chỉ số đánh giá và dự báo
được lưu trong `models/` và `results/`. Dashboard đọc các file đã lưu; ứng dụng
không tự tải dữ liệu mới hay huấn luyện lại mô hình khi mở trang.

## 2. Những chức năng dự án thực hiện

- Tải dữ liệu lịch sử ERA5 theo giờ và theo ngày từ Open-Meteo.
- Khám phá, làm sạch dữ liệu và tạo đặc trưng thời gian/khí tượng.
- Huấn luyện baseline gồm Linear Regression và Random Forest.
- Huấn luyện các mô hình chuỗi GRU, LSTM và Conv1D.
- Đánh giá trên tập train, validation và test theo thứ tự thời gian.
- Dự báo nhiều biến thời tiết cho toàn bộ tháng 12/2026:
  - 31 bước cho dữ liệu ngày.
  - 744 bước cho dữ liệu giờ.
- So sánh forecast và metrics trên dashboard Streamlit + Plotly.

## 3. Các tính năng nổi bật

- Hỗ trợ cả dữ liệu daily và hourly.
- Mô hình hóa nhiều biến mục tiêu cùng lúc; có đặc trưng lịch đã biết trước
  như tháng, ngày trong năm và giờ trong ngày.
- Chia tập theo thời gian để hạn chế rò rỉ dữ liệu: train 2000–2018,
  validation 2019–2022, test 2023–30/11/2026.
- Chuẩn hóa dữ liệu, chuyển ngược kết quả về đơn vị thời tiết và áp dụng một
  số giới hạn vật lý cho biến dự báo.
- Lưu forecast, metrics, lịch sử huấn luyện, metadata và mô hình để có thể
  kiểm tra lại mà không cần huấn luyện mỗi lần.
- Dashboard cho phép chọn độ phân giải, biến thời tiết và các mô hình có
  artifact phù hợp; hiển thị MAE, RMSE, R², dự báo ngắn hạn và toàn horizon.
- Thời gian trên dashboard được hiển thị theo múi giờ Việt Nam (UTC+7).

## 4. Quy trình hoạt động của hệ thống

1. **Thu thập:** `data/xuatDuLieuThoiTiet.py` gọi Open-Meteo Archive API cho
   tọa độ Buôn Ma Thuột, lấy dữ liệu ERA5 và xuất CSV theo giờ/ngày.
2. **Tiền xử lý:** các notebook EDA và `src/baseline_models.py` kiểm tra chuỗi
   thời gian, chọn cột, chuẩn hóa và tạo đặc trưng mùa vụ/chu kỳ.
3. **Huấn luyện:** các module trong `src/` tạo cửa sổ lịch sử, huấn luyện mô
   hình trên train và sử dụng validation để chọn cấu hình hoặc epoch.
4. **Đánh giá:** mô hình được đánh giá trên test bằng MAE, RMSE và R²; kết quả
   được ghi ra CSV.
5. **Tạo forecast:** mô hình cuối được fit lại bằng lịch sử hợp lệ đến
   30/11/2026, sau đó xuất dự báo từ 01/12 đến 31/12/2026.
6. **Hiển thị:** `app.py` đọc dữ liệu và artifact đã lưu trong `data/`,
   `results/`; Streamlit tạo giao diện và Plotly vẽ biểu đồ.

> **Lưu ý về dữ liệu:** script tải dữ liệu hiện cấu hình lấy dữ liệu đến
> 11/12/2026. Pipeline huấn luyện chủ động loại bỏ các bản ghi sau
> 30/11/2026 để giữ nguyên thời điểm dự báo và tránh dùng dữ liệu trong tháng
> cần dự báo.

## 5. Cấu trúc thư mục và file

```text
DT14WeatherForecast/
├── app.py                         # Dashboard Streamlit + Plotly
├── requirements.txt               # Các thư viện Python của dự án
├── data/
│   ├── xuatDuLieuThoiTiet.py      # Tải ERA5 từ Open-Meteo và xuất CSV
│   ├── DT14_ERA5_Daily.csv        # Dữ liệu ERA5 theo ngày
│   └── DT14_ERA5_Hourly.csv       # Dữ liệu ERA5 theo giờ
├── src/
│   ├── baseline_models.py         # Tiền xử lý, baseline và đánh giá
│   ├── sequence_model_common.py   # Quy trình dùng chung cho mô hình chuỗi
│   ├── gru_models.py
│   ├── lstm_models.py
│   └── conv1d_models.py
├── notebooks/                     # EDA, huấn luyện, so sánh và kiểm tra
├── models/                        # Mô hình đã huấn luyện, scaler, metadata
└── results/                       # Metrics, dự đoán, lịch sử và forecast CSV
```

Trong `models/<model>/<daily|hourly>/`, baseline thường lưu
`model_final.joblib`; GRU/LSTM/Conv1D lưu `model_final.keras` và
`scaler_final.joblib`. Mỗi thư mục mô hình cũng có `metadata.json`.

Trong `results/<model>/<daily|hourly>/`, các file thường gặp gồm
`test_metrics.csv`, `validation_metrics.csv`, `test_predictions.csv` và
`forecast_december_2026.csv`. Baseline còn có kết quả grid search và feature
importance; mô hình deep learning có `training_history.csv`.

## 6. Hướng dẫn cài đặt môi trường trên Windows

### Phương án khuyến nghị: WSL2 cho toàn bộ dự án

TensorFlow có thể không cài được bằng pip trên Windows native tùy phiên bản.
Để chạy đầy đủ phần huấn luyện GRU/LSTM/Conv1D, nên dùng WSL2 (Ubuntu).

Mở **PowerShell với quyền Administrator** để cài WSL2 nếu máy chưa có:

```powershell
wsl --install -d Ubuntu
```

Khởi động lại máy nếu Windows yêu cầu, mở Ubuntu từ Start Menu, rồi chuyển
đến thư mục dự án. Nếu dự án nằm trên ổ C:, đường dẫn WSL thường có dạng:

```bash
cd /mnt/c/Users/<ten-nguoi-dung>/Downloads/DT14WeatherForecast
```

Tạo môi trường ảo và cài dependencies:

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Nếu `python3 -m venv` báo thiếu `venv`, cài gói `python3-venv` bằng trình
quản lý gói của Ubuntu rồi tạo lại môi trường. Mỗi lần mở terminal mới, kích
hoạt lại môi trường bằng `source .venv/bin/activate`.

### Chỉ chạy dashboard bằng Python native trên Windows

Nếu chỉ cần xem các kết quả đã có, dashboard không nạp TensorFlow. Có thể cài
các gói trực tiếp cần cho ứng dụng trong PowerShell:

```powershell
cd C:\duong-dan\toi\DT14WeatherForecast
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install streamlit pandas plotly tzdata
```

Nếu PowerShell chặn kích hoạt môi trường ảo, có thể mở một terminal PowerShell
mới với chính sách phù hợp cho tài khoản hiện tại hoặc chạy Streamlit bằng
đường dẫn `.\.venv\Scripts\python.exe -m streamlit` mà không cần activate.

## 7. Tạo dữ liệu chuỗi thời gian

Nếu muốn tải lại dữ liệu, cần có kết nối Internet và chạy script từ thư mục
`data`, vì các file CSV được ghi vào thư mục làm việc hiện tại.

Trong WSL2:

```bash
cd data
python xuatDuLieuThoiTiet.py
cd ..
```

Trong PowerShell:

```powershell
Set-Location .\data
python .\xuatDuLieuThoiTiet.py
Set-Location ..
```

Script gọi Open-Meteo Archive API, dùng cache và cơ chế retry, rồi tạo
`DT14_ERA5_Daily.csv` và `DT14_ERA5_Hourly.csv`. Chạy script sẽ ghi lại các
file cùng tên trong `data/`. Nếu chỉ chạy thử nghiệm bằng dữ liệu có sẵn thì
có thể bỏ qua bước này.

## 8. Hướng dẫn chạy các mô hình và huấn luyện

Các lệnh sau chạy từ thư mục gốc dự án, trong môi trường đã cài đủ thư viện.
Tham số `--frequency` nhận `daily`, `hourly` hoặc `all`.

### Baseline

```bash
python -m src.baseline_models --frequency all
```

Baseline so sánh Linear Regression và Random Forest; cấu hình Random Forest
được chọn bằng validation. Mô hình cuối và các file kết quả được lưu trong
`models/baseline/` và `results/baseline/`.

### GRU, LSTM và Conv1D

```bash
python -m src.gru_models --frequency all --epochs 30 --batch-size 32
python -m src.lstm_models --frequency all --epochs 30 --batch-size 32
python -m src.conv1d_models --frequency all --epochs 30 --batch-size 32
```

Để chạy một độ phân giải, thay `all` bằng `daily` hoặc `hourly`. Các lệnh
chọn epoch tốt nhất dựa trên validation, lưu mô hình cuối, scaler, metadata,
metrics và forecast. Số epoch và batch size có thể điều chỉnh.

> Các thư mục hiện đã chứa artifact. Lệnh huấn luyện có thể dừng nếu kết quả
> cho tần suất đó đã tồn tại. Chỉ thêm `--overwrite` khi thực sự muốn chạy lại
> và thay thế artifact tương ứng, ví dụ:
>
> ```bash
> python -m src.baseline_models --frequency daily --overwrite
> ```

### Chạy notebook

```bash
jupyter lab
```

Mở các notebook trong `notebooks/` theo thứ tự công việc: EDA/tiền xử lý,
baseline, GRU/LSTM/Conv1D, rồi so sánh mô hình. Đặt kernel Jupyter là Python
trong môi trường ảo vừa tạo.

## 9. Đánh giá mô hình

Các tập dữ liệu được chia theo thời gian, không xáo trộn ngẫu nhiên:

| Tập | Khoảng thời gian |
|---|---|
| Train | 01/01/2000–31/12/2018 |
| Validation | 01/01/2019–31/12/2022 |
| Test | 01/01/2023–30/11/2026 |

Các chỉ số được ghi trong `test_metrics.csv` và `validation_metrics.csv`:

- **MAE:** sai số tuyệt đối trung bình; càng thấp càng tốt.
- **RMSE:** căn bậc hai sai số bình phương trung bình; càng thấp càng tốt và
  nhạy hơn với sai số lớn.
- **R²:** mức độ giải thích biến thiên của dữ liệu; càng gần 1 thường càng tốt.

So sánh chi tiết theo mô hình và biến thời tiết được lưu trong các CSV thuộc
`results/`; notebook `04_sosanh_models.ipynb` dùng để tổng hợp và trực quan hóa
so sánh.

## 10. Kết quả dự báo và biểu đồ trực quan

Các mô hình hiện có file forecast cho cả daily và hourly:

- Daily: 31 dòng, từ 01/12/2026 đến 31/12/2026.
- Hourly: 744 dòng, từ 01/12/2026 00:00 đến 31/12/2026 23:00.
- File: `results/<model>/<daily|hourly>/forecast_december_2026.csv`.

Chạy dashboard từ thư mục gốc:

```bash
python -m streamlit run app.py
```

Mở địa chỉ được Streamlit in ra, mặc định thường là
`http://localhost:8501`. Dashboard cho phép:

- Chọn daily/hourly, biến thời tiết và mô hình có dữ liệu khả dụng.
- Xem forecast gần hạn (7 ngày hoặc 8 giờ đầu tiên) và toàn bộ chuỗi dự báo.
- So sánh MAE, RMSE và R² của biến đang chọn.
- Xem thời điểm dữ liệu nguồn mới nhất trong CSV và thời điểm forecast.

Dashboard tự làm mới phần hiển thị định kỳ; việc này **không** tải dữ liệu ERA5
mới, dự báo lại hoặc huấn luyện lại mô hình.

## 11. Các file mô hình được lưu

| Loại mô hình | Artifact chính |
|---|---|
| Baseline | `model_final.joblib`, gồm mô hình, scaler và cấu hình |
| GRU/LSTM/Conv1D | `model_final.keras`, `scaler_final.joblib` |
| Tất cả mô hình | `metadata.json` mô tả tần suất, đặc trưng, horizon, khoảng dữ liệu và phiên bản thư viện |

Không nên chỉ sao chép riêng file mô hình nếu cần tái tạo dự báo: hãy giữ lại
scaler, metadata và các file kết quả cùng thư mục.

## 12. Kiểm thử và tích hợp liên tục

Trong `notebooks/` có các notebook kiểm tra như
`test_baseline.ipynb`, `test_gru.ipynb` và `test_sequence_models.ipynb`.
Mở và chạy các cell trong môi trường dự án để kiểm tra xử lý cửa sổ chuỗi,
đầu vào/đầu ra mô hình và nạp artifact.

Hiện repository chưa có cấu hình CI tự động hoặc bộ lệnh `pytest` tích hợp.
Vì vậy, kiểm tra notebook và chạy thử dashboard cần được thực hiện thủ công
sau khi thay đổi mã nguồn. Khi mở dashboard, kiểm tra cả daily/hourly, biến
thời tiết và các mô hình đã chọn.

## 13. Chất lượng và tổ chức mã nguồn

- Tách phần giao diện (`app.py`), tải dữ liệu (`data/`), logic huấn luyện
  (`src/`), notebook và artifact thành các thư mục riêng.
- Các module chính có hàm và tham số CLI để có thể chạy lại theo từng mô hình,
  tần suất và cấu hình huấn luyện.
- Metadata lưu thông tin phiên bản thư viện, thời gian train, đặc trưng,
  horizon và khoảng thời gian dữ liệu.
- Pipeline kiểm tra tính liên tục của timestamp, giới hạn thời gian dữ liệu và
  tính hợp lệ của artifact trước khi sử dụng.

## 14. Những hạn chế của dự án

- ERA5 là dữ liệu tái phân tích lịch sử, không phải dự báo thời tiết thời gian
  thực. Chất lượng dự báo phụ thuộc vào dữ liệu đầu vào, mô hình và horizon.
- Forecast có sẵn được tạo cho tháng 12/2026; dashboard không tự tạo dự báo
  mới cho ngày hiện tại.
- Đầu ra chỉ bao phủ khu vực/tọa độ Buôn Ma Thuột được cấu hình trong script
  tải dữ liệu.
- Tái huấn luyện các mô hình deep learning cần TensorFlow và có thể cần nhiều
  thời gian/bộ nhớ; GPU không được cấu hình tự động.
- `requirements.txt` chưa khóa phiên bản từng thư viện; khác biệt phiên bản
  Python hoặc thư viện có thể ảnh hưởng khả năng cài đặt và nạp artifact.

## 15. Hướng phát triển trong tương lai

- Tự động cập nhật dữ liệu, kiểm tra chất lượng và lập lịch huấn luyện.
- Mở rộng địa điểm, khoảng thời gian, biến mục tiêu và horizon dự báo.
- Bổ sung baseline đơn giản như persistence/climatology để có thêm mốc so sánh.
- Chuẩn hóa kiểm thử tự động bằng pytest và thiết lập CI cho lint, test và
  kiểm tra khởi động dashboard.
- Khóa phiên bản dependencies và tạo cấu hình triển khai/đóng gói riêng.
- Bổ sung khoảng tin cậy, phân tích sai số theo mùa và cảnh báo khi dữ liệu
  đầu vào hoặc mô hình có dấu hiệu suy giảm.

## 16. Công nghệ sử dụng

| Công nghệ/thư viện | Mục đích |
|---|---|
| Python | Ngôn ngữ và môi trường chạy |
| Open-Meteo ERA5, `openmeteo-requests` | Truy xuất dữ liệu thời tiết lịch sử |
| `requests`, `requests-cache`, `retry-requests` | Gửi request, cache và thử lại khi lỗi |
| `pandas`, `numpy` | Đọc, biến đổi và xử lý chuỗi dữ liệu |
| `scikit-learn` | Linear Regression, Random Forest, chuẩn hóa và metrics |
| TensorFlow/Keras | Huấn luyện GRU, LSTM và Conv1D |
| `joblib` | Lưu/nạp baseline, scaler và artifact Python |
| `tzdata` | Cơ sở dữ liệu múi giờ IANA cho `zoneinfo`, nhất là trên Windows |
| `matplotlib`, `seaborn` | EDA và biểu đồ trong notebook |
| Plotly, Streamlit | Biểu đồ tương tác và dashboard |
| Jupyter, IPython, `ipykernel` | Phân tích, thử nghiệm và chạy notebook |
