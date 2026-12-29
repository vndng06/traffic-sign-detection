# Phát hiện 82 lớp biển báo giao thông Việt Nam trên CPU

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.5-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-%E2%89%A58.4-0052FF)
![OpenVINO](https://img.shields.io/badge/OpenVINO-%E2%89%A52024.4-0068B5?logo=intel&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-%E2%89%A51.68-FF4B4B?logo=streamlit&logoColor=white)

Hệ thống phát hiện 82 lớp biển báo giao thông Việt Nam chạy trực tiếp trên CPU laptop bằng OpenVINO INT8, kèm giao diện Streamlit so sánh hai mô hình song song trên ảnh và video hành trình.

## Tổng quan & tính năng chính

Bài toán phát hiện biển báo giao thông tại Việt Nam trên thiết bị không có GPU thường vấp hai điểm khó: dữ liệu gốc nhiều ảnh trùng cảnh giữa `train/val/test` dễ làm lệch kết quả đánh giá, và biển báo nhỏ/xa (`8–<16 px`) hay biển tốc độ rất dễ bị bỏ sót hoặc tụt mạnh độ chính xác khi lượng tử hóa `INT8`.

Dự án giải quyết trọn vẹn từ dữ liệu đến triển khai CPU:

- **Lọc dữ liệu & kiểm soát rò rỉ:** Khử trùng MD5 và gom cụm pHash chéo tập trên `10.043` ảnh 82 lớp, tắt lật ngang (`fliplr=0.0`) cho 20 lớp nhạy hướng và bổ sung mẫu biển nhỏ có kiểm duyệt cho bộ huấn luyện V2 (`data/processed_v2`).
- **Pipeline 2 tầng cho biển nhỏ (V2):** Kết hợp detector 4 tầng `yolo26n_p2` (`stride = 4`, khởi tạo `P3 Weight Transfer`, nén `OV_INT8_MP` giữ đầu Detect ở `FP32`) với bộ phân loại chọn lọc `yolo26n_cls13` (`OV_FP16`) chỉ kích hoạt trên các dự đoán biển tốc độ.
- **Suy luận thuần CPU đa luồng:** Chạy đồng bộ cho ảnh tĩnh và bất đồng bộ (`Async × 4, Q=1`) vượt `35 FPS` trên luồng video bằng Intel Core Ultra 5 125U.
- **Ứng dụng đối chứng Streamlit:** So sánh trực tiếp hai phiên bản (PyTorch `FP32` hoặc OpenVINO `INT8` / `INT8_MP`) trên ảnh, clip hành trình và video tải lên.

## Công nghệ sử dụng

- **Ngôn ngữ & nền tảng:** Python `3.11`, Windows PowerShell `5.1+`.
- **Huấn luyện & đánh giá:** PyTorch `≥ 2.5`, Ultralytics `≥ 8.4`, Albumentations `≥ 2.0`, OpenCV `≥ 4.9`, `pycocotools ≥ 2.0.7`, `ImageHash ≥ 4.3` (huấn luyện trên RTX 4090).
- **Lượng tử hóa & triển khai CPU:** ONNX `≥ 1.16`, `onnxslim`, ONNX Runtime `≥ 1.19`, OpenVINO `≥ 2024.4`, NNCF `≥ 2.13`, Streamlit `≥ 1.68` (đo trên Intel Core Ultra 5 125U).

## Dữ liệu & trọng số

- **Dữ liệu gốc (V1):** [Traffic-sign-detection-VietNam](https://huggingface.co/datasets/star092304/Traffic-sign-detection-VietNam) — lọc từ `10.157` ảnh còn `10.043` ảnh (`8.036 train`, `994 val`, `1.013 test`, 82 lớp, 400 ảnh hiệu chuẩn INT8 lấy từ `train`).
- **Tập tăng cường (V2 — `data/processed_v2`):** Rà nhãn, loại 148 ảnh ngoài bối cảnh và tăng cường biển nhỏ `8–<16 px` (`8.491` ảnh `train+aug`, `985` ảnh `val`, giữ nguyên `1.013` ảnh `test`). Đánh giá bổ sung trên `724` khung độc lập theo ánh sáng và thời tiết (RoadBuddy, Phenikaa, camera đêm, thao trường).

### Tải trọng số (`ckpt`) & dữ liệu đã xử lý (`data/processed`)

Tải từ [thư mục Google Drive của dự án](https://drive.google.com/drive/folders/1BHBQRR0aKZOALFQM6PHM9ZFTzByALlHJ) và giải nén trực tiếp vào **thư mục gốc dự án**:

| Gói tải về | Nội dung | Dung lượng |
|---|---|---:|
| [`ckpt.zip`](https://drive.google.com/file/d/13whJY-SSSl5zp4OkB3Y_UeBZQvDfR1dH/view?usp=sharing) | Trọng số PyTorch và OpenVINO của V1 (`v1/`), V2 (`v2/`) và `pretrained/yolo26n.pt` | 118,8 MB |
| [`data_processed.zip`](https://drive.google.com/file/d/1YYKQG-IVT4b5DSS0rW0d8rTtV2TDQpxU/view?usp=drivesdk) | 10.043 ảnh đã tiền xử lý V1 (`train/val/test`), `classes.csv`, `data.yaml` và `calib_images.txt` | 1,17 GB |
| [`data_processed_v2.zip`](https://drive.google.com/file/d/1PQJdH-Ia1tB0ozkE641FJxAd7zjgrZD4/view?usp=sharing) | Tập tăng cường biển nhỏ V2 (`data/processed_v2/`: `8.491` ảnh `train+aug`, `985` ảnh `val`, `D.yaml`, `R.yaml`, `SHA256SUMS`) | 1,31 GB |

## Kiến trúc & cấu trúc thư mục

```mermaid
flowchart LR
    A["Khung hình BGR"] --> B["Letterbox 640×640"]
    B --> C["yolo26n_p2 (OV_INT8_MP)"]
    C --> D{"Biển tốc độ?"}
    D -- "Không (~81%)" --> G["Kết quả 82 lớp"]
    D -- "Có (~19%)" --> E["Cắt ROI 128×128"]
    E --> F["yolo26n_cls13 (OV_FP16, RR70_90)"]
    F --> G
```

```text
traffic-sign-detection/
├── configs/       # Cấu hình huấn luyện và danh sách duyệt tăng cường tập D
├── src/           # Tiền xử lý, huấn luyện, lượng tử hóa, benchmark, pipeline CPU & Streamlit
├── tests/         # Unit test và kiểm thử giao diện Streamlit
├── reports/
│   ├── v1/        # Số liệu và biểu đồ V1
│   ├── v2/        # Số liệu và biểu đồ đánh giá V2 (test 1.013 ảnh & 724 khung ngoài phân bố)
│   └── demo/      # Video demo chạy trên Streamlit
├── ckpt/
│   ├── v1/        # Trọng số PyTorch và OpenVINO của V1
│   ├── v2/        # Trọng số PyTorch và OpenVINO của V2
│   └── pretrained/
└── requirements.txt
```

## Kết quả thực nghiệm

Đo độ trễ đồng bộ trung bình trên từng ảnh (`640×640`) bằng OpenVINO trên Intel Core Ultra 5 125U (nguồn AC) sau bước khởi động; điểm số tính trên `1.013` ảnh `test` theo thang `0–100` (`%`).

<details open>
<summary><strong>Version 2</strong></summary>

Các nhánh V2 dùng `OV_INT8_MP` tại `conf = 0,275` kèm `yolo26n_cls13` (`OV_FP16`, `RR70_90`), mốc V1 dùng `OV_INT8` tại `conf = 0,250`. Điểm số tính trên 80 lớp biển báo (`2.091` hộp); tham số V2 gồm detector (`2,4M`) và bộ xác minh (`1,5M`).

| Model | size<br><sup>(pixels)</sup> | mAP<sup>test</sup><sub>50-95</sub> | Recall<sub>8-16</sub> | F1 | CPU latency<br><sup>(ms)</sup> | params<br><sup>(M)</sup> |
|---|---:|---:|---:|---:|---:|---:|
| `yolo26n` *(V1, INT8)* | 640 | 74.2 | 59.3 | 88.1 | **21.84** | **2.4** |
| `yolo26n_base` + `cls13` | 640 | 74.6 | 56.9 | 89.2 | 24.02 | 4.0 |
| `yolo26n_sizew` + `cls13` | 640 | 73.4 | 63.9 | 88.2 | 23.75 | 4.0 |
| **`yolo26n_p2` + `cls13`** | 640 | 74.7 | **69.0** | **89.9** | 36.80 | 4.0 |
| `yolo26n_gated_p2` + `cls13` | 640 | **74.9** | 60.7 | 88.5 | 37.27 | 4.0 |

- **Nhận diện biển nhỏ (`P2`):** Thêm tầng `P2` (`stride = 4`, khởi tạo `P3 Weight Transfer`) kéo Recall biển nhỏ `8–<16 px` lên `69,0%` (`149/216`, tăng `+9,72` điểm so với V1, 95% CI `[+0,55; +17,73]`), thêm `+61 TP` và giảm `11 FP`. Trong khi `yolo26n_sizew` tăng báo nhầm lên `286 FP` còn `yolo26n_gated_p2` lại hụt biển nhỏ (`60,7%`), `yolo26n_p2` giữ được cân bằng tốt nhất giữa Precision và Recall.
- **Tác dụng của `OV_INT8_MP` và `yolo26n_cls13`:** Giữ đầu Detect ở `FP32` giúp mức giảm `mAP@50–95` so với `FP32` chỉ còn `0,40` điểm và cứu lại `+9` biển nhỏ so với bản `INT8` thuần. Bộ xác minh `yolo26n_cls13` (`OV_FP16`) chỉ kích hoạt trên ~18–19% ảnh có dự đoán biển tốc độ, tốn thêm `0,70–0,82 ms/ảnh` nhưng sửa đúng `16–18` ca nhầm chữ số tốc độ và lọc thêm báo nhầm nền.
- **Tốc độ và tập ngoài phân bố:** Tổng dung lượng IR là `7,25 MiB`, chạy đạt `36,05 FPS` (`min 33,79 FPS`) trên 5 luồng video `Async × 4, Q=1`. Trên 724 khung độc lập (7 tập đêm, mưa, đường ướt, trời chói, thao trường), hệ thống vượt V1 về `mAP@50–95` trên cả 7/7 tập.
- **Kết luận:** `yolo26n_p2 + yolo26n_cls13` (`OV_INT8_MP`) là cấu hình duy nhất vượt mốc V1 trên cả độ chính xác biển nhỏ, `F1` và `mAP@50–95`, đồng thời vẫn vượt `30 FPS` trên luồng video CPU.

<p align="center">
  <img src="reports/v2/phase4_test/v2_small_sign_pareto.png" alt="So sánh Recall biển nhỏ, F1 và độ trễ CPU của các hệ thống V2" width="720" />
</p>

<p align="center">
  <img src="reports/v2/phase4_weather_external/v2_weather_external.png" alt="So sánh V1 và V2 trên 7 tập thời tiết và ánh sáng ngoài phân bố" width="720" />
</p>

</details>

<details>
<summary><strong>Version 1</strong></summary>

| Model | size<br><sup>(pixels)</sup> | mAP<sup>test</sup><sub>50-95</sub> | mAP<sup>test</sup><sub>50</sub> | AP<sub>S</sub> | CPU latency<br><sup>(ms)</sup> | params<br><sup>(M)</sup> |
|---|---:|---:|---:|---:|---:|---:|
| `YOLO11n` *(INT8)* | 640 | 66.5 | 89.6 | 46.4 | 48.94 | 2.6 |
| `YOLO11n` *(INT8 mixed)* | 640 | 73.5 | 90.4 | 58.6 | 87.75 | 2.6 |
| `YOLO11s` *(INT8)* | 640 | 64.6 | 88.9 | 43.9 | 57.69 | 9.4 |
| **`YOLO26n`** *(INT8)* | 640 | 73.6 | **91.5** | **61.1** | **39.30** | **2.4** |
| `YOLO26s` *(INT8)* | 640 | **74.6** | 91.2 | **61.1** | 70.02 | 9.5 |

- **Ảnh hưởng của DFL dưới INT8:** `YOLO11n/s` dùng đầu DFL nên giảm `12,13–15,76` điểm `AP_S` khi nén `INT8` toàn phần (`INT8 mixed` khôi phục `AP_S` nhưng làm trễ tăng lên `87,75 ms`). `YOLO26n` bỏ DFL và chạy one-to-one nên chỉ giảm `0,05` điểm `AP_S`.
- **Đối chứng dữ liệu:** Bật lật ngang (`fliplr=0,5`) làm giảm `mAP@50–95` ở mọi cặp thử nghiệm nên dự án giữ `fliplr=0.0` cho 20 lớp nhạy hướng. Khi lọc thêm cụm cảnh nghi trùng (còn 506 ảnh / 65 lớp), `mAP@50` của `YOLO26n INT8` giảm từ `89,4%` xuống `85,3%`.
- **Kết luận:** `YOLO26n` (`OpenVINO INT8`, `3,20 MiB`) đạt điểm cân bằng tốt nhất trên biên Pareto V1 (đạt trung vị `66,23 FPS` trên 4 video dài `Async × 4, Q=1`) và là nền tảng để phát triển V2.

<p align="center">
  <img src="reports/v1/benchmark/pareto_frontier.png" alt="Biên Pareto mAP và độ trễ CPU" width="720" />
</p>

<p align="center">
  <img src="reports/v1/benchmark/quantization_latency_breakdown.png" alt="Phân rã thời gian xử lý và độ chính xác sau lượng tử hóa" width="720" />
</p>

<p align="center">
  <img src="reports/v1/benchmark/dashcam_comparison.png" alt="So sánh độ trễ và thông lượng trên video hành trình" width="720" />
</p>

</details>

## Cài đặt

Yêu cầu **Windows PowerShell 5.1+** và **Python 3.11** (khuyến nghị cài `uv`).

```powershell
# 1. Tạo môi trường ảo
uv venv --python 3.11 .venv

# 2. Cài PyTorch CPU và các thư viện phụ thuộc
uv pip install --python .\.venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt

# 3. Tải và giải nén ckpt.zip + data_processed.zip (và data_processed_v2.zip nếu huấn luyện/kiểm thử V2) vào thư mục gốc dự án
```

## Hướng dẫn sử dụng

```powershell
$py = ".\.venv\Scripts\python.exe"

# 1. Tải & tiền xử lý dữ liệu (nếu tự dựng lại từ đầu)
& $py -B src\download_data.py
& $py -B src\preprocess.py
& $py -B src\verify_processed.py

# 2. Kiểm tra cấu hình & huấn luyện (GPU)
& $py -B src\train.py --config configs\train.yaml --model yolo26n --dry-run

# 3. Xuất OpenVINO, benchmark CPU và kiểm thử
& $py -B src\export_v2_phase4.py
& $py -B src\benchmark_v2_phase4_cpu_video.py
& $py -B src\inference_pipeline.py --self-check
& $py -B -m unittest discover -s tests -v

# 4. Mở giao diện demo Streamlit (http://127.0.0.1:8501)
.\.venv\Scripts\streamlit.exe run src\app_streamlit.py --server.headless true --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false --server.maxUploadSize 512
```

## Nhóm thực hiện & tài liệu tham khảo

- **Nhóm thực hiện:** Vũ Văn Đông, Ngô Bảo Duy Anh, Trần Việt Cường, Vương Nguyễn Anh Đạt.
- **Phạm vi sử dụng:** Dự án phục vụ mục đích học tập và nghiên cứu môn Deep Learning.
- **Tham khảo:**
  - Dữ liệu gốc: [Traffic-sign-detection-VietNam (`star092304`)](https://huggingface.co/datasets/star092304/Traffic-sign-detection-VietNam)
  - Kiến trúc & triển khai: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), [Intel OpenVINO & NNCF](https://docs.openvino.ai/), Quy chuẩn kỹ thuật quốc gia về báo hiệu đường bộ (QCVN 41:2019/BGTVT).

## Giới hạn

- **Ban đêm & chói đèn pha:** Ánh đèn pha phản quang làm lóa mặt biển và mất tương phản ký hiệu. Trên `RoadBuddy Ban đêm` (98 khung) và `Camera đêm V1` (168 khung), hệ thống khoanh đúng mặt biển (`87,2%–91,3%` Precision) nhưng phân loại đúng lớp mới đạt `37,1%` và `21,4%` F1 (`42,9%–58,3%` chuỗi đúng), chưa đọc được lớp với biển nhỏ `8–<16 px` trong điều kiện tối.
- **Mưa & đường ướt:** Nước bám kính lái, bóng phản chiếu mặt đường và nhòe chuyển động làm mờ chi tiết biển. Trên `RoadBuddy Đường ướt` (56 khung), tỷ lệ chuỗi đúng lớp đạt `42,9%` (`15/35`, Recall biển nhỏ `13,8%`); trên `Phenikaa Nhóm mưa` (22 khung), mô hình định vị không báo nhầm nhưng mới phân loại đúng `1/9` hộp (`25,0%` Precision).
- **Trời chói & ngược sáng:** Khi biển đặt trên nền trời gắt, mặt biển bị tối sẫm nên dễ bỏ sót hoặc nhầm ký hiệu; trên `RoadBuddy Trời chói` (77 khung), F1 đúng lớp đạt `26,7%` (`6/19` chuỗi đúng).
- **Biển xa mờ & ngoài danh mục 82 lớp:** Trên camera góc rộng thực tế, các biển không nằm trong 82 lớp huấn luyện (cấm xe đạp, cấm người đi bộ, cầu vượt bộ hành — `148` hộp trong 7 tập kiểm tra ngoài phân bố) dễ bị ép gán sang lớp gần giống, kéo giảm Precision phân loại (`25,0%–67,6%`) dù định vị mặt biển vẫn đạt `87,2%–100%`.
- **Độ trễ hàng đợi ở chế độ video Async:** Với `Async × 4, Q=1`, thông lượng đạt `35–36 FPS` nhưng độ trễ từng khung tính cả thời gian chờ hàng đợi vào khoảng `132 ms` (vượt ngưỡng `33,3 ms`).
