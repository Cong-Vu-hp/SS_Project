# PHẦN MỀM BỘ CHỈNH ÂM THANH BẰNG NGÔN NGỮ PYTHON
Phần mềm ứng dụng kiến thức đã học trong môn Tín hiệu và Hệ thống kết hợp các hàm có sẵn trong thư viện toán học NumpPy, SciPy

## Cài đặt 
Tải [Audiolab.exe](https://github.com/Cong-Vu-hp/SS_Project/releases/download/v1.0.1/AudioLab.exe) phiên bản mới nhất trong mục Releases.

## Ngôn ngữ / Thư viện sử dụng
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![PyQt6](https://img.shields.io/badge/PyQt6-41CD52?style=for-the-badge&logo=qt&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge)
![PyQtGraph](https://img.shields.io/badge/PyQtGraph-3B82F6?style=for-the-badge)
![sounddevice](https://img.shields.io/badge/sounddevice-2E3440?style=for-the-badge)

## Tính năng
* Xử lý được âm thanh trong file ```.wav ``` và trong thời gian thực (Thu âm trực tiếp bằng microphone)  
* 6 chức năng chỉnh âm cơ bản 
  - Tua ngược
  - Tua chậm / nhanh 
  - Bóp méo phi tuyến
  - Lọc tần số
  - Tách kênh Mid / Side (Trung tâm / Hai bên)
  - Chỉnh âm 3 dải (Bass/ Mid / Treble)
* Xuất kết quả ra file ```.wav```

## Giao diện 
### Bảng hiện thỉ (trái)
1. Chọn đầu vào
2. Chọn chức năng
3. Điều chỉnh tham số cho các bộ lọc đơn và hiệu ứng (Gain, Threshold, $f_c$, $Q$, tốc độ).
4. Điều chỉnh tham số cho bộ chỉnh âm 3 dải (Bass / Mid / Treble).
5. Điều khiển và xuất file `.wav`

### Đồ thị (phải)
* Tín hiệu trong miền **thời gian**
* Tín hiệu trong miền **tần số**
* Hàm đáp ứng tần số
   
  ![alt text](UI.png)
## Cấu trúc thư mục
```text
SS_Project/
├── dsp/                 # Các thuật toán xử lý tín hiệu số tự cài đặt
│   ├── time_domain.py   # Tua ngược, đổi tốc độ, bóp méo, tách Mid/Side
│   ├── spectrum.py      # self_fft, self_rfft, cửa sổ Hanning & tính phổ dB
│   ├── lti_systems.py   # Tích chập rời rạc & phương trình sai phân có trạng thái
│   └── biquad.py        # Thiết kế hệ số bộ lọc IIR Biquad (LPF, HPF, BPF, EQ)
├── audio/               # Quản lý đọc/ghi file .wav và luồng âm thanh thời gian thực
│   ├── engine.py
│   └── stream.py
├── ui/                  # Giao diện người dùng PyQt6 & đồ thị PyQtGraph
│   └── app_window.py
├── assets/              # Biểu tượng ứng dụng và hình ảnh minh họa
└── main.py              # Điểm khởi chạy chương trình
```
---

## Giấy phép
  [MIT](https://choosealicense.com/licenses/mit/)
