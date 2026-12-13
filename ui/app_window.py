import inspect
import os
import numpy as np
import scipy.signal
import sounddevice as sd
import pyqtgraph as pg

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from audio.engine import load_wav, save_wav
from audio.stream import RealtimeAudioProcessor
from dsp.biquad import (
    check_stability,
    design_bandpass,
    design_highpass,
    design_highshelf,
    design_lowpass,
    design_lowshelf,
    design_peaking,
)
from dsp.lti_systems import my_lfilter
from dsp.spectrum import compute_spectrum
from dsp.time_domain import (
    change_speed,
    distort_audio,
    extract_mid_side,
    reverse_audio,
)


class AudioLabWindow(QMainWindow):
    """Cửa sổ chính: Phòng thí nghiệm Xử lý Tín hiệu & Hệ thống Âm thanh."""

    # Danh sách chế độ: (mã_chế_độ, tên_hiển_thị, có_nhân_quả_không)
    EFFECT_MODES = [
        ("bypass", "Gốc (Bypass)", True),
        ("reverse", "Đảo ngược thời gian — x[-n] (Phi nhân quả)", False),
        ("speed", "Thay đổi tốc độ — x[Mn] (Phi nhân quả)", False),
        ("distort", "Bóp méo phi tuyến (Distortion)", True),
        ("lowpass", "Lọc tiếng ồn — Thông thấp (Low-pass)", True),
        ("highpass", "Lọc tiếng ồn — Thông cao (High-pass)", True),
        ("bandpass", "Tách giọng chính (Mid + Band-pass 300-3400 Hz)", True),
        ("vocal_cancel", "Tách nhạc nền (Stereo L - R)", True),
        ("eq", "Bộ chỉnh âm Equalizer 3 dải (Bass - Mid - Treble)", True),
    ]

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Signals & Systems Audio Lab — Python DSP")
        self.resize(1320, 820)

        # Trạng thái dữ liệu Offline (File WAV)
        self.wav_fs = 44100
        self.wav_original = None
        self.wav_processed = None
        self.wav_path = ""

        # Bộ xử lý thời gian thực (Microphone)
        self.rt_processor = None
        self.is_mic_running = False

        # Bộ hẹn giờ cập nhật đồ thị thời gian thực (~20 FPS)
        self.rt_timer = QTimer(self)
        self.rt_timer.setInterval(50)
        self.rt_timer.timeout.connect(self._update_realtime_plots)

        self._init_ui()
        self._on_source_changed()
        self._on_mode_changed()

    # =========================================================================
    # KHỞI TẠO GIAO DIỆN (30% ĐIỀU KHIỂN | 70% ĐỒ THỊ)
    # =========================================================================

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(12)

        # --- CỘT TRÁI (30%): BẢNG ĐIỀU KHIỂN ---
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setMinimumWidth(360)
        left_scroll.setMaximumWidth(420)

        left_container = QWidget()
        left_layout = QVBoxLayout(left_container)
        left_layout.setSpacing(10)

        left_layout.addWidget(self._build_source_group())
        left_layout.addWidget(self._build_mode_group())
        left_layout.addWidget(self._build_params_group())
        left_layout.addWidget(self._build_eq_group())
        left_layout.addWidget(self._build_action_group())
        left_layout.addStretch()

        left_scroll.setWidget(left_container)
        main_layout.addWidget(left_scroll, stretch=3)

        # --- CỘT PHẢI (70%): 3 ĐỒ THỊ TRỰC QUAN ---
        right_panel = self._build_plots_panel()
        main_layout.addWidget(right_panel, stretch=7)

    def _build_source_group(self):
        group = QGroupBox("1. Nguồn tín hiệu đầu vào")
        layout = QVBoxLayout(group)

        radio_row = QHBoxLayout()
        self.radio_wav = QRadioButton("File .WAV (Offline)")
        self.radio_mic = QRadioButton("Microphone (Real-time)")
        self.radio_wav.setChecked(True)
        self.radio_wav.toggled.connect(self._on_source_changed)
        radio_row.addWidget(self.radio_wav)
        radio_row.addWidget(self.radio_mic)
        layout.addLayout(radio_row)

        file_row = QHBoxLayout()
        self.btn_open_wav = QPushButton("Chọn file .WAV...")
        self.btn_open_wav.clicked.connect(self._open_wav_file)
        file_row.addWidget(self.btn_open_wav)
        layout.addLayout(file_row)

        self.lbl_file_info = QLabel("Chưa chọn file âm thanh.")
        self.lbl_file_info.setWordWrap(True)
        self.lbl_file_info.setStyleSheet("color: #666; font-size: 11px;")
        layout.addWidget(self.lbl_file_info)

        self.chk_use_scipy = QCheckBox("Dùng nhân C (SciPy lfilter) để kéo thanh trượt mượt")
        self.chk_use_scipy.setChecked(True)
        self.chk_use_scipy.toggled.connect(self._on_engine_toggled)
        layout.addWidget(self.chk_use_scipy)

        return group

    def _build_mode_group(self):
        group = QGroupBox("2. Chế độ xử lý (Signals & Systems)")
        layout = QVBoxLayout(group)

        self.combo_mode = QComboBox()
        for code, label, _ in self.EFFECT_MODES:
            self.combo_mode.addItem(label, userData=code)
        self.combo_mode.currentIndexChanged.connect(self._on_mode_changed)
        layout.addWidget(self.combo_mode)

        self.lbl_causality_note = QLabel("")
        self.lbl_causality_note.setWordWrap(True)
        self.lbl_causality_note.setStyleSheet("color: #b45309; font-size: 11px;")
        layout.addWidget(self.lbl_causality_note)

        return group

    def _build_params_group(self):
        group = QGroupBox("3. Tham số biến đổi & Bộ lọc đơn")
        layout = QVBoxLayout(group)

        # Thanh trượt tốc độ (0.5x - 2.0x)
        self.lbl_speed, self.slider_speed = self._make_slider(
            layout, "Tốc độ (Factor):", 50, 200, 150, self._on_param_changed
        )

        # Thanh trượt Gain bóp méo (1.0 - 15.0)
        self.lbl_distort, self.slider_distort = self._make_slider(
            layout, "Độ bóp méo (Gain):", 10, 150, 60, self._on_param_changed
        )

        # Thanh trượt tần số cắt fc (80 Hz - 8000 Hz)
        self.lbl_fc, self.slider_fc = self._make_slider(
            layout, "Tần số cắt / trung tâm fc:", 80, 8000, 1000, self._on_param_changed
        )

        # Thanh trượt hệ số phẩm chất Q (0.2 - 5.0)
        self.lbl_q, self.slider_q = self._make_slider(
            layout, "Hệ số phẩm chất Q:", 20, 500, 71, self._on_param_changed
        )

        return group

    def _build_eq_group(self):
        group = QGroupBox("4. Equalizer 3 dải (Bass – Mid – Treble)")
        layout = QVBoxLayout(group)

        self.lbl_bass, self.slider_bass = self._make_slider(
            layout, "Bass (150 Hz):", -120, 120, 0, self._on_eq_changed
        )
        self.lbl_mid, self.slider_mid = self._make_slider(
            layout, "Mid (1000 Hz):", -120, 120, 0, self._on_eq_changed
        )
        self.lbl_treble, self.slider_treble = self._make_slider(
            layout, "Treble (4000 Hz):", -120, 120, 0, self._on_eq_changed
        )

        btn_reset_eq = QPushButton("Đặt lại EQ về 0 dB")
        btn_reset_eq.clicked.connect(self._reset_eq)
        layout.addWidget(btn_reset_eq)

        return group

    def _build_action_group(self):
        group = QGroupBox("5. Điều khiển phát & Xuất file")
        layout = QVBoxLayout(group)

        # Hàng nút cho chế độ WAV Offline
        self.wav_btn_container = QWidget()
        wav_layout = QVBoxLayout(self.wav_btn_container)
        wav_layout.setContentsMargins(0, 0, 0, 0)

        row1 = QHBoxLayout()
        self.btn_play_orig = QPushButton("Phát bản gốc")
        self.btn_play_proc = QPushButton("Phát sau xử lý")
        self.btn_play_orig.clicked.connect(lambda: self._play_wav(processed=False))
        self.btn_play_proc.clicked.connect(lambda: self._play_wav(processed=True))
        row1.addWidget(self.btn_play_orig)
        row1.addWidget(self.btn_play_proc)
        wav_layout.addLayout(row1)

        row2 = QHBoxLayout()
        self.btn_stop_wav = QPushButton("Dừng phát")
        self.btn_export_wav = QPushButton("Xuất file .WAV...")
        self.btn_stop_wav.clicked.connect(sd.stop)
        self.btn_export_wav.clicked.connect(self._export_wav)
        row2.addWidget(self.btn_stop_wav)
        row2.addWidget(self.btn_export_wav)
        wav_layout.addLayout(row2)

        layout.addWidget(self.wav_btn_container)

        # Nút cho chế độ Microphone Real-time
        self.btn_toggle_mic = QPushButton("Bắt đầu thu Microphone (Đeo tai nghe)")
        self.btn_toggle_mic.setStyleSheet("font-weight: bold; padding: 8px;")
        self.btn_toggle_mic.clicked.connect(self._toggle_mic_stream)
        layout.addWidget(self.btn_toggle_mic)

        return group

    def _build_plots_panel(self):
        pg.setConfigOptions(antialias=True)
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # Đồ thị 1: Miền thời gian x[n] vs y[n]
        self.plot_time = pg.PlotWidget(title="Miền thời gian: Tín hiệu gốc x[n] vs Sau xử lý y[n]")
        self.plot_time.setLabel("left", "Biên độ")
        self.plot_time.setLabel("bottom", "Thời gian", units="s")
        self.plot_time.setYRange(-1.15, 1.15)
        self.plot_time.showGrid(x=True, y=True, alpha=0.25)
        self.plot_time.addLegend(offset=(10, 10))
        self.curve_time_in = self.plot_time.plot(
            pen=pg.mkPen("#38bdf8", width=1.2), name="Gốc x[n]"
        )
        self.curve_time_out = self.plot_time.plot(
            pen=pg.mkPen("#f97316", width=1.2), name="Sau xử lý y[n]"
        )
        layout.addWidget(self.plot_time)

        # Đồ thị 2: Phổ biên độ RFFT (Thang Logarit 20 Hz - 20 kHz)
        self.plot_fft = pg.PlotWidget(title="Miền tần số (self_rfft + Cửa sổ Hanning): |X(f)| vs |Y(f)|")
        self.plot_fft.setLabel("left", "Biên độ", units="dB")
        self.plot_fft.setLabel("bottom", "Tần số (Hz — Thang Logarit)")
        self.plot_fft.setLogMode(x=True, y=False)
        self.plot_fft.setXRange(np.log10(20), np.log10(20000))
        self.plot_fft.setYRange(-110, 5)
        self.plot_fft.showGrid(x=True, y=True, alpha=0.25)
        self.plot_fft.addLegend(offset=(10, 10))
        self.curve_fft_in = self.plot_fft.plot(
            pen=pg.mkPen("#38bdf8", width=1.3), name="Phổ gốc |X(f)|"
        )
        self.curve_fft_out = self.plot_fft.plot(
            pen=pg.mkPen("#f97316", width=1.5), name="Phổ sau xử lý |Y(f)|"
        )
        layout.addWidget(self.plot_fft)

        # Đồ thị 3: Đáp ứng biên độ bộ lọc |H(f)| (Bode Plot)
        self.plot_bode = pg.PlotWidget(title="Đáp ứng biên độ bộ lọc LTI |H(e^jw)| (Bode Magnitude)")
        self.plot_bode.setLabel("left", "Độ lợi", units="dB")
        self.plot_bode.setLabel("bottom", "Tần số (Hz — Thang Logarit)")
        self.plot_bode.setLogMode(x=True, y=False)
        self.plot_bode.setXRange(np.log10(20), np.log10(20000))
        self.plot_bode.setYRange(-30, 18)
        self.plot_bode.showGrid(x=True, y=True, alpha=0.25)
        self.plot_bode.addLine(y=0, pen=pg.mkPen("#888888", style=Qt.PenStyle.DashLine))
        self.curve_bode = self.plot_bode.plot(pen=pg.mkPen("#22c55e", width=2.0))
        layout.addWidget(self.plot_bode)

        return panel

    def _make_slider(self, parent_layout, title, min_val, max_val, init_val, callback):
        lbl = QLabel(title)
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setMinimum(min_val)
        slider.setMaximum(max_val)
        slider.setValue(init_val)
        slider.valueChanged.connect(callback)
        parent_layout.addWidget(lbl)
        parent_layout.addWidget(slider)
        return lbl, slider

    # =========================================================================
    # XỬ LÝ SỰ KIỆN NGUỒN, CHẾ ĐỘ & THAM SỐ
    # =========================================================================

    def _current_mode(self):
        return self.combo_mode.currentData()

    def _is_realtime(self):
        return self.radio_mic.isChecked()

    def _on_source_changed(self):
        is_mic = self._is_realtime()
        sd.stop()
        if not is_mic and self.is_mic_running:
            self._stop_mic_stream()

        self.btn_open_wav.setEnabled(not is_mic)
        self.wav_btn_container.setVisible(not is_mic)
        self.btn_toggle_mic.setVisible(is_mic)

        # Khóa các chế độ phi nhân quả và Stereo L-R khi chuyển sang Microphone Mono
        model = self.combo_mode.model()
        for idx, (code, _, is_causal) in enumerate(self.EFFECT_MODES):
            item = model.item(idx)
            allowed = True
            if is_mic and (not is_causal or code == "vocal_cancel"):
                allowed = False
            item.setEnabled(allowed)

        if is_mic:
            self.lbl_causality_note.setText(
                "Chế độ Real-time: Hệ thống vật lý bắt buộc nhân quả (Causality), "
                "nên Đảo ngược x[-n], Đổi tốc độ x[Mn] và Stereo L-R tự động khóa."
            )
            cur = self._current_mode()
            if cur in ("reverse", "speed", "vocal_cancel"):
                self.combo_mode.setCurrentIndex(0)
        else:
            self.lbl_causality_note.setText(
                "Chế độ Offline (.WAV): Hỗ trợ đầy đủ cả hệ thống nhân quả và phi nhân quả."
            )
            if self.wav_original is not None:
                self._process_and_plot_wav()

    def _on_engine_toggled(self):
        use_scipy = self.chk_use_scipy.isChecked()
        if self.rt_processor is not None:
            self.rt_processor.use_scipy = use_scipy
            self.rt_processor.single_state = None
            self.rt_processor.eq_states = [None, None, None]
        if not self._is_realtime() and self.wav_original is not None:
            self._process_and_plot_wav()

    def _on_mode_changed(self):
        mode = self._current_mode()

        # Tự động gán thông số chuẩn giọng nói khi chọn Band-pass
        if mode == "bandpass":
            self.slider_fc.blockSignals(True)
            self.slider_q.blockSignals(True)
            self.slider_fc.setValue(1010)
            self.slider_q.setValue(33)
            self.slider_fc.blockSignals(False)
            self.slider_q.blockSignals(False)

        # Bật/tắt thanh trượt tương ứng với chế độ đang chọn
        self.slider_speed.setEnabled(mode == "speed")
        self.slider_distort.setEnabled(mode == "distort")
        is_single_filter = mode in ("lowpass", "highpass", "bandpass")
        self.slider_fc.setEnabled(is_single_filter)
        self.slider_q.setEnabled(is_single_filter)

        is_eq = mode == "eq"
        self.slider_bass.setEnabled(is_eq)
        self.slider_mid.setEnabled(is_eq)
        self.slider_treble.setEnabled(is_eq)

        self._update_param_labels()
        self._sync_realtime_params(reset_mode=True)
        self._update_bode_plot()

        if not self._is_realtime() and self.wav_original is not None:
            self._process_and_plot_wav()

    def _on_param_changed(self):
        self._update_param_labels()
        self._sync_realtime_params(reset_mode=False)
        self._update_bode_plot()

        if not self._is_realtime() and self.wav_original is not None:
            self._process_and_plot_wav()

    def _on_eq_changed(self):
        self._update_param_labels()
        self._sync_realtime_params(reset_mode=False)
        self._update_bode_plot()

        if not self._is_realtime() and self.wav_original is not None:
            self._process_and_plot_wav()

    def _reset_eq(self):
        for s in (self.slider_bass, self.slider_mid, self.slider_treble):
            s.blockSignals(True)
            s.setValue(0)
            s.blockSignals(False)
        self._on_eq_changed()

    def _update_param_labels(self):
        speed = self.slider_speed.value() / 100.0
        gain = self.slider_distort.value() / 10.0
        fc = float(self.slider_fc.value())
        q = self.slider_q.value() / 100.0
        bass = self.slider_bass.value() / 10.0
        mid = self.slider_mid.value() / 10.0
        treble = self.slider_treble.value() / 10.0

        self.lbl_speed.setText(f"Tốc độ (Factor): {speed:.2f}x")
        self.lbl_distort.setText(f"Độ bóp méo (Gain): {gain:.1f}")
        self.lbl_fc.setText(f"Tần số cắt / trung tâm fc: {fc:.0f} Hz")
        self.lbl_q.setText(f"Hệ số phẩm chất Q: {q:.2f}")
        self.lbl_bass.setText(f"Bass (150 Hz): {bass:+.1f} dB")
        self.lbl_mid.setText(f"Mid (1000 Hz): {mid:+.1f} dB")
        self.lbl_treble.setText(f"Treble (4000 Hz): {treble:+.1f} dB")

    def _sync_realtime_params(self, reset_mode=False):
        if self.rt_processor is None:
            return
        self.rt_processor.distort_gain = self.slider_distort.value() / 10.0
        self.rt_processor.set_filter_params(
            fc=float(self.slider_fc.value()),
            Q=self.slider_q.value() / 100.0,
        )
        self.rt_processor.set_eq_gains(
            bass_db=self.slider_bass.value() / 10.0,
            mid_db=self.slider_mid.value() / 10.0,
            treble_db=self.slider_treble.value() / 10.0,
        )
        if reset_mode:
            mode = self._current_mode()
            if mode in ("bypass", "distort", "lowpass", "highpass", "bandpass", "eq"):
                self.rt_processor.set_mode(mode)

    # =========================================================================
    # XỬ LÝ FILE .WAV (OFFLINE)
    # =========================================================================

    def _open_wav_file(self):
        start_dir = os.path.expanduser("~/Downloads")
        path, _ = QFileDialog.getOpenFileName(
            self, "Chọn file âm thanh .WAV", start_dir, "WAV Audio (*.wav)"
        )
        if not path:
            return
        try:
            fs, data = load_wav(path)
        except Exception as exc:
            QMessageBox.critical(self, "Lỗi đọc file", f"Không thể mở file:\n{exc}")
            return

        self.wav_path = path
        self.wav_fs = int(fs)
        self.wav_original = data
        channels = "Stereo (2 kênh)" if data.ndim == 2 else "Mono (1 kênh)"
        dur = len(data) / self.wav_fs
        self.lbl_file_info.setText(
            f"File: {os.path.basename(path)} | fs = {self.wav_fs} Hz | {channels} | {dur:.2f}s"
        )
        self._update_bode_plot()
        self._process_and_plot_wav()

    def _call_distort_safe(self, x, gain):
        """Gọi hàm distort_audio an toàn dù tham số phụ (threshold/mode) có khác tên."""
        sig = inspect.signature(distort_audio)
        params = sig.parameters
        if "gain" in params:
            return distort_audio(x, gain=gain)
        return distort_audio(x, gain)

    def _apply_filter_array(self, b, a, x):
        """Áp dụng bộ lọc Biquad lên mảng 1D hoặc 2D Stereo."""
        use_scipy = self.chk_use_scipy.isChecked()
        filter_fn = scipy.signal.lfilter if use_scipy else my_lfilter

        if x.ndim == 1:
            return filter_fn(b, a, x)
        left = filter_fn(b, a, x[:, 0])
        right = filter_fn(b, a, x[:, 1])
        return np.column_stack((left, right))

    def _process_and_plot_wav(self):
        if self.wav_original is None:
            return

        x = self.wav_original
        fs = self.wav_fs
        mode = self._current_mode()
        fc = float(np.clip(self.slider_fc.value(), 20.0, fs / 2.0 - 100.0))
        q = self.slider_q.value() / 100.0

        if mode == "bypass":
            y = x.copy()
        elif mode == "reverse":
            y = reverse_audio(x)
        elif mode == "speed":
            factor = self.slider_speed.value() / 100.0
            y = change_speed(x, factor)
        elif mode == "distort":
            gain = self.slider_distort.value() / 10.0
            y = self._call_distort_safe(x, gain)
        elif mode == "lowpass":
            b, a = design_lowpass(fc, fs, q)
            y = self._apply_filter_array(b, a, x)
        elif mode == "highpass":
            b, a = design_highpass(fc, fs, q)
            y = self._apply_filter_array(b, a, x)
        elif mode == "bandpass":
            # Tách giọng chính: lấy kênh Mid (nếu Stereo) rồi lọc thông dải 300 - 3400 Hz
            if x.ndim == 2:
                mid, _ = extract_mid_side(x)
            else:
                mid = x
            b, a = design_bandpass(fc, fs, q)
            y = self._apply_filter_array(b, a, mid)
        elif mode == "vocal_cancel":
            if x.ndim == 2:
                _, side = extract_mid_side(x)
                y = side
            else:
                y = x.copy()
        elif mode == "eq":
            b1, a1 = design_lowshelf(150.0, fs, self.slider_bass.value() / 10.0, 0.707)
            b2, a2 = design_peaking(1000.0, fs, self.slider_mid.value() / 10.0, 1.0)
            b3, a3 = design_highshelf(4000.0, fs, self.slider_treble.value() / 10.0, 0.707)
            y = self._apply_filter_array(b1, a1, x)
            y = self._apply_filter_array(b2, a2, y)
            y = self._apply_filter_array(b3, a3, y)
        else:
            y = x.copy()

        self.wav_processed = np.clip(y, -1.0, 1.0).astype(np.float32)

        # Vẽ miền thời gian (giảm mật độ điểm vẽ nếu file quá dài để giữ GUI mượt)
        x_mono = np.mean(x, axis=1) if x.ndim == 2 else x
        y_mono = np.mean(self.wav_processed, axis=1) if self.wav_processed.ndim == 2 else self.wav_processed

        step_x = max(1, len(x_mono) // 12000)
        step_y = max(1, len(y_mono) // 12000)
        t_x = np.arange(0, len(x_mono), step_x) / fs
        t_y = np.arange(0, len(y_mono), step_y) / fs
        self.curve_time_in.setData(t_x, x_mono[::step_x])
        self.curve_time_out.setData(t_y, y_mono[::step_y])
        self.plot_time.enableAutoRange(axis="x")

        # Vẽ phổ biên độ RFFT bằng chính hàm compute_spectrum (gọi self_rfft)
        f_in, db_in = compute_spectrum(x_mono, fs)
        f_out, db_out = compute_spectrum(y_mono, fs)
        self.curve_fft_in.setData(f_in[1:], db_in[1:])
        self.curve_fft_out.setData(f_out[1:], db_out[1:])

    def _play_wav(self, processed=True):
        target = self.wav_processed if processed else self.wav_original
        if target is None:
            QMessageBox.information(self, "Thông báo", "Hãy mở một file .WAV trước.")
            return
        sd.stop()
        sd.play(target, self.wav_fs)

    def _export_wav(self):
        if self.wav_processed is None:
            QMessageBox.information(self, "Thông báo", "Chưa có dữ liệu đã xử lý để xuất.")
            return
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "Lưu file âm thanh đã xử lý",
            os.path.expanduser("~/Downloads/processed_output.wav"),
            "WAV Audio (*.wav)",
        )
        if not out_path:
            return
        save_wav(out_path, self.wav_fs, self.wav_processed)
        QMessageBox.information(self, "Thành công", f"Đã xuất file tại:\n{out_path}")

    # =========================================================================
    # XỬ LÝ MICROPHONE THỜI GIAN THỰC (REAL-TIME STREAMING)
    # =========================================================================

    def _toggle_mic_stream(self):
        if self.is_mic_running:
            self._stop_mic_stream()
        else:
            self._start_mic_stream()

    def _start_mic_stream(self):
        try:
            self.rt_processor = RealtimeAudioProcessor(
                fs=44100,
                blocksize=2048,
                use_scipy=self.chk_use_scipy.isChecked(),
            )
            self._sync_realtime_params(reset_mode=True)
            self.rt_processor.start()
        except Exception as exc:
            self.rt_processor = None
            QMessageBox.critical(self, "Lỗi mở Microphone", f"Không thể mở luồng âm thanh:\n{exc}")
            return

        self.is_mic_running = True
        self.btn_toggle_mic.setText("Dừng thu Microphone")
        self.btn_toggle_mic.setStyleSheet(
            "font-weight: bold; padding: 8px; background-color: #dc2626; color: white;"
        )
        self.rt_timer.start()

    def _stop_mic_stream(self):
        self.rt_timer.stop()
        if self.rt_processor is not None:
            self.rt_processor.stop()
            self.rt_processor = None
        self.is_mic_running = False
        self.btn_toggle_mic.setText("Bắt đầu thu Microphone (Đeo tai nghe)")
        self.btn_toggle_mic.setStyleSheet("font-weight: bold; padding: 8px;")

    def _update_realtime_plots(self):
        if self.rt_processor is None:
            return

        fs = self.rt_processor.fs
        x = self.rt_processor.latest_input
        y = self.rt_processor.latest_output

        # Cập nhật dạng sóng 2048 mẫu (~46.4 ms)
        t = np.arange(len(x)) / fs
        self.curve_time_in.setData(t, x)
        self.curve_time_out.setData(t, y)
        self.plot_time.setXRange(0, t[-1], padding=0)

        # Cập nhật phổ RFFT trực tiếp bằng hàm tự viết compute_spectrum (self_rfft)
        f_in, db_in = compute_spectrum(x, fs)
        f_out, db_out = compute_spectrum(y, fs)
        self.curve_fft_in.setData(f_in[1:], db_in[1:])
        self.curve_fft_out.setData(f_out[1:], db_out[1:])

    # =========================================================================
    # ĐỒ THỊ ĐÁP ỨNG TẦN SỐ BỘ LỌC |H(f)| (BODE PLOT)
    # =========================================================================

    def _update_bode_plot(self):
        fs = 44100 if self._is_realtime() else self.wav_fs
        mode = self._current_mode()
        fc = float(np.clip(self.slider_fc.value(), 20.0, fs / 2.0 - 100.0))
        q = self.slider_q.value() / 100.0

        filters = []
        if mode == "lowpass":
            filters.append(design_lowpass(fc, fs, q))
        elif mode == "highpass":
            filters.append(design_highpass(fc, fs, q))
        elif mode == "bandpass":
            filters.append(design_bandpass(fc, fs, q))
        elif mode == "eq":
            filters.append(design_lowshelf(150.0, fs, self.slider_bass.value() / 10.0, 0.707))
            filters.append(design_peaking(1000.0, fs, self.slider_mid.value() / 10.0, 1.0))
            filters.append(design_highshelf(4000.0, fs, self.slider_treble.value() / 10.0, 0.707))

        if not filters:
            freqs = np.logspace(np.log10(20), np.log10(20000), 512)
            self.curve_bode.setData(freqs, np.zeros_like(freqs))
            self.plot_bode.setTitle("Đáp ứng bộ lọc LTI |H(e^jw)| — Chế độ hiện tại không dùng bộ lọc IIR")
            return

        # Tích đáp ứng tần số của các khâu nối tiếp: H_total(w) = H1(w) * H2(w) * ...
        h_total = None
        all_stable = True
        max_pole_r = 0.0

        for b, a in filters:
            stable, _, poles = check_stability(b, a)
            all_stable = all_stable and stable
            if len(poles) > 0:
                max_pole_r = max(max_pole_r, float(np.max(np.abs(poles))))
            freqs, h = scipy.signal.freqz(b, a, worN=2048, fs=fs)
            h_total = h if h_total is None else (h_total * h)

        mag_db = 20.0 * np.log10(np.abs(h_total) + 1e-12)
        self.curve_bode.setData(freqs[1:], mag_db[1:])
        status_txt = "Ổn định" if all_stable else "KHÔNG ổn định"
        self.plot_bode.setTitle(
            f"Đáp ứng bộ lọc LTI |H(e^jw)| — {status_txt} (max|pole| = {max_pole_r:.4f} < 1)"
        )

    def closeEvent(self, event):
        sd.stop()
        self._stop_mic_stream()
        event.accept()