import numpy as np
import scipy.signal
import sounddevice as sd

from dsp.biquad import (
    design_lowpass,
    design_highpass,
    design_bandpass,
    design_lowshelf,
    design_peaking,
    design_highshelf,
)
from dsp.lti_systems import my_lfilter_stateful
from dsp.time_domain import distort_audio


class RealtimeAudioProcessor:
    """
    Bộ xử lý âm thanh thời gian thực qua Microphone (chỉ gồm các hệ thống nhân quả).
    Hỗ trợ các chế độ: bypass, distort, lowpass, highpass, bandpass, eq.
    """

    def __init__(self, fs=44100, blocksize=2048, use_scipy=False):
        self.fs = fs
        self.blocksize = blocksize
        self.use_scipy = use_scipy  # False: dùng my_lfilter_stateful tự viết; True: dùng C-core của SciPy
        self.stream = None

        # Chế độ hoạt động & tham số hiệu ứng (Tuần 4 GUI sẽ cập nhật trực tiếp qua các hàm setter)
        self.mode = "bypass"
        self.distort_gain = 5.0
        self.distort_mode = "soft"          
        self.distort_threshold = 0.3        
        self.cutoff_fc = 1000.0
        self.q_factor = 0.707
        self.bass_db = 0.0
        self.mid_db = 0.0
        self.treble_db = 0.0

        # Hệ số bộ lọc (đóng gói thành tuple để thay thế nguyên khối, tránh lệch b và a giữa chừng)
        self.single_ba = design_lowpass(self.cutoff_fc, self.fs, self.q_factor)
        self.eq_bas = self._build_eq_coeffs()

        # Vector trạng thái trễ (lưu mẫu quá khứ giữa các khối liên tiếp để triệt tiêu tiếng nổ)
        self.single_state = None
        self.eq_states = [None, None, None]

        # Bản sao khối mới nhất (2048 mẫu) để GUI Tuần 4 đọc và vẽ dạng sóng + phổ RFFT
        self.latest_input = np.zeros(self.blocksize, dtype=np.float64)
        self.latest_output = np.zeros(self.blocksize, dtype=np.float64)

    def _build_eq_coeffs(self):
        ba_bass = design_lowshelf(150.0, self.fs, self.bass_db, Q=0.707)
        ba_mid = design_peaking(1000.0, self.fs, self.mid_db, Q=1.0)
        ba_treble = design_highshelf(4000.0, self.fs, self.treble_db, Q=0.707)
        return (ba_bass, ba_mid, ba_treble)

    def set_mode(self, mode):
        """Chuyển đổi hiệu ứng nhân quả và cập nhật hệ số lọc tương ứng."""
        self.mode = mode
        self.single_state = None
        self.eq_states = [None, None, None]
        self._update_single_filter()

    def set_filter_params(self, fc=None, Q=None):
        """Cập nhật tần số cắt/trung tâm và hệ số Q (không reset state để kéo slider mượt)."""
        if fc is not None:
            self.cutoff_fc = float(np.clip(fc, 20.0, self.fs / 2.0 - 100.0))
        if Q is not None:
            self.q_factor = float(max(Q, 0.1))
        self._update_single_filter()

    def set_eq_gains(self, bass_db=None, mid_db=None, treble_db=None):
        """Cập nhật 3 thanh trượt Bass - Mid - Treble (dB)."""
        if bass_db is not None:
            self.bass_db = float(bass_db)
        if mid_db is not None:
            self.mid_db = float(mid_db)
        if treble_db is not None:
            self.treble_db = float(treble_db)
        self.eq_bas = self._build_eq_coeffs()

    def _update_single_filter(self):
        if self.mode == "lowpass":
            self.single_ba = design_lowpass(self.cutoff_fc, self.fs, self.q_factor)
        elif self.mode == "highpass":
            self.single_ba = design_highpass(self.cutoff_fc, self.fs, self.q_factor)
        elif self.mode == "bandpass":
            self.single_ba = design_bandpass(self.cutoff_fc, self.fs, self.q_factor)

    def _filter_block(self, b, a, x, state):
        """Lọc 1 khối tín hiệu kèm truyền tiếp trạng thái trễ."""
        if self.use_scipy:
            if state is None:
                state = np.zeros(max(len(a), len(b)) - 1, dtype=np.float64)
            return scipy.signal.lfilter(b, a, x, zi=state)
        return my_lfilter_stateful(b, a, x, state)

    def _audio_callback(self, indata, outdata, frames, time, status):
        if status:
            print(f"[Audio Status] {status}")

        # Lấy kênh Mono (1D) để xử lý DSP
        x = indata[:, 0].astype(np.float64)
        self.latest_input = x.copy()

        mode = self.mode
        if mode == "bypass":
            y = x
        elif mode == "distort":
            y = distort_audio(
                x,
                gain=self.distort_gain,
                threshold=self.distort_threshold,
                mode=self.distort_mode,
            )
        elif mode in ("lowpass", "highpass", "bandpass"):
            b, a = self.single_ba
            y, self.single_state = self._filter_block(b, a, x, self.single_state)
        elif mode == "eq":
            y = x
            bas = self.eq_bas
            for idx in range(3):
                b, a = bas[idx]
                y, self.eq_states[idx] = self._filter_block(b, a, y, self.eq_states[idx])
        else:
            y = x

        # Cắt ngưỡng an toàn trước khi đưa ra loa/tai nghe
        y = np.clip(y, -1.0, 1.0)
        self.latest_output = y.copy()
        outdata[:, 0] = y.astype(np.float32)

    def start(self, device=None):
        """Mở luồng thu - xử lý - phát trực tiếp."""
        self.single_state = None
        self.eq_states = [None, None, None]
        self.stream = sd.Stream(
            samplerate=self.fs,
            blocksize=self.blocksize,
            channels=1,
            dtype="float32",
            device=device,
            callback=self._audio_callback,
        )
        self.stream.start()

    def stop(self):
        """Dừng và giải phóng thiết bị âm thanh."""
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None


