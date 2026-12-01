import numpy as np
import matplotlib
matplotlib.use("TkAgg")  # Bắt buộc đặt trước dòng import pyplot
import matplotlib.pyplot as plt
def self_fft(x):
    x = np.asarray(x, dtype=np.complex128)
    N = len(x)
    if N == 0 or (N & (N - 1)) != 0:
        raise ValueError(f"Độ dài tín hiệu N={N} phải là lũy thừa của 2.")
    if N == 1:
        return x
    x_even = x[::2]
    x_odd = x[1::2]
    E = self_fft(x_even) 
    O = self_fft(x_odd)
    k = np.arange(N // 2)
    W = np.exp(-2j * np.pi * k / N)
    T = W * O
    nua_dau = E + T
    nua_sau = E - T
    return np.concatenate([nua_dau, nua_sau])
def self_rfft(x):
    """
    Tính RFFT cho tín hiệu số thực độ dài N bằng cách đóng gói vào mảng phức
    độ dài M = N // 2, gọi self_fft một lần rồi giải nén N // 2 + 1 điểm tần số dương.
    """
    x = np.asarray(x, dtype=np.float64)
    N = len(x)

    if N == 0 or (N & (N - 1)) != 0:
        raise ValueError(f"Độ dài tín hiệu N={N} phải là lũy thừa của 2.")

    if N == 1:
        return np.array([x[0]], dtype=np.complex128)

    M = N // 2

    # 1. Đóng gói mẫu chẵn vào phần thực, mẫu lẻ vào phần ảo
    z = x[::2] + 1j * x[1::2]

    # 2. Chạy FFT phức cỡ một nửa
    Z = self_fft(z)

    # 3. Khởi tạo mảng kết quả độ dài M + 1
    X = np.empty(M + 1, dtype=np.complex128)

    # 4. Tính 2 điểm biên đặc biệt: DC (k = 0) và Nyquist (k = M)
    X[0] = Z[0].real + Z[0].imag
    X[M] = Z[0].real - Z[0].imag

    # 5. Giải nén E[k], O[k] và ghép cánh bướm cho các tần số ở giữa (1 <= k <= M - 1)
    if M > 1:
        Z_k = Z[1:M]
        Z_conj_rev = np.conj(Z_k[::-1])

        E = 0.5 * (Z_k + Z_conj_rev)
        O = -0.5j * (Z_k - Z_conj_rev)

        k = np.arange(1, M)
        W = np.exp(-2j * np.pi * k / N)
        X[1:M] = E + W * O

    return X


def self_rfftfreq(n, fs):
    """
    Trả về mảng các mốc tần số (Hz) tương ứng với đầu ra của self_rfft.
    """
    return np.arange(n // 2 + 1) * (fs / n)


def compute_spectrum(signal, fs, n_fft=2048):
    """
    Cắt một khung tín hiệu độ dài n_fft, nhân cửa sổ Hanning để giảm rò rỉ phổ,
    tính RFFT và quy đổi biên độ sang thang đo Decibel (dB).
    """
    # Chuyển Stereo (2D) sang Mono (1D) nếu cần
    if signal.ndim > 1:
        signal = np.mean(signal, axis=1)

    # Lấy khung n_fft mẫu ở đoạn giữa tín hiệu (hoặc đệm 0 nếu file quá ngắn)
    if len(signal) >= n_fft:
        start = (len(signal) - n_fft) // 2
        frame = signal[start : start + n_fft]
    else:
        frame = np.pad(signal, (0, n_fft - len(signal)))

    # Áp dụng hàm cửa sổ Hanning
    window = np.hanning(n_fft)
    windowed_frame = frame * window

    # Biến đổi sang miền tần số bằng self_rfft
    spectrum = self_rfft(windowed_frame)
    freqs = self_rfftfreq(n_fft, fs)

    # Chuẩn hóa biên độ một phía (single-sided) và đổi sang dB
    magnitude = np.abs(spectrum) / np.sum(window)
    if len(magnitude) > 2:
        magnitude[1:-1] *= 2.0

    magnitude_db = 20.0 * np.log10(magnitude + 1e-12)
    return freqs, magnitude_db


def plot_signal_and_spectrum(signal, fs, n_fft=2048):
    """
    Vẽ đồ thị dạng sóng miền thời gian x[n] và phổ biên độ |X(e^jw)| từ 20 Hz đến 20 kHz.
    """
    mono = np.mean(signal, axis=1) if signal.ndim > 1 else signal
    t = np.arange(len(mono)) / fs
    freqs, mag_db = compute_spectrum(mono, fs, n_fft=n_fft)

    fig, (ax_time, ax_freq) = plt.subplots(2, 1, figsize=(10, 7))

    # Biểu đồ 1: Miền thời gian
    ax_time.plot(t, mono, color="#1f77b4", linewidth=0.7)
    ax_time.set_title("Tín hiệu âm thanh miền thời gian x[n]")
    ax_time.set_xlabel("Thời gian (giây)")
    ax_time.set_ylabel("Biên độ")
    ax_time.grid(True, alpha=0.3)

    # Biểu đồ 2: Miền tần số (thang logarit 20 Hz - 20 kHz)
    ax_freq.semilogx(freqs[1:], mag_db[1:], color="#d62728", linewidth=1.1)
    ax_freq.set_title(f"Phổ biên độ RFFT (Cửa sổ Hanning, N = {n_fft})")
    ax_freq.set_xlabel("Tần số (Hz)")
    ax_freq.set_ylabel("Biên độ (dB)")
    ax_freq.set_xlim(20, 20000)
    ax_freq.set_xticks([20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000])
    ax_freq.set_xticklabels(["20", "50", "100", "200", "500", "1k", "2k", "5k", "10k", "20k"])
    ax_freq.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    plt.show()
