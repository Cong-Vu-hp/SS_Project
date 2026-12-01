import numpy as np 
import scipy.signal
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("QtAgg")

def _normalize_coeffs(b0, b1, b2, a0, a1, a2):
    """Chuẩn hóa toàn bộ hệ số theo a0 để đảm bảo a[0] = 1.0."""
    b = np.array([b0, b1, b2], dtype=np.float64) / a0
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
    return b, a

def Omega(fc, fs, Q=0.707):
    return (2*np.pi*fc)/fs

def Alpha(fc, fs, Q=0.707):
    return (np.sin(Omega))/(2*Q)

def design_lowpass(fc, fs, Q=0.707):
    omega = Omega(fc,fs,Q)
    alpha = Alpha(fc,fs,Q)

    b0 = (1-np.cos(Omega))/2
    b1 = 1 - np.cos(Omega)
    b2 = (1 - np.cos(Omega))/2

    a0 = 1 + alpha
    a1 = -2*np.cos(omega)
    a2 = 1 - alpha

    _normalize_coeffs(b0, b1, b2, a0, a1, a2)

def design_highpass(fc, fs, Q=0.707):
    omega = Omega(fc,fs,Q)
    alpha = Alpha(fc,fs,Q)

    b0 = (1+np.cos(omega))/2
    b1 = -(1 + np.cos(omega))
    b2 = (1 + np.cos(omega))/2

    a0 = 1 + alpha
    a1 = -2*np.cos(omega)
    a2 = 1 - alpha

    _normalize_coeffs(b0, b1, b2, a0, a1, a2)
def design_bandpass(fc, fs, Q=0.707):
    omega = Omega(fc,fs,Q)
    alpha = Alpha(fc,fs,Q)

    b0 = alpha
    b1 = 0.0
    b2 = -alpha

    a0 = 1 + alpha
    a1 = -2*np.cos(omega)
    a2 = 1 - alpha

    _normalize_coeffs(b0, b1, b2, a0, a1, a2)

def design_lowshelf(fc, fs, gain_db, Q=0.707):
    """Bộ lọc Low-shelf: Tăng/giảm toàn bộ dải trầm (Bass)."""
    A = 10.0 ** (gain_db / 40.0)
    omega = 2.0 * np.pi * fc / fs
    alpha = np.sin(omega) / (2.0 * Q)
    cos_w = np.cos(omega)
    two_sqrt_A_alpha = 2.0 * np.sqrt(A) * alpha

    b0 = A * ((A + 1.0) - (A - 1.0) * cos_w + two_sqrt_A_alpha)
    b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cos_w)
    b2 = A * ((A + 1.0) - (A - 1.0) * cos_w - two_sqrt_A_alpha)
    a0 = (A + 1.0) + (A - 1.0) * cos_w + two_sqrt_A_alpha
    a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cos_w)
    a2 = (A + 1.0) + (A - 1.0) * cos_w - two_sqrt_A_alpha

    return _normalize_coeffs(b0, b1, b2, a0, a1, a2)


def design_peaking(fc, fs, gain_db, Q=1.0):
    """Bộ lọc Peaking EQ: Tăng/giảm dải trung quanh tần số fc (Mid)."""
    A = 10.0 ** (gain_db / 40.0)
    omega = 2.0 * np.pi * fc / fs
    alpha = np.sin(omega) / (2.0 * Q)
    cos_w = np.cos(omega)

    b0 = 1.0 + alpha * A
    b1 = -2.0 * cos_w
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * cos_w
    a2 = 1.0 - alpha / A

    return _normalize_coeffs(b0, b1, b2, a0, a1, a2)


def design_highshelf(fc, fs, gain_db, Q=0.707):
    """Bộ lọc High-shelf: Tăng/giảm toàn bộ dải cao (Treble)."""
    A = 10.0 ** (gain_db / 40.0)
    omega = 2.0 * np.pi * fc / fs
    alpha = np.sin(omega) / (2.0 * Q)
    cos_w = np.cos(omega)
    two_sqrt_A_alpha = 2.0 * np.sqrt(A) * alpha

    b0 = A * ((A + 1.0) + (A - 1.0) * cos_w + two_sqrt_A_alpha)
    b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w)
    b2 = A * ((A + 1.0) + (A - 1.0) * cos_w - two_sqrt_A_alpha)
    a0 = (A + 1.0) - (A - 1.0) * cos_w + two_sqrt_A_alpha
    a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cos_w)
    a2 = (A + 1.0) - (A - 1.0) * cos_w - two_sqrt_A_alpha

    return _normalize_coeffs(b0, b1, b2, a0, a1, a2)

def check_stability(b, a):
    """
    Tìm nghiệm đa thức tử (Zeros) và mẫu (Poles).
    Hệ thống LTI nhân quả ổn định khi mọi cực nằm trong đường tròn đơn vị (|z| < 1).
    """
    zeros = np.roots(b)
    poles = np.roots(a)
    is_stable = bool(np.all(np.abs(poles) < 1.0))
    return is_stable, zeros, poles

def plot_filter_analysis(b, a, fs, title="Phân tích Bộ lọc Biquad"):
    """Vẽ đáp ứng tần số Bode (dB) và Giản đồ Cực - Không trên mặt phẳng Z."""
    is_stable, zeros, poles = check_stability(b, a)
    freqs, h = scipy.signal.freqz(b, a, worN=2048, fs=fs)
    mag_db = 20.0 * np.log10(np.abs(h) + 1e-12)

    fig, (ax_bode, ax_pz) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"{title} | Ổn định (|z| < 1): {is_stable}", fontsize=12)

    # Biểu đồ 1: Đáp ứng biên độ tần số (Bode Magnitude Plot)
    ax_bode.semilogx(freqs[1:], mag_db[1:], color="#1f77b4", linewidth=1.5)
    ax_bode.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax_bode.set_title("Đáp ứng biên độ tần số |H(e^jw)|")
    ax_bode.set_xlabel("Tần số (Hz)")
    ax_bode.set_ylabel("Biên độ (dB)")
    ax_bode.set_xlim(20, 20000)
    ax_bode.set_xticks([20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000])
    ax_bode.set_xticklabels(["20", "50", "100", "200", "500", "1k", "2k", "5k", "10k", "20k"])
    ax_bode.grid(True, which="both", alpha=0.3)

    # Biểu đồ 2: Giản đồ Cực - Không (Poles - Zeros trên mặt phẳng phức)
    theta = np.linspace(0, 2 * np.pi, 300)
    ax_pz.plot(np.cos(theta), np.sin(theta), "k--", linewidth=1.0, label="Đường tròn đơn vị |z|=1")
    ax_pz.scatter(zeros.real, zeros.imag, marker="o", facecolors="none", edgecolors="b", s=80, label="Zeros (Điểm không)")
    ax_pz.scatter(poles.real, poles.imag, marker="x", color="r", s=80, label="Poles (Điểm cực)")
    ax_pz.axhline(0, color="gray", linewidth=0.5)
    ax_pz.axvline(0, color="gray", linewidth=0.5)
    ax_pz.set_aspect("equal")
    ax_pz.set_xlim(-1.3, 1.3)
    ax_pz.set_ylim(-1.3, 1.3)
    ax_pz.set_title("Giản đồ Cực - Không (Miền Z)")
    ax_pz.set_xlabel("Phần thực Re(z)")
    ax_pz.set_ylabel("Phần ảo Im(z)")
    ax_pz.legend(loc="upper right", fontsize=8)
    ax_pz.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    fs_test = 44100
    # Thử nghiệm bộ lọc Peaking EQ tăng +6 dB tại 1000 Hz
    b_eq, a_eq = design_peaking(fc=1000, fs=fs_test, gain_db=6.0, Q=1.0)
    stable, _, poles = check_stability(b_eq, a_eq)
    print(f"Hệ thống ổn định: {stable} | Bán kính cực lớn nhất: {np.max(np.abs(poles)):.4f}")
    plot_filter_analysis(b_eq, a_eq, fs_test, title="Peaking EQ (+6 dB @ 1000 Hz)")