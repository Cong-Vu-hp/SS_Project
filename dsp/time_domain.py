import numpy as np

def reverse_audio(x):
    return x[::-1]

def change_speed(x, factor):
    old_idx = np.arange(len(x))
    new_idx = np.arange(0, len(x), factor)

    if x.ndim == 1:
        return np.interp(new_idx, old_idx, x)
    else:
        x_left = np.interp(new_idx, old_idx, x[:,0])
        x_right = np.interp(new_idx, old_idx, x[:, 1])
        return np.column_stack((x_left, x_right))

def distort_audio(x, gain=5.0, threshold=0.3, mode="soft"):
    if mode == "hard":
        return np.clip(gain * x, -threshold, threshold) / threshold
    elif mode == "soft":
        return np.tanh(gain * x)
    else:
        raise ValueError("Chế độ mode chỉ hỗ trợ 'hard' hoặc 'soft'!")

def extract_mid_side(x):
    if x.ndim != 2 or x.shape[1] != 2:
        raise ValueError("Chức năng này yêu cầu âm thanh Stereo 2 kênh!")
    mid = 0.5 * (x[:, 0] + x[:, 1])
    side = 0.5 * (x[:, 0] - x[:, 1])
    return mid, side